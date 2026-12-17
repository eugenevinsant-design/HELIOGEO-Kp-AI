"""Independent verification/report for the per-horizon model router.

Recomputes candidate and selected metrics from frozen timestamp-keyed caches,
verifies that selection used validation 2023 only, checks stored metrics, and
writes HORIZON_BEST_REPORT.md. Test 2024-2025 is used only for reporting.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from swxlib.forecast_kp import MODEL as CHRONOS_MODEL
from swxlib.horizon_best import (
    HORIZONS,
    MODELS,
    NEURAL_MODELS,
    SCHEMA,
    SIMPLICITY,
    fit_temperature,
    load_cache_any,
    load_split_data,
    select_best_model,
    target_bin,
)
from swxlib.point_decision import optimal_point
from swxlib.probability import apply_temperature, distribution_metrics
from swxlib.stacked_ensemble import sha256_file

BOOTSTRAP = 2000
SEED = 20261217
LABELS = {
    'lgbm': 'LightGBM',
    'physics': 'Physical GLM',
    'transition': 'Transition',
    'transformer': 'StormTransformer v2',
    'chronos': 'Chronos-2',
    'persistence': 'Persistence baseline',
}


def _pct(x):
    return '—' if x is None else f'{100 * x:.1f}%'


def _ci(values, alpha=0.05):
    return float(np.quantile(values, alpha / 2)), float(np.quantile(values, 1 - alpha / 2))


def _day_tables(times, truth, points):
    days = np.asarray(times.astype('datetime64[D]'))
    unique = np.unique(days)
    hits = (np.abs(points - truth) <= 0.5 + 1e-6).astype(float)
    err = np.abs(points - truth)
    hit_sum = np.array([hits[days == d].sum() for d in unique])
    err_sum = np.array([err[days == d].sum() for d in unique])
    counts = np.array([int((days == d).sum()) for d in unique])
    return hit_sum, err_sum, counts


def _bootstrap_metrics(times, truth, points, rng):
    hit_sum, err_sum, counts = _day_tables(times, truth, points)
    pick = rng.integers(0, len(counts), (BOOTSTRAP, len(counts)))
    n = counts[pick].sum(axis=1)
    acc = hit_sum[pick].sum(axis=1) / n
    mae = err_sum[pick].sum(axis=1) / n
    return _ci(acc), _ci(mae)


def _paired_bootstrap_diff(times, truth, points_a, points_b, rng):
    days = np.asarray(times.astype('datetime64[D]'))
    unique, inv = np.unique(days, return_inverse=True)
    hit_a = (np.abs(points_a - truth) <= 0.5 + 1e-6).astype(float)
    hit_b = (np.abs(points_b - truth) <= 0.5 + 1e-6).astype(float)
    diff = hit_a - hit_b
    diff_sum = np.array([diff[inv == j].sum() for j in range(len(unique))])
    counts = np.array([int((inv == j).sum()) for j in range(len(unique))])
    pick = rng.integers(0, len(counts), (BOOTSTRAP, len(counts)))
    out = diff_sum[pick].sum(axis=1) / counts[pick].sum(axis=1)
    return _ci(out)


def build_report(model_dir='models/horizon_best_v1', lgbm_dir='models/lgbm_v2', out_path='HORIZON_BEST_REPORT.md'):
    model_dir = Path(model_dir)
    lgbm_dir = Path(lgbm_dir)
    h1_dir = model_dir / 'lgbm_h1'
    policy = json.loads((model_dir / 'policy.json').read_text(encoding='utf-8'))
    stored = json.loads((model_dir / 'metrics.json').read_text(encoding='utf-8'))
    if policy.get('schema') != SCHEMA or stored.get('schema') != SCHEMA:
        raise ValueError('Unsupported horizon-router artifacts')
    art = policy['model_artifacts']
    if art.get('lgbm_v2_meta_sha256') != sha256_file(lgbm_dir / 'meta.json'):
        raise ValueError('LightGBM v2 artifact hash mismatch')
    if art.get('lgbm_h1_meta_sha256') != sha256_file(h1_dir / 'meta.json'):
        raise ValueError('LightGBM 1h artifact hash mismatch')
    transformer_sha = art.get('transformer_sha256')
    nn_meta = load_cache_any(model_dir / 'val_neural.npz')['metadata'] or {}
    if nn_meta.get('schema') != SCHEMA or nn_meta.get('smoke') or nn_meta.get('transformer_sha256') != transformer_sha or nn_meta.get('chronos_model') != CHRONOS_MODEL:
        raise ValueError('Neural cache is unverified or does not match policy')
    val = load_split_data(lgbm_dir, model_dir, h1_dir, 'val')
    test = load_split_data(lgbm_dir, model_dir, h1_dir, 'test')
    rng = np.random.default_rng(SEED)
    lines = []
    add = lines.append
    add('# HELIOGEO: лучшая модель для каждого горизонта (1, 3, 6, 10, 24 ч)')
    add('')
    add('Отчёт сгенерирован `scripts/evaluate_horizon_best.py` из замороженных кэшей '
        '`models/horizon_best_v1/`, `models/lgbm_v2/` и `models/horizon_best_v1/lgbm_h1/`. '
        'Метрики пересчитаны без повторной подгонки, выбор модели использует только валидацию 2023 г.')
    add('')
    add(f'- Схема: `{SCHEMA}`')
    add('- Сетка выпусков: полный час UTC (`stride=1`); val — 2023 г., retro-test — 2024–2025 гг.')
    add('- Модели-кандидаты: LightGBM, Physical GLM, Transition, StormTransformer v2, Chronos-2; '
        'persistence — только справочный baseline.')
    add('- Критерий выбора на валидации: максимум Accuracy ±0,5; при равенстве — меньший MAE; '
        'при повторном равенстве — более простая модель (`transition < physics < lgbm < transformer < chronos`).')
    add('- Лаг цели: для горизонта h цель — `Kp(issue_time + h)`; входы доступны на `issue_time`: '
        'часовые наблюдения солнечного ветра с задержкой 1 ч, Kp — последний завершённый 3-часовой бин '
        'с прокси-задержкой публикации 1 ч. Незавершённый Kp-бин в признаки не попадает.')
    add('')
    add('## 1. Выбранные модели')
    add('')
    add('| Горизонт | Модель | target_time | Kp-бин цели | val ±0.5 | val MAE | retro-test ±0.5 (95% CI) | retro-test MAE (95% CI) | CRPS | NLL | G1 recall / FAR | G3 recall / FAR |')
    add('|---|---|---|---|---|---|---|---|---|---|---|---|')
    details = {}
    for h in HORIZONS:
        v, t = val[h], test[h]
        yv, yt = v['truth'], t['truth']
        sel_policy = policy['horizons'][str(h)]
        chronos_t = float(sel_policy['chronos_temperature'])
        vc = {m: v['candidates'][m].copy() for m in MODELS}
        tc = {m: t['candidates'][m].copy() for m in MODELS}
        recomputed_t = fit_temperature(vc['chronos'], yv)
        if not np.isclose(recomputed_t, chronos_t, rtol=0, atol=1e-12):
            raise AssertionError(f'Chronos temperature mismatch at {h}h: {recomputed_t} vs {chronos_t}')
        vc['chronos'] = apply_temperature(vc['chronos'], chronos_t)
        tc['chronos'] = apply_temperature(tc['chronos'], chronos_t)
        thresholds = stored['horizons'][str(h)]['thresholds']
        if stored['horizons'][str(h)]['selected_model'] != sel_policy['model']:
            raise AssertionError(f'Policy/metrics selected-model mismatch at {h}h')
        re_val, re_test = {}, {}
        for m in MODELS:
            re_val[m] = distribution_metrics(vc[m], yv, thresholds[m])
            re_test[m] = distribution_metrics(tc[m], yt, thresholds[m])
            for split_name, recomputed in (('validation', re_val), ('test', re_test)):
                for key in ('kp_accuracy_0_5', 'kp_mae', 'kp_crps', 'kp_nll'):
                    expected = stored['horizons'][str(h)][split_name][m][key]
                    if not np.isclose(recomputed[m][key], expected, rtol=1e-7, atol=1e-9):
                        raise AssertionError(f'Stored metric mismatch {h}h {split_name} {m} {key}')
        best = select_best_model({m: re_val[m] for m in MODELS})
        if best != sel_policy['model']:
            raise AssertionError(f'Validation selection mismatch at {h}h: {best} vs {sel_policy["model"]}')
        if thresholds[best] != sel_policy['thresholds']:
            raise AssertionError(f'Selected thresholds mismatch at {h}h')
        ranking = sorted(
            MODELS,
            key=lambda m: (-re_val[m]['kp_accuracy_0_5'], re_val[m]['kp_mae'], SIMPLICITY[m]),
        )
        runner = ranking[1] if len(ranking) > 1 else None
        point_sel = optimal_point(tc[best])[0]
        acc_ci, mae_ci = _bootstrap_metrics(t['times'], yt, point_sel, rng)
        diff_ci = None
        if runner is not None:
            point_runner = optimal_point(tc[runner])[0]
            diff_ci = _paired_bootstrap_diff(t['times'], yt, point_sel, point_runner, rng)
        sel_test = re_test[best]
        target, bstart, bend = target_bin(t['times'][-1], h)
        add(f'| {h} ч | {LABELS[best]} | issue+{h} ч | 3-часовой бин вокруг issue+{h} ч | '
            f'{_pct(re_val[best]["kp_accuracy_0_5"])} | {re_val[best]["kp_mae"]:.3f} | '
            f'{_pct(sel_test["kp_accuracy_0_5"])} ({_pct(acc_ci[0])}–{_pct(acc_ci[1])}) | '
            f'{sel_test["kp_mae"]:.3f} ({mae_ci[0]:.3f}–{mae_ci[1]:.3f}) | '
            f'{sel_test["kp_crps"]:.3f} | {sel_test["kp_nll"]:.3f} | '
            f'{_pct(sel_test["g1"].get("recall"))} / {_pct(sel_test["g1"].get("false_alarm_ratio"))} | '
            f'{_pct(sel_test["g3"].get("recall"))} / {_pct(sel_test["g3"].get("false_alarm_ratio"))} |')
        details[h] = {'best': best, 'runner': runner, 're_val': re_val, 're_test': re_test, 'diff_ci': diff_ci,
                      'acc_ci': acc_ci, 'mae_ci': mae_ci, 'ranking': ranking, 'n_val': len(v['times']),
                      'n_test': len(t['times']), 'thresholds': thresholds}
        # Keep target bin variables referenced (used in detailed text below).
        del target, bstart, bend
    add('')
    add('## 2. Сравнение кандидатов по горизонтам')
    add('')
    for h in HORIZONS:
        d = details[h]
        add(f'### Горизонт {h} ч (val n = {d["n_val"]}, test n = {d["n_test"]})')
        add('')
        add('| Модель | val ±0.5 | val MAE | test ±0.5 | test MAE | test CRPS | test NLL |')
        add('|---|---|---|---|---|---|---|')
        for m in d['ranking']:
            vr, tr = d['re_val'][m], d['re_test'][m]
            label = LABELS[m] + (' **(выбрана)**' if m == d['best'] else '')
            add(f'| {label} | {_pct(vr["kp_accuracy_0_5"])} | {vr["kp_mae"]:.3f} | '
                f'{_pct(tr["kp_accuracy_0_5"])} | {tr["kp_mae"]:.3f} | {tr["kp_crps"]:.3f} | {tr["kp_nll"]:.3f} |')
        pers = stored['horizons'][str(h)].get('baseline_persistence') or {}
        if pers.get('validation') and pers.get('test'):
            pv, pt = pers['validation'], pers['test']
            add(f'| {LABELS["persistence"]} (n = {pers["validation_rows"]}/{pers["test_rows"]}) | '
                f'{_pct(pv["kp_accuracy_0_5"])} | {pv["kp_mae"]:.3f} | '
                f'{_pct(pt["kp_accuracy_0_5"])} | {pt["kp_mae"]:.3f} | {pt["kp_crps"]:.3f} | {pt["kp_nll"]:.3f} |')
        add('')
        if d['runner'] is not None and d['diff_ci'] is not None:
            add(f'Выбрана **{LABELS[d["best"]]}**; второй в валидационном рейтинге — '
                f'{LABELS[d["runner"]]}. Разница ±0.5 выбранной модели против него на retro-test: '
                f'{100 * (d["re_test"][d["best"]]["kp_accuracy_0_5"] - d["re_test"][d["runner"]]["kp_accuracy_0_5"]):+.2f} п.п. '
                f'(95% парный блочный бутстрап-CI по суткам: {100 * d["diff_ci"][0]:+.2f}…{100 * d["diff_ci"][1]:+.2f} п.п.).')
            add('')
    add('## 3. Ограничения')
    add('')
    add('- Выбор модели сделан по точечной оценке Accuracy ±0,5 на валидации 2023; различия между '
        'несколькими лучшими моделями могут быть в пределах статистической неопределённости, '
        'поэтому в таблицах приведены все кандидаты и парные CI против второго места.')
    add('- 2024–2025 — ретроспективный тест, уже использованный в предыдущих исследованиях проекта; '
        'это не независимый новый holdout. Для выбора модели тестовые метрики не использовались.')
    add('- Оценка архивная: задержки публикации Kp моделируются прокси (1 ч после закрытия бина), '
        'ревизии архива и реальные оперативные vintage-снимки не воспроизводятся.')
    add('- Дата среза предобучения Chronos-2 неизвестна; утечка через предобучение не исключена. '
        'Температурная калибровка Chronos-2 на валидации во всех горизонтах упёрлась в верхнюю '
        'границу сетки T=4.0, поэтому его вероятности следует считать слабо калиброванными; '
        'ни на одном горизонте Chronos-2 не выбран.')
    add('- Для горизонтов, где выбрана одна и та же модель (например, StormTransformer v2), '
        'это один общий checkpoint с разными горизонтными головами/выходами, а не разные веса.')
    add('- 1-часовой прогноз использует только завершённые входные данные на issue_time; '
        'цель может попадать в тот же 3-часовой Kp-бин, что и issue_time, но его истинное значение '
        'в признаки не попадает.')
    text = '\n'.join(lines) + '\n'
    Path(out_path).write_text(text, encoding='utf-8')
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', default='models/horizon_best_v1')
    ap.add_argument('--lgbm-dir', default='models/lgbm_v2')
    ap.add_argument('--out', default='HORIZON_BEST_REPORT.md')
    args = ap.parse_args()
    text = build_report(args.model_dir, args.lgbm_dir, args.out)
    print(f'Wrote {args.out} ({len(text)} chars)')


if __name__ == '__main__':
    main()
