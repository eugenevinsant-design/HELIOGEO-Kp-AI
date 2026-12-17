"""Independent verification and Markdown report for the fitted Kp ensemble.

Reads the frozen validation-fitted artifact, recomputes test metrics from the
timestamp-matched caches without refitting anything, checks them against the
stored metrics, and writes a reproducible report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from swxlib.probability import apply_temperature, distribution_metrics, normalize_mass
from swxlib.point_decision import optimal_point
from swxlib.stacked_ensemble import (
    BASE_MODELS,
    HORIZONS,
    SCHEMA,
    align_caches,
    load_cache,
)

BOOTSTRAP = 2000
SEED = 20261217
LABELS = {
    'lgbm': 'LightGBM',
    'physics': 'Physical GLM',
    'transition': 'Transition',
    'transformer': 'StormTransformer v2',
    'chronos': 'Chronos-2',
    'ensemble_probability_pool': 'Ансамбль (вероятностный пул)',
    'ensemble': '**Ансамбль (пул ±0.5)**',
}


def _load_split(ensemble_dir, lgbm_dir, split, meta):
    lg = load_cache(Path(lgbm_dir) / f'{split}_predictions.npz')
    nn = load_cache(Path(ensemble_dir) / f'{split}_neural.npz')
    nm = nn.get('metadata')
    if not nm or nm.get('schema') != SCHEMA or nm.get('smoke'):
        raise ValueError('Unverified neural cache')
    if nm.get('transformer_sha256') != meta['transformer_sha256'] or nm.get('chronos_model') != meta['chronos_model']:
        raise ValueError('Neural cache does not match ensemble artifact')
    return align_caches(lg, nn)


def _mixtures(joined, meta, horizon):
    i = HORIZONS.index(horizon)
    p = joined['probability'][:, i].copy()
    entry = meta['horizons'][str(horizon)]
    p[:, -1] = apply_temperature(p[:, -1], entry['chronos_temperature'])
    w = np.array([entry['weights'][name] for name in BASE_MODELS])
    wp = np.array([entry['point_weights'][name] for name in BASE_MODELS])
    prob_mass = normalize_mass(np.einsum('nmk,m->nk', p, w))
    point_mass = normalize_mass(np.einsum('nmk,m->nk', p, wp))
    return p, prob_mass, point_mass, entry


def _day_members(times):
    days = np.asarray(times.astype('datetime64[D]'))
    unique = np.unique(days)
    return unique, [np.flatnonzero(days == d) for d in unique]


def _bootstrap(points, truth, members, n, rng):
    hit = (np.abs(points - truth) <= 0.5 + 1e-6).astype(float)
    err = np.abs(points - truth)
    out = np.empty((n, 2))
    for b in range(n):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[j] for j in pick])
        out[b, 0] = hit[idx].mean()
        out[b, 1] = err[idx].mean()
    return out


def _bootstrap_diff(points_a, points_b, truth, members, n, rng):
    hit_a = (np.abs(points_a - truth) <= 0.5 + 1e-6).astype(float)
    hit_b = (np.abs(points_b - truth) <= 0.5 + 1e-6).astype(float)
    out = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[j] for j in pick])
        out[b] = hit_a[idx].mean() - hit_b[idx].mean()
    return out


def _ci(values, alpha=0.05):
    return float(np.quantile(values, alpha / 2)), float(np.quantile(values, 1 - alpha / 2))


def _pct(x):
    return '—' if x is None else f'{100 * x:.1f}%'


def build_report(ensemble_dir='models/ensemble_v2', lgbm_dir='models/lgbm_v2', out_path='ENSEMBLE_V2_REPORT.md'):
    ensemble_dir = Path(ensemble_dir)
    lgbm_dir = Path(lgbm_dir)
    meta = json.loads((ensemble_dir / 'meta.json').read_text(encoding='utf-8'))
    stored = json.loads((ensemble_dir / 'metrics.json').read_text(encoding='utf-8'))
    if stored.get('schema') != SCHEMA or meta.get('schema') != SCHEMA:
        raise ValueError('Unsupported ensemble report schema')
    val = _load_split(ensemble_dir, lgbm_dir, 'val', meta)
    test = _load_split(ensemble_dir, lgbm_dir, 'test', meta)
    members = _day_members(test['times'])[1]
    rng = np.random.default_rng(SEED)
    lines = []
    add = lines.append
    add('# HELIOGEO: ансамбль пяти моделей — отчёт о верификации')
    add('')
    add('Отчёт сформирован `scripts/evaluate_ensemble.py` из замороженных артефактов '
        '`models/ensemble_v2/` и `models/lgbm_v2/`. Метрики пересчитаны из кэшей прогнозов '
        'без повторной подгонки весов и сверены с сохранёнными значениями.')
    add('')
    add(f'- Схема: `{SCHEMA}`')
    add('- Веса, температуры и пороги подобраны на 2023 г. (валидация); тест — 2024–2025 гг.')
    add(f'- Сопоставленные моменты выпуска (шаг {meta["neural_schedule"]} ч UTC): '
        f'val — {len(val["times"])} строк, test — {len(test["times"])} строк')
    add(f'- Базовая модель Chronos: `{meta["chronos_model"]}`')
    add(f'- SHA256 чекпоинта Transformer: `{meta["transformer_sha256"][:16]}…`')
    add('')
    add('## 1. Веса ансамбля (подобраны только на валидации 2023)')
    add('')
    add('| Горизонт | Вероятностные веса (lgbm / physics / transition / transformer / chronos) | '
        'Точечные веса ±0.5 (lgbm / physics / transition / transformer / chronos) | T Chronos |')
    add('|---|---|---|---|')
    for h in HORIZONS:
        e = meta['horizons'][str(h)]
        w = ' / '.join(f'{e["weights"][m]:.3f}' for m in BASE_MODELS)
        wp = ' / '.join(f'{e["point_weights"][m]:.3f}' for m in BASE_MODELS)
        add(f'| {h} ч | {w} | {wp} | {e["chronos_temperature"]:.3f} |')
    add('')
    add('Вероятностные веса задают смесь распределений Kp (CRPS, NLL, вероятности G1+/G3+). '
        'Точечный прогноз Kp выбирается как центр наиболее вероятного интервала допуска ±0.5 Kp.')
    add('')
    add('### Проверка точечных весов ±0.5 (валидация 2023, leave-one-month-out)')
    add('')
    add('| Горизонт | CV ±0.5 вероятностного пула | CV ±0.5 кандидата | b / c (несовпадающие) | p (одностор.) | Кандидат принят |')
    add('|---|---|---|---|---|---|')
    for h in HORIZONS:
        sel = stored['horizons'][str(h)].get('point_weight_selection', {})
        add(f'| {h} ч | {_pct(sel.get("cv_accuracy_reference"))} | {_pct(sel.get("cv_accuracy_candidate"))} | '
            f'{sel.get("discordant_candidate_only", "—")} / {sel.get("discordant_reference_only", "—")} | '
            f'{sel.get("p_value_greater", float("nan")):.3f} | '
            f'{"да" if sel.get("accepted") else "нет — используются веса вероятностного пула"} |')
    add('')
    add('Кандидат весов ±0.5 оптимизируется на валидации, но принимается только если значимо '
        'превосходит вероятностный пул на out-of-fold месяцах 2023 г. (односторонний парный '
        'биномиальный тест/McNemar, α = 0.05). Иначе сохраняются вероятностные веса: это защищает '
        'от переобучения разрывного критерия точности на валидации.')
    add('')
    add(f'## 2. Результаты на тесте (2024–2025, n = {len(test["times"])})')
    add('')
    for h in HORIZONS:
        p, prob_mass, point_mass, entry = _mixtures(test, meta, h)
        i = HORIZONS.index(h)
        y = test['truth'][:, i]
        thresholds = stored['horizons'][str(h)]['thresholds']
        cand = {name: normalize_mass(p[:, j]) for j, name in enumerate(BASE_MODELS)}
        rows = {name: distribution_metrics(cand[name], y, thresholds[name]) for name in BASE_MODELS}
        rows['ensemble'] = distribution_metrics(prob_mass, y, thresholds['ensemble'], point_mass=point_mass)
        rows['ensemble_probability_pool'] = distribution_metrics(prob_mass, y, thresholds['ensemble'])
        for key in ('kp_mae', 'kp_accuracy_0_5', 'kp_accuracy_1_5', 'kp_crps', 'kp_nll'):
            expected = stored['horizons'][str(h)]['test']['ensemble'][key]
            if not np.isclose(rows['ensemble'][key], expected, rtol=1e-7, atol=1e-9):
                raise AssertionError(f'Stored metric mismatch {h}h ensemble {key}: {rows["ensemble"][key]} vs {expected}')
        point_decision = optimal_point(point_mass)[0]
        prob_decision = optimal_point(prob_mass)[0]
        boot = _bootstrap(point_decision, y, members, BOOTSTRAP, rng)
        lo, hi = _ci(boot[:, 0])
        mlo, mhi = _ci(boot[:, 1])
        diff = _bootstrap_diff(point_decision, prob_decision, y, members, BOOTSTRAP, rng)
        dlo, dhi = _ci(diff)
        add(f'### Горизонт {h} ч (n = {len(y)})')
        add('')
        add('| Модель | ±0.5 | ±1.5 | MAE | CRPS | NLL | G1 recall / FAR | G3 recall / FAR |')
        add('|---|---|---|---|---|---|---|---|')
        for name in ('lgbm', 'physics', 'transition', 'transformer', 'chronos', 'ensemble_probability_pool', 'ensemble'):
            r = rows[name]
            g1, g3 = r['g1'], r['g3']
            add(f'| {LABELS[name]} | {_pct(r["kp_accuracy_0_5"])} | {_pct(r["kp_accuracy_1_5"])} | '
                f'{r["kp_mae"]:.3f} | {r["kp_crps"]:.3f} | {r["kp_nll"]:.3f} | '
                f'{_pct(g1.get("recall"))} / {_pct(g1.get("false_alarm_ratio"))} | '
                f'{_pct(g3.get("recall"))} / {_pct(g3.get("false_alarm_ratio"))} |')
        add('')
        sel = stored['horizons'][str(h)].get('point_weight_selection', {})
        if sel.get('accepted'):
            diff_text = (f'Разница ±0.5 против вероятностного пула: '
                         f'{100 * (rows["ensemble"]["kp_accuracy_0_5"] - rows["ensemble_probability_pool"]["kp_accuracy_0_5"]):+.2f} п.п. '
                         f'(95% CI {100 * dlo:+.2f}…{100 * dhi:+.2f} п.п.).')
        else:
            diff_text = ('Точечные веса совпадают с вероятностными: кандидат ±0.5 отклонён '
                         'временным guard-ом на валидации.')
        add(f'±0.5 ансамбля: {_pct(rows["ensemble"]["kp_accuracy_0_5"])}, '
            f'95% блочный бутстрап-CI (блок = сутки): {_pct(lo)}–{_pct(hi)}; '
            f'MAE CI: {mlo:.3f}–{mhi:.3f}. ' + diff_text)
        add('')
    add('## 3. Ограничения')
    add('')
    add('- Оценка ретроспективная по архивному OMNI; задержка публикации Kp моделируется приближённо, '
        'ревизии архива и оперативная доступность данных не воспроизводятся.')
    add('- Период 2024–2025 уже использовался в предыдущих исследованиях проекта; это не независимый '
        'новый тестовый период.')
    add('- Происхождение предобученной Chronos-2 относительно границы обучения не проверено; '
        'утечка через предобучение не исключена.')
    add('- Точечные веса выбраны на 2023 г. и зафиксированы; тест не использовался для подбора весов, '
        'порогов или температур. Пороги G1+/G3+ подобраны на валидации по F1; FAR почасовой, не событийный.')
    add('- Веса и пороги относятся к сопоставленному подмножеству моментов выпуска; '
        'на полном часовом тесте метрики отдельных моделей могут немного отличаться.')
    text = '\n'.join(lines) + '\n'
    Path(out_path).write_text(text, encoding='utf-8')
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ensemble-dir', default='models/ensemble_v2')
    ap.add_argument('--lgbm-dir', default='models/lgbm_v2')
    ap.add_argument('--out', default='ENSEMBLE_V2_REPORT.md')
    args = ap.parse_args()
    text = build_report(args.ensemble_dir, args.lgbm_dir, args.out)
    print(f'Wrote {args.out} ({len(text)} chars)')


if __name__ == '__main__':
    main()
