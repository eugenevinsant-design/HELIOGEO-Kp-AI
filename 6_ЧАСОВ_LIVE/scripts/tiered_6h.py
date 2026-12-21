"""LIVE — «Прогноз на 6 часов»: training/report pipeline copy.

This is the package-local copy of scripts/tiered_6h.py.  Defaults point at
this package's data/ and model/ so frozen FINISH packages are not
overwritten.  It is normally invoked through scripts/experiment_live_6h.py.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_OUTPUT = ROOT / 'model'
DEFAULT_DATA = ROOT / 'data'

from swxlib.probability import normalize_mass
from swxlib.live6h import prepare_live_data as prepare_data
from swxlib.tiered_6h import (
    EVENT_THRESHOLDS,
    HORIZON,
    SCHEMA,
    TIER_TOLS,
    TIER_NAMES,
    TOL_EPS,
    TieredConfig,
    align_components,
    evaluate_artifact,
    fit_ensemble,
    fit_tail_stack_and_reconstruct,
    tier_metrics,
    tier_point,
    tier_tolerance,
    train_event_lgbm_bag,
    train_lgbm_bag,
    train_transformer_bag,
)


def _atomic_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def _atomic_text(path, text):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def _bundle(times_val, truth_val, prob_val, times_test, truth_test, prob_test):
    return {
        'val_times': np.asarray(times_val, dtype='datetime64[ns]'),
        'val_truth': np.asarray(truth_val, dtype=float),
        'val_probability': np.asarray(prob_val, dtype=float),
        'test_times': np.asarray(times_test, dtype='datetime64[ns]'),
        'test_truth': np.asarray(truth_test, dtype=float),
        'test_probability': np.asarray(prob_test, dtype=float),
    }


def _save_bundle(path, bundle):
    path = Path(path)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(
        tmp,
        schema=np.asarray(SCHEMA),
        horizon=np.asarray(HORIZON),
        val_issue_time=np.asarray(bundle['val_times'], dtype='datetime64[ns]'),
        val_truth=np.asarray(bundle['val_truth'], dtype=np.float32),
        val_probability=np.asarray(bundle['val_probability'], dtype=np.float32),
        test_issue_time=np.asarray(bundle['test_times'], dtype='datetime64[ns]'),
        test_truth=np.asarray(bundle['test_truth'], dtype=np.float32),
        test_probability=np.asarray(bundle['test_probability'], dtype=np.float32),
    )
    tmp.replace(path)


def _load_bundle(path):
    with np.load(path, allow_pickle=False) as z:
        if str(z['schema'].item()) != SCHEMA:
            raise ValueError(f'Unsupported tiered bundle: {path}')
        return _bundle(
            z['val_issue_time'].astype('datetime64[ns]'),
            z['val_truth'].astype(float),
            z['val_probability'].astype(float),
            z['test_issue_time'].astype('datetime64[ns]'),
            z['test_truth'].astype(float),
            z['test_probability'].astype(float),
        )


def _component_dict(bundle):
    return {
        'val_times': bundle['val_times'],
        'val_truth': bundle['val_truth'],
        'val_probability': bundle['val_probability'],
        'test_times': bundle['test_times'],
        'test_truth': bundle['test_truth'],
        'test_probability': bundle['test_probability'],
    }


def config_from_dict(payload, *, output_dir=None):
    """Rebuild a TieredConfig from a saved config.json, rejecting junk keys."""
    known = {f.name for f in fields(TieredConfig)}
    unknown = set(payload) - known
    if unknown:
        raise ValueError(f'Unknown saved config keys: {sorted(unknown)}')
    data = dict(payload)
    if output_dir is not None:
        data['output_dir'] = str(output_dir)
    return TieredConfig(**data)


def probabilistic_summary(probability, truth):
    p = normalize_mass(probability)
    y = np.asarray(truth, dtype=float)
    point = tier_point(p)
    out = tier_metrics(point, y)
    cls = np.rint(y * 3).astype(int)
    cdf = p.cumsum(axis=-1)[:, :-1]
    actual = (cls[:, None] <= np.arange(27)[None, :]).astype(float)
    out['crps'] = float(np.sum((cdf - actual) ** 2, axis=-1).mean() / 3.0)
    out['nll'] = float(-np.log(np.maximum(p[np.arange(len(p)), cls], 1e-15)).mean())
    return out


def paired_day_bootstrap(times, truth, probability_a, probability_b, *, reps=2000, seed=20261217):
    """Paired day-block bootstrap for tier-accuracy difference a - b."""
    times = pd.DatetimeIndex(np.asarray(times, dtype='datetime64[ns]'))
    days = times.floor('D')
    unique_days, day_codes = np.unique(days.to_numpy(), return_inverse=True)
    y = np.asarray(truth, dtype=float)
    tol = tier_tolerance(y)
    pred_a = tier_point(probability_a)
    pred_b = tier_point(probability_b)
    corr_a = (np.abs(pred_a - y) <= tol + TOL_EPS).astype(float)
    corr_b = (np.abs(pred_b - y) <= tol + TOL_EPS).astype(float)
    n_days = len(unique_days)
    count_day = np.bincount(day_codes, minlength=n_days).astype(float)
    a_day = np.bincount(day_codes, weights=corr_a, minlength=n_days)
    b_day = np.bincount(day_codes, weights=corr_b, minlength=n_days)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, n_days, size=(int(reps), n_days))
    denom = count_day[draw].sum(axis=1)
    acc_a = a_day[draw].sum(axis=1) / denom
    acc_b = b_day[draw].sum(axis=1) / denom
    diff = acc_a - acc_b
    return {
        'a_tier_accuracy': float(corr_a.mean()),
        'b_tier_accuracy': float(corr_b.mean()),
        'difference_pp': float((corr_a.mean() - corr_b.mean()) * 100.0),
        'ci95_pp': [float(np.quantile(diff, 0.025) * 100.0),
                    float(np.quantile(diff, 0.975) * 100.0)],
        'p_difference_positive': float((diff > 0).mean()),
        'days': int(n_days),
        'samples': int(len(y)),
        'reps': int(reps),
        'seed': int(seed),
    }


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def run_lgbm(config: TieredConfig, data, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    summary = {
        'schema': SCHEMA,
        'horizon': HORIZON,
        'tolerances': list(TIER_TOLS),
        'objective_rule': 'validation 2023 only',
        'candidates': {},
    }
    # Keep already trained candidates when resuming a single objective.
    existing = outdir / 'lgbm_training.json'
    if existing.exists():
        try:
            old = json.loads(existing.read_text(encoding='utf-8'))
            for key, entry in old.get('candidates', {}).items():
                if key not in config.lgbm_objectives and (outdir / f'lgbm_{key}_raw_predictions.npz').exists():
                    summary['candidates'][key] = entry
        except (json.JSONDecodeError, OSError):
            pass
    for objective in config.lgbm_objectives:
        print(f'\n=== LightGBM bag: objective={objective} seeds={config.lgbm_seeds} ===', flush=True)
        started = time.time()
        result = train_lgbm_bag(config, data, outdir=outdir / 'lgbm' / objective, objective=objective)
        elapsed = time.time() - started
        bundle = _bundle(
            result['val_times'], result['val_truth'], result['val_probability'],
            result['test_times'], result['test_truth'], result['test_probability'],
        )
        _save_bundle(outdir / f'lgbm_{objective}_raw_predictions.npz', bundle)
        # Only validation metrics are stored as candidate selection evidence.
        # Test metrics are not computed here and cannot influence selection.
        validation = probabilistic_summary(result['val_probability'], result['val_truth'])
        summary['candidates'][objective] = {
            'objective': objective,
            'seeds': [int(x) for x in config.lgbm_seeds],
            'models': result['models'],
            'history': result['history'],
            'training_seconds': elapsed,
            'validation': validation,
        }
        print(f'  done {objective} in {elapsed:.1f}s; val tier={validation["tier_accuracy"]:.4f} '
              f'weighted_mae={validation["tier_weighted_mae"]:.4f}', flush=True)
    _atomic_json(outdir / 'lgbm_training.json', summary)
    return summary


def run_events(config: TieredConfig, data, outdir: Path):
    """Train bagged binary storm-tail specialists P(Kp >= threshold) for v2."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    outdir.mkdir(parents=True, exist_ok=True)
    print(f'\n=== Event LGBM specialists: thresholds={EVENT_THRESHOLDS} seeds={config.event_lgbm_seeds} ===',
          flush=True)
    summary = {
        'schema': SCHEMA,
        'horizon': HORIZON,
        'thresholds': [float(x) for x in EVENT_THRESHOLDS],
        'selection_rule': 'validation 2023 only (early stopping per threshold)',
        'models': {},
    }
    for threshold in EVENT_THRESHOLDS:
        started = time.time()
        result = train_event_lgbm_bag(config, data, threshold, outdir=outdir)
        elapsed = time.time() - started
        bundle = _bundle(
            result['val_times'], result['val_truth'], result['val_probability'],
            result['test_times'], result['test_truth'], result['test_probability'],
        )
        _save_bundle(outdir / f'event_ge{int(threshold)}_raw_predictions.npz', bundle)
        y_val = np.asarray(result['val_truth'], dtype=float)
        label = (y_val >= float(threshold)).astype(int)
        p_val = np.asarray(result['val_probability'], dtype=float)
        validation = {
            'rows': int(len(label)),
            'positives': int(label.sum()),
            'mean_probability': float(p_val.mean()),
            'brier': float(np.mean((p_val - label) ** 2)),
        }
        if 0 < int(label.sum()) < len(label):
            validation['row_ap'] = float(average_precision_score(label, p_val))
            validation['row_auc'] = float(roc_auc_score(label, p_val))
        summary['models'][str(int(threshold))] = {
            'threshold': float(threshold),
            'pos_weight': float(result['pos_weight']),
            'models': result['models'],
            'seeds': result['seeds'],
            'history': result['history'],
            'training_seconds': elapsed,
            'validation': validation,
        }
        print(f"  done ge{int(threshold)} in {elapsed:.1f}s; val positives={validation['positives']} "
              f"row_AP={validation.get('row_ap')}", flush=True)
    _atomic_json(outdir / 'event_training.json', summary)
    return summary


def run_transformer(config: TieredConfig, data, outdir: Path, resume=False, only_seeds=None):
    outdir.mkdir(parents=True, exist_ok=True)
    print(f'\n=== TieredTransformer bag: seeds={config.transformer_seeds} epochs={config.epochs} ===', flush=True)
    started = time.time()
    result = train_transformer_bag(config, data, outdir=outdir / 'transformer', resume=resume,
                                   only_seeds=only_seeds)
    elapsed = time.time() - started
    bundle = _bundle(
        result['val_times'], result['val_truth'], result['val_probability'],
        result['test_times'], result['test_truth'], result['test_probability'],
    )
    _save_bundle(outdir / 'transformer_raw_predictions.npz', bundle)
    validation = probabilistic_summary(result['val_probability'], result['val_truth'])
    summary = {
        'schema': SCHEMA,
        'horizon': HORIZON,
        'seeds': [int(x) for x in config.transformer_seeds],
        'models': result['models'],
        'history': result['history'],
        'training_seconds': elapsed,
        'validation': validation,
        'rows': {name: len(ds) for name, ds in data['datasets'].items()},
        'n_features': int(data['datasets']['train'].n_features),
    }
    _atomic_json(outdir / 'transformer_training.json', summary)
    print(f'  done transformer in {elapsed:.1f}s; val tier={validation["tier_accuracy"]:.4f} '
          f'weighted_mae={validation["tier_weighted_mae"]:.4f}', flush=True)
    return summary


def _candidate_score(entry):
    v = entry['validation']
    storm = v.get('high_kp', {}).get('ge6', {})
    return (
        float(v['tier_accuracy']),
        float(storm.get('tier_accuracy', 0.0)),
        -float(v['tier_weighted_mae']),
        -float(v['kp_mae']),
    )


def run_assemble(config: TieredConfig, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    lgbm_summary = json.loads((outdir / 'lgbm_training.json').read_text(encoding='utf-8'))
    candidates = lgbm_summary['candidates']
    if not candidates:
        raise ValueError('No LGBM candidates available')
    # Refresh validation summaries from saved raw predictions with the current
    # metric code (still validation-only; test arrays are never inspected).
    raw_bundles = {}
    for name, entry in candidates.items():
        raw_path = outdir / f'lgbm_{name}_raw_predictions.npz'
        if not raw_path.exists():
            raise FileNotFoundError(f'Missing raw predictions for LGBM candidate {name}: {raw_path}')
        raw = _load_bundle(raw_path)
        entry['validation'] = probabilistic_summary(raw['val_probability'], raw['val_truth'])
        raw_bundles[f'lgbm_{name}'] = _component_dict(raw)
    _atomic_json(outdir / 'lgbm_training.json', lgbm_summary)
    selected = max(candidates, key=lambda name: _candidate_score(candidates[name]))
    print(f'\n=== Assemble: best single LGBM objective on validation = {selected} ===', flush=True)
    for name, entry in candidates.items():
        v = entry['validation']
        print(f'  {name}: val tier={v["tier_accuracy"]:.4f} weighted_mae={v["tier_weighted_mae"]:.4f}', flush=True)

    trans_bundle = _load_bundle(outdir / 'transformer_raw_predictions.npz')
    raw_bundles['transformer'] = _component_dict(trans_bundle)
    components = align_components(raw_bundles)
    for split in ('val', 'test'):
        if len(components[split]['truth']) < 1:
            raise ValueError(f'No aligned rows for {split}')

    fit = fit_ensemble(components, config)
    # v2 tail-aware stage: align validation-fitted storm specialists, fit
    # validation-only logit tail stackers and reconstruct the PMF tails.
    event_val, event_test = {}, {}
    event_meta = {}
    for threshold in EVENT_THRESHOLDS:
        event_path = outdir / f'event_ge{int(threshold)}_raw_predictions.npz'
        if not event_path.exists():
            raise FileNotFoundError(
                f'Missing event specialist bundle for Kp>={int(threshold)}: {event_path}')
        event_bundle = _load_bundle(event_path)
        for split in ('val', 'test'):
            ev_times = pd.DatetimeIndex(event_bundle[f'{split}_times'])
            ev_truth = np.asarray(event_bundle[f'{split}_truth'], dtype=float)
            ev_prob = np.asarray(event_bundle[f'{split}_probability'], dtype=float)
            if len(np.unique(ev_times)) != len(ev_times):
                raise ValueError(
                    f'Duplicate event prediction times for Kp>={int(threshold)} {split}')
            lookup = {t: i for i, t in enumerate(ev_times)}
            comp_times = pd.DatetimeIndex(components[split]['times'])
            missing = [t for t in comp_times if t not in lookup]
            if missing:
                raise ValueError(
                    f'Event specialist {int(threshold)} {split} is missing '
                    f'{len(missing)} aligned rows (first: {missing[0]})')
            order = np.asarray([lookup[t] for t in comp_times], dtype=int)
            aligned_truth = ev_truth[order]
            if not np.allclose(aligned_truth, components[split]['truth'],
                               rtol=0.0, atol=TOL_EPS):
                raise ValueError(f'Event specialist {int(threshold)} {split} truth mismatch')
            aligned_prob = ev_prob[order]
            if split == 'val':
                event_val[threshold] = aligned_prob
            else:
                event_test[threshold] = aligned_prob
        event_meta[str(int(threshold))] = {
            'threshold': float(threshold),
            'val_row_mean': float(np.asarray(event_val[threshold], dtype=float).mean()),
        }
    tail = fit_tail_stack_and_reconstruct(
        fit['val_probability'], fit['test_probability'],
        event_val, event_test,
        components['val']['times'], components['val']['truth'], config)
    final_val_probability = tail['val_probability']
    final_test_probability = tail['test_probability']
    sel_ap = tail['validation_selection']['tail5_ap']
    print(f"  tail reconstruction: alpha={tail['tail_blend_alpha']:.2f}, "
          f"val target-bin AP={'n/a' if sel_ap is None else format(sel_ap, '.4f')} "
          f"CRPS={tail['validation_selection']['crps']:.4f}", flush=True)
    weights = {'lgbm': float(fit['weight_lgbm']), 'transformer': float(fit['weight_transformer'])}
    calibrated = {
        'val': {'lgbm': fit['val_lgbm'], 'transformer': fit['val_transformer']},
        'test': {'lgbm': fit['test_lgbm'], 'transformer': fit['test_transformer']},
    }
    blend_text = ', '.join(f'{name}={w:.2f}' for name, w in fit['blend_weights'].items())
    lgbm_text = ', '.join(f'{name}={w:.2f}' for name, w in fit['lgbm_objective_weights'].items())
    print(f'  validation blend: {blend_text} (LGBM bag internal: {lgbm_text}); '
          f'val tier={fit["validation_selection"]["tier_accuracy"]:.4f} '
          f'weighted_mae={fit["validation_selection"]["tier_weighted_mae"]:.4f}', flush=True)

    # Verify that the base (pre-tail) ensemble reconstruction matches the
    # fitted temperatures/weights, and that the final saved PMFs equal the
    # validation-selected tail blend applied on top of that base ensemble.
    for split in ('val', 'test'):
        rebuilt_base = normalize_mass(
            weights['lgbm'] * calibrated[split]['lgbm'] +
            weights['transformer'] * calibrated[split]['transformer'])
        if not np.allclose(rebuilt_base, fit[f'{split}_probability'], rtol=0, atol=1e-10):
            raise RuntimeError(f'Base ensemble reconstruction mismatch on {split}')
        expected_final = normalize_mass(
            (1.0 - tail['tail_blend_alpha']) * fit[f'{split}_probability'] +
            tail['tail_blend_alpha'] * tail[f'{split}_reconstructed'])
        if not np.allclose(expected_final, final_val_probability if split == 'val'
                           else final_test_probability, rtol=0, atol=1e-10):
            raise RuntimeError(f'Final tail-ensemble reconstruction mismatch on {split}')

    lgbm_aligned = _bundle(
        components['val']['times'], components['val']['truth'], calibrated['val']['lgbm'],
        components['test']['times'], components['test']['truth'], calibrated['test']['lgbm'],
    )
    trans_aligned = _bundle(
        components['val']['times'], components['val']['truth'], calibrated['val']['transformer'],
        components['test']['times'], components['test']['truth'], calibrated['test']['transformer'],
    )
    ensemble_bundle = _bundle(
        components['val']['times'], components['val']['truth'], final_val_probability,
        components['test']['times'], components['test']['truth'], final_test_probability,
    )
    _save_bundle(outdir / 'lgbm_predictions.npz', lgbm_aligned)
    _save_bundle(outdir / 'transformer_predictions.npz', trans_aligned)
    _save_bundle(outdir / 'ensemble_predictions.npz', ensemble_bundle)
    _atomic_json(outdir / 'config.json', asdict(config))

    comparisons = {}
    for split in ('val', 'test'):
        common = {
            'times': components[split]['times'],
            'truth': components[split]['truth'],
            'lgbm': calibrated[split]['lgbm'],
            'transformer': calibrated[split]['transformer'],
            'ensemble': final_val_probability if split == 'val' else final_test_probability,
        }
        comparisons[split] = {
            'ensemble_minus_lgbm': paired_day_bootstrap(
                common['times'], common['truth'], common['ensemble'], common['lgbm']),
            'ensemble_minus_transformer': paired_day_bootstrap(
                common['times'], common['truth'], common['ensemble'], common['transformer']),
            'transformer_minus_lgbm': paired_day_bootstrap(
                common['times'], common['truth'], common['transformer'], common['lgbm']),
        }

    history = {
        'schema': SCHEMA,
        'horizon': HORIZON,
        'tolerances': list(TIER_TOLS),
        'selected_lgbm_objective': selected,
        'lgbm_candidates': candidates,
        'lgbm_training': {k: v for k, v in lgbm_summary.items() if k != 'candidates'},
        'transformer': json.loads((outdir / 'transformer_training.json').read_text(encoding='utf-8')),
        'events': json.loads((outdir / 'event_training.json').read_text(encoding='utf-8')),
        'aligned_rows': {
            'val': int(len(components['val']['truth'])),
            'test': int(len(components['test']['truth'])),
        },
        'calibration': {
            'temperatures': fit['components'],
            'blend_weights': fit['blend_weights'],
            'lgbm_objective_weights': fit['lgbm_objective_weights'],
            'weight_lgbm': weights['lgbm'],
            'weight_transformer': weights['transformer'],
            'validation_selection': fit['validation_selection'],
            'tail_reconstruction': {
                'thresholds': [float(x) for x in EVENT_THRESHOLDS],
                'stack_models': tail['stack_models'],
                'tail_blend_alpha': float(tail['tail_blend_alpha']),
                'tail_blend_grid': tail['tail_blend_grid'],
                'validation_selection': tail['validation_selection'],
                'event_specialists': event_meta,
            },
        },
        'paired_day_bootstrap': comparisons,
        'data_contract': json.loads((outdir / 'data_contract.json').read_text(encoding='utf-8'))
            if (outdir / 'data_contract.json').exists() else None,
        'archive_revision_aware': False,
        'smoke': bool(config.smoke),
    }
    _atomic_json(outdir / 'training_history.json', history)

    metrics = evaluate_artifact(outdir, save=True)
    write_report(outdir, config, metrics, history)
    print(f'\nSaved tiered artifacts to {outdir}', flush=True)
    return metrics


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
def _pct(value):
    return f'{100.0 * float(value):.1f}%'


def _metric_line(entry):
    events = entry.get('events', {})
    g1 = events.get('ge5', {})
    g3 = events.get('ge7', {})
    return {
        'tier_acc': _pct(entry['tier_accuracy']),
        'wmae': f'{entry["tier_weighted_mae"]:.3f}',
        'acc05': _pct(entry['kp_accuracy_0_5']),
        'mae': f'{entry['kp_mae']:.3f}',
        'crps': f'{entry['crps']:.3f}',
        'g1_recall': '—' if g1.get('recall') is None else f'{100.0*g1["recall"]:.1f}%',
        'g3_recall': '—' if g3.get('recall') is None else f'{100.0*g3["recall"]:.1f}%',
    }


def _years_text(years):
    years = sorted(int(y) for y in years)
    if not years:
        return '—'
    return f'{years[0]}' if len(years) == 1 else f'{years[0]}–{years[-1]}'


def write_report(outdir: Path, config: TieredConfig, metrics: dict, history: dict):
    years_val = _years_text(config.years_val)
    lines = []
    lines.append('# Tiered 6-hour Kp model — отчёт\n')
    lines.append('## Постановка\n')
    lines.append('Цель — Kp 3-часового бина, содержащего `issue_time + 6 ч`. '
                 'Порог допустимой ошибки зависит от истинного Kp:\n')
    lines.append('| Истинный Kp | Допуск |\n|---|---:|\n| 0–4 | ±1.0 |\n| 4–6 | ±0.7 |\n| 6–9 | ±0.5 |\n')
    lines.append('Основная метрика — **tier accuracy** (доля попаданий в допуск своего тарифа). '
                 'Точечное решение — точное байесовское правило '
                 '`argmax_a P(|a - Kp| <= tol(Kp))`; порог берётся по истинному Kp, а не по кандидату. '
                 'Дополнительно считаются `tier_weighted_mae = mean(|ошибка| / tol(Kp))`, MAE, CRPS '
                 'и метрики G1+/G3+.\n')
    lines.append(f'Данные: train {_years_text(config.years_train)}, '
                 f'validation {years_val}, retrospective test {_years_text(config.years_test)}. '
                 f'Веса, температуры, blend и early stopping используют только validation {years_val}. '
                 'Тест не участвует в выборе.\n')

    lines.append('## Обучение\n')
    sel = history['selected_lgbm_objective']
    candidate_names = ' и '.join(f'`{name}`' for name in history['lgbm_candidates'])
    lines.append(f'- **LightGBM (boosting + bagging):** GBDT, 28 классов, до {config.lgbm_rounds} раундов, '
                 f'`feature_fraction={config.lgbm_feature_fraction}`, '
                 f'`bagging_fraction={config.lgbm_bagging_fraction}`, '
                 f'{len(config.lgbm_seeds)} seed-бэггинг-моделей; веса тарифов '
                 f'(active={config.active_weight}, storm={config.storm_weight}, severe={config.severe_weight}). '
                 f'Сравнены Boosted-варианты: {candidate_names} '
                 '(`tier` — кастомная tier-mass + excess-ошибка; '
                 '`weighted` — мультикласс с весами тарифов). Лучший одиночный по validation — '
                 f'**{sel}**; итоговый LGBM bag — валидационно взвешенная смесь кандидатов '
                 '(веса подобраны совместно с transformer в финальной смеси): '
                 + ', '.join(f"`{name.replace('lgbm_', '')}`={w:.2f}"
                             for name, w in history['calibration']['lgbm_objective_weights'].items())
                 + '.')
    lines.append(f'- **TieredTransformer:** causal transformer над {config.context_length}-часовым окном, '
                 'learnable forecast token поверх контекста, attention-pooling, '
                 'головы: 28-классовое распределение Kp, точечная голова и 3 вспомогательных '
                 'G1/G2/G3 event-головы. Loss: NLL + tier-mass + excess-расстояние, CRPS, '
                 'smooth-L1 + явный штраф за ошибку вне допуска, асимметричный штраф за '
                 'недооценку бурь (truth ≥ 5) и event BCE. Обучение по эпохам '
                 f'(batch={config.batch_size}, lr={config.learning_rate}, dropout={config.dropout}), '
                 'AdamW + cosine, early stopping по validation tier accuracy; '
                 f'{len(config.transformer_seeds)} seed-бэггинг-моделей.')
    trans_hist = history.get('transformer', {})
    epochs_info = []
    for model in trans_hist.get('models', []):
        epochs_info.append(f"seed {model['seed']}: best_epoch={model['best_epoch']}, "
                           f"val_tier={100.0*model['best_val_tier_accuracy']:.1f}%")
    if epochs_info:
        lines.append('- Эпохи/лучшие чекпоинты: ' + '; '.join(epochs_info) + '.')
    temp_text = ', '.join(
        f"{name}={entry['temperature']:.3f}"
        for name, entry in history['calibration']['temperatures'].items())
    blend_text = ', '.join(
        f"{name}={w:.2f}" for name, w in history['calibration']['blend_weights'].items())
    lines.append(f"- Сопоставлено строк: validation {history['aligned_rows']['val']}, "
                 f"test {history['aligned_rows']['test']}; температуры: {temp_text}; "
                 f"веса базовой смеси: {blend_text}.")
    events_summary = history.get('events', {})
    event_parts = []
    for key, entry in events_summary.get('models', {}).items():
        v = entry.get('validation', {})
        ap = v.get('row_ap')
        auc = v.get('row_auc')
        event_parts.append(
            f"Kp≥{key}: val pos={v.get('positives')}, "
            f"row AP={'—' if ap is None else format(ap, '.4f')}, "
            f"row AUC={'—' if auc is None else format(auc, '.4f')}")
    if event_parts:
        lines.append('- **Storm-специалисты (v2):** бинарные LightGBM-бэгги '
                     f"({len(events_summary.get('models', {}))} порога × "
                     f"{len(config.event_lgbm_seeds)} seed) с pos_weight из конфига; "
                     'early stopping только на validation 2023. ' + '; '.join(event_parts) + '.')
    tail_cfg = history.get('calibration', {}).get('tail_reconstruction', {})
    if tail_cfg:
        stack_kinds = ', '.join(
            f"{key}={entry.get('kind')}"
            for key, entry in tail_cfg.get('stack_models', {}).items())
        sel_tail = tail_cfg.get('validation_selection', {})
        lines.append('- **Tail-реконструкция PMF (v2):** validation-only логит-стек '
                     '`P(Kp≥t)` из tail-вероятности базовой PMF и бинарного '
                     f"специалиста для каждого порога ({stack_kinds}); затем "
                     'массы внутри Kp-диапазонов сохраняют форму базовой PMF и '
                     'пересчитываются под откалиброванные хвосты; итоговая PMF — '
                     f"смесь с validation-выбранным `alpha={tail_cfg.get('tail_blend_alpha'):.2f}` "
                     f"(val target-bin AP={sel_tail.get('tail5_ap', float('nan')):.4f}, "
                     f"CRPS={sel_tail.get('crps', float('nan')):.4f}).")
    lines.append('')

    lines.append('## Результаты\n')
    lines.append('| Split | Модель | Tier acc | Weighted MAE | ±0.5 | MAE | CRPS | G1+ recall | G3+ recall |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for split in ('val', 'test'):
        for name in ('lgbm_bag', 'transformer_bag', 'tiered_ensemble'):
            m = _metric_line(metrics['splits'][split]['models'][name])
            lines.append(f"| {split} | {name} | {m['tier_acc']} | {m['wmae']} | {m['acc05']} | "
                         f"{m['mae']} | {m['crps']} | {m['g1_recall']} | {m['g3_recall']} |")
    lines.append('')

    lines.append(f'## Диагностика бурь (test, {_years_text(config.years_test)})\n')
    lines.append('| Модель | Kp≥6: n / tier acc / bias / under-rate | Kp≥7: n / tier acc / bias / under-rate |')
    lines.append('|---|---|---|')
    for name in ('lgbm_bag', 'transformer_bag', 'tiered_ensemble'):
        e = metrics['splits']['test']['models'][name]
        cells = []
        for key in ('ge6', 'ge7'):
            h = e.get('high_kp', {}).get(key)
            if not h:
                cells.append('—')
            else:
                cells.append(f"{h['samples']} / {_pct(h['tier_accuracy'])} / "
                             f"{h['kp_bias']:+.2f} / {_pct(h['underprediction_rate'])}")
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    lines.append('')

    lines.append('### По тарифам (test)\n')
    lines.append('| Модель | quiet: tier acc / MAE | active: tier acc / MAE | storm: tier acc / MAE |')
    lines.append('|---|---:|---:|---:|')
    for name in ('lgbm_bag', 'transformer_bag', 'tiered_ensemble'):
        e = metrics['splits']['test']['models'][name]['by_tier']
        cells = []
        for tier in TIER_NAMES:
            t = e.get(tier)
            cells.append('—' if t is None else f"{_pct(t['tier_accuracy'])} / {t['kp_mae']:.3f}")
        lines.append(f"| {name} | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines.append('')

    lines.append('## Сравнение LGBM-кандидатов (validation 2023, только выбор)\n')
    lines.append('| Objective | Tier acc | Weighted MAE | ±0.5 | MAE | Kp≥6 tier acc |')
    lines.append('|---|---:|---:|---:|---:|---:|')
    for name, entry in history['lgbm_candidates'].items():
        v = entry['validation']
        storm = v.get('high_kp', {}).get('ge6', {}).get('tier_accuracy')
        lines.append(f"| {name} | {_pct(v['tier_accuracy'])} | {v['tier_weighted_mae']:.3f} | "
                     f"{_pct(v['kp_accuracy_0_5'])} | {v['kp_mae']:.3f} | "
                     f"{'—' if storm is None else _pct(storm)} |")
    lines.append(f'\nЛучший одиночный по validation: **{history["selected_lgbm_objective"]}**. '
                 'Итоговый LGBM bag смешивает кандидатов с весами '
                 '(подобраны совместно с transformer в финальной смеси): '
                 + ', '.join(f"`{name.replace('lgbm_', '')}`={w:.2f}"
                             for name, w in history['calibration']['lgbm_objective_weights'].items())
                 + '.\n')

    lines.append('## Парный day-block bootstrap (разница tier accuracy, п.п.)\n')
    lines.append('| Split | Сравнение | Δ, п.п. | 95% CI |')
    lines.append('|---|---|---:|---|')
    labels = {
        'tiered_ensemble_minus_lgbm': ('ensemble − lgbm', 'ensemble_minus_lgbm'),
        'tiered_ensemble_minus_transformer': ('ensemble − transformer', 'ensemble_minus_transformer'),
        'transformer_minus_lgbm': ('transformer − lgbm', 'transformer_minus_lgbm'),
    }
    for split in ('val', 'test'):
        for label, key in labels.values():
            c = history['paired_day_bootstrap'][split][key]
            lines.append(f"| {split} | {label} | {c['difference_pp']:+.2f} | "
                         f"[{c['ci95_pp'][0]:+.2f}; {c['ci95_pp'][1]:+.2f}] |")
    lines.append('')

    lines.append('## Ограничения\n')
    lines.append(f'- {_years_text(config.years_test)} — ретроспективный тест, уже использовавшийся в проекте; это не новый независимый holdout.')
    lines.append('- Архивная оценка использует прокси задержки публикации Kp (1 ч), а не оперативные vintage-снимки.')
    lines.append('- StormTransformer/tiered transformer не используют внешние предобученные веса; обучаются только на train 1995–2022.')
    lines.append('- Kp≥7 — редкий класс; доверительные интервалы по нему широкие, выводы по G3+ следует проверять на большем числе событий.')
    lines.append('- Модель намеренно смещает вероятностную массу и веса в сторону бурь; это может ухудшать MAE на спокойных участках.')
    lines.append('- При truth-зависимом допуске байесовское правило редко выбирает штормовые точечные значения из-за малой априорной вероятности бурь, поэтому tier accuracy на Kp≥6 остаётся низкой даже при ненулевом event recall G1+; точечные и событийные метрики следует читать вместе.')
    lines.append(f'- Температуры и веса смеси выбраны на validation {years_val}, поэтому validation-метрики немного оптимистичны; тест не участвовал в выборе.')
    lines.append('')
    _atomic_text(ROOT / 'TIERED_6H_REPORT.md', '\n'.join(lines))


# ---------------------------------------------------------------------------
# Config / CLI
# ---------------------------------------------------------------------------
def build_config(args):
    kwargs = dict(data_dir=args.data_dir, threads=args.threads, device=args.device)
    if args.output_dir:
        kwargs['output_dir'] = args.output_dir
    if args.stage == 'smoke':
        kwargs.update(
            output_dir=args.output_dir or str(ROOT / 'retrained_model_smoke'),
            years_train=[2022], years_val=[2023], years_test=[2024],
            smoke=True, epochs=2, patience=2, transformer_seeds=(42,),
            lgbm_seeds=(42,), lgbm_rounds=40, lgbm_early_stopping=10,
            d_model=64, nhead=4, num_encoder_layers=2, dim_feedforward=128,
            batch_size=64, context_length=48,
        )
    else:
        if args.epochs is not None:
            kwargs['epochs'] = args.epochs
        if args.lgbm_rounds is not None:
            kwargs['lgbm_rounds'] = args.lgbm_rounds
        if args.transformer_seeds is not None:
            kwargs['transformer_seeds'] = tuple(args.transformer_seeds)
        if args.lgbm_seeds is not None:
            kwargs['lgbm_seeds'] = tuple(args.lgbm_seeds)
        if args.lgbm_objectives is not None:
            kwargs['lgbm_objectives'] = tuple(args.lgbm_objectives)
        if args.context_length is not None:
            kwargs['context_length'] = args.context_length
    return TieredConfig(**kwargs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('smoke', 'all', 'lgbm', 'transformer', 'events', 'assemble'), default='all')
    ap.add_argument('--data-dir', default=str(DEFAULT_DATA))
    ap.add_argument('--output-dir', default=str(DEFAULT_OUTPUT))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--lgbm-rounds', type=int, default=None)
    ap.add_argument('--transformer-seeds', type=int, nargs='+', default=None)
    ap.add_argument('--lgbm-seeds', type=int, nargs='+', default=None)
    ap.add_argument('--lgbm-objectives', choices=('tier', 'weighted'), nargs='+', default=None)
    ap.add_argument('--context-length', type=int, default=None)
    args = ap.parse_args()

    outdir_path = Path(args.output_dir or DEFAULT_OUTPUT)
    saved_config = outdir_path / 'config.json'
    if args.stage == 'assemble' and saved_config.exists():
        payload = json.loads(saved_config.read_text(encoding='utf-8'))
        payload['data_dir'] = str(DEFAULT_DATA)
        config = config_from_dict(payload, output_dir=args.output_dir)
    else:
        config = build_config(args)
    outdir = Path(config.output_dir)
    print(f'stage={args.stage} output={outdir} smoke={config.smoke} device={config.device} '
          f'threads={config.threads} epochs={config.epochs} lgbm_rounds={config.lgbm_rounds}', flush=True)
    if args.stage == 'assemble':
        run_assemble(config, outdir)
        return

    outdir.mkdir(parents=True, exist_ok=True)
    _atomic_json(outdir / 'config.json', asdict(config))
    started = time.time()
    data = prepare_data(config)
    print(f"Prepared data in {time.time() - started:.1f}s: rows="
          f"{ {k: len(v[0]) for k, v in data['parts'].items()} } "
          f"features={data['parts']['train'][0].shape[1]}", flush=True)
    if args.stage == 'smoke':
        run_lgbm(config, data, outdir)
        run_transformer(config, data, outdir)
        run_events(config, data, outdir)
        run_assemble(config, outdir)
    elif args.stage == 'all':
        run_lgbm(config, data, outdir)
        run_transformer(config, data, outdir)
        run_events(config, data, outdir)
        run_assemble(config, outdir)
    elif args.stage == 'lgbm':
        run_lgbm(config, data, outdir)
    elif args.stage == 'transformer':
        run_transformer(config, data, outdir)
    elif args.stage == 'events':
        run_events(config, data, outdir)


if __name__ == '__main__':
    main()
