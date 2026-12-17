"""Compare the tiered 3h model with existing 3h baselines on identical rows."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from swxlib.dataset import completed_kp_proxy, load_hourly_frame
from swxlib.horizon_best import load_cache_any
from swxlib.probability import normalize_mass
from swxlib.tiered_3h import tier_metrics, tier_point
from scripts.tiered_3h import paired_day_bootstrap


def _load_tiered(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _metrics_from_point(point, y):
    m = tier_metrics(np.asarray(point, dtype=float), np.asarray(y, dtype=float))
    h = m.get('high_kp', {}).get('ge6', {})
    return {
        'samples': int(len(y)),
        'tier_accuracy': float(m['tier_accuracy']),
        'tier_weighted_mae': float(m['tier_weighted_mae']),
        'kp_accuracy_0_5': float(m['kp_accuracy_0_5']),
        'kp_mae': float(m['kp_mae']),
        'ge6_tier_accuracy': None if not h else float(h['tier_accuracy']),
        'ge6_bias': None if not h else float(h['kp_bias']),
        'ge6_samples': 0 if not h else int(h['samples']),
        'events': m['events'],
    }


def _metrics(p, y):
    point = tier_point(normalize_mass(p))
    return _metrics_from_point(point, y)


def main():
    raw = load_hourly_frame(list(range(2014, 2026)), strict=True)
    ens = _load_tiered(ROOT / 'models/tiered_3h_v1/ensemble_predictions.npz')
    lgbm_bundle = _load_tiered(ROOT / 'models/tiered_3h_v1/lgbm_predictions.npz')
    trans_bundle = _load_tiered(ROOT / 'models/tiered_3h_v1/transformer_predictions.npz')
    report = {'rows_reference': 'tiered_3h_v1 ensemble rows', 'splits': {}}
    for split in ('val', 'test'):
        times = ens[f'{split}_issue_time'].astype('datetime64[ns]')
        truth = ens[f'{split}_truth'].astype(float)
        prob = ens[f'{split}_probability'].astype(float)
        out = {'models': {
            'tiered_ensemble': _metrics(prob, truth),
            'tiered_lgbm': _metrics(lgbm_bundle[f'{split}_probability'].astype(float), truth),
            'tiered_transformer': _metrics(trans_bundle[f'{split}_probability'].astype(float), truth),
        }}
        # Existing 3h baselines, joined to exact same UTC issue times.
        l2 = load_cache_any(ROOT / f'models/lgbm_v2/{split}_predictions.npz')
        nn = load_cache_any(ROOT / f'models/horizon_best_v1/{split}_neural.npz')
        common, it, il = np.intersect1d(times, l2['times'], assume_unique=True, return_indices=True)
        hi_l = l2['horizons'].index(3)
        if not np.allclose(l2['truth'][il, hi_l], truth[it], atol=1e-6):
            raise ValueError(f'Truth mismatch for existing LightGBM cache on {split}')
        for j, name in enumerate(l2['names']):
            out['models'][f'old_{name}'] = _metrics(l2['probability'][il, hi_l, j], truth[it])
            out['models'][f'old_{name}']['common_rows'] = int(len(common))
        common_n, itn, inn = np.intersect1d(times, nn['times'], assume_unique=True, return_indices=True)
        hi_n = nn['horizons'].index(3)
        if not np.allclose(nn['truth'][inn, hi_n], truth[itn], atol=1e-6):
            raise ValueError(f'Truth mismatch for existing neural cache on {split}')
        for j, name in enumerate(nn['names']):
            out['models'][f'old_{name}'] = _metrics(nn['probability'][inn, hi_n, j], truth[itn])
            out['models'][f'old_{name}']['common_rows'] = int(len(common_n))
        # Persistence proxy and raw issue Kp on exactly the tiered rows.
        idx = pd.DatetimeIndex(times)
        proxy = completed_kp_proxy(raw).reindex(idx).to_numpy(dtype=float)
        ok = np.isfinite(proxy)
        out['models']['persistence_proxy'] = _metrics_from_point(proxy[ok], truth[ok])
        out['models']['persistence_proxy']['samples'] = int(ok.sum())
        kp_issue = raw['kp'].reindex(idx).to_numpy(dtype=float)
        ok2 = np.isfinite(kp_issue)
        out['models']['kp_issue'] = _metrics_from_point(kp_issue[ok2], truth[ok2])
        out['models']['kp_issue']['samples'] = int(ok2.sum())
        # Paired comparison on old transformer common rows.
        out['paired_vs_old_transformer'] = paired_day_bootstrap(
            times[itn], truth[itn], prob[itn], nn['probability'][inn, hi_n, nn['names'].index('transformer')])
        out['paired_vs_old_lgbm'] = paired_day_bootstrap(
            times[it], truth[it], prob[it], l2['probability'][il, hi_l, l2['names'].index('lgbm')])
        report['splits'][split] = out
    path = ROOT / 'TIERED_3H_COMPARISON.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False), encoding='utf-8')
    lines = [
        '# Tiered 3h model — сравнение с кэшированными 3h baseline\n',
        'Новая модель оценена на всех допустимых строках 3h-таргета; старые 3h-кэши '
        'переоценены на точном пересечении UTC issue time. Все PMF оценены одним и тем же '
        'tier-оптимальным точечным правилом и truth-зависимым допуском, поэтому это '
        'сравнение именно для tier-задачи, а не пересчёт их исходных метрик.\n',
    ]
    for split in ('val', 'test'):
        lines.append(f'## {split}\n')
        lines.append('| Model | n | Tier acc | Weighted MAE | ±0.5 | MAE | Kp≥6 tier acc | G1+ recall |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
        for name, m in report['splits'][split]['models'].items():
            g1 = m['events']['ge5']['recall']
            g1_text = '—' if g1 is None else f'{100.0 * g1:.1f}%'
            ge6 = '—' if m['ge6_tier_accuracy'] is None else f'{100.0 * m["ge6_tier_accuracy"]:.1f}%'
            lines.append(f"| {name} | {m['samples']} | {100.0 * m['tier_accuracy']:.1f}% | "
                         f"{m['tier_weighted_mae']:.3f} | {100.0 * m['kp_accuracy_0_5']:.1f}% | "
                         f"{m['kp_mae']:.3f} | {ge6} | {g1_text} |")
        lines.append('')
        for key, label in (('paired_vs_old_transformer', 'ensemble − old transformer'),
                           ('paired_vs_old_lgbm', 'ensemble − old LGBM')):
            c = report['splits'][split][key]
            lines.append(f"- {label}: {c['difference_pp']:+.2f} п.п., "
                         f"95% CI [{c['ci95_pp'][0]:+.2f}; {c['ci95_pp'][1]:+.2f}] "
                         f"({c['samples']} строк, {c['days']} дней).")
        lines.append('')
    lines.append('## Оговорки\n')
    lines.append('- Старые 3h-модели обучались под другую постановку (глобальный ±0.5), '
                 'поэтому их переоценка полезна как ориентир, но не как полностью равный baseline.')
    lines.append('- 2024–2025 — ретроспективный тест, уже использовавшийся в проекте.')
    lines.append('')
    md_path = ROOT / 'TIERED_3H_COMPARISON.md'
    md_path.write_text('\n'.join(lines), encoding='utf-8')
    for split in ('val', 'test'):
        print(f'=== {split} ===')
        for name, m in report['splits'][split]['models'].items():
            print(f"{name:22s} n={m['samples']:6d} tier={m['tier_accuracy']:.4f} "
                  f"wmae={m['tier_weighted_mae']:.4f} acc05={m['kp_accuracy_0_5']:.4f} "
                  f"mae={m['kp_mae']:.4f} ge6={m['ge6_tier_accuracy']}")
        c = report['splits'][split]['paired_vs_old_transformer']
        print(f"paired ensemble - old_transformer: {c['difference_pp']:+.2f} pp, 95% CI {c['ci95_pp']}")
    print(f'Saved {path} and {md_path}')


if __name__ == '__main__':
    main()
