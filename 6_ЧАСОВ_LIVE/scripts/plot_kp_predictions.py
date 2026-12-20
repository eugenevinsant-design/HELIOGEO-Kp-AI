"""Plot observed Kp vs history-ensemble predictions (val 2023, test 2024-2025).

Display-only selection: each 3h target bin is represented by the latest
available issue row pointing to it (for the 6h horizon normally issue = T-4 h,
so causal observations end at issue-1 h = T-5 h).  This is distinct from the formal
TASK_SPEC target-bin evaluation, which scores each bin by the maximum over
its hourly issue rows; the formal validation/test metrics are stored in the
evaluation JSON files under this package.  The PMF of the selected row gives
the predicted expected Kp and tier point.  Alert probability P(Kp>=5) is
Platt-calibrated on validation target bins and the alert threshold is the
validation-selected cap-0.1 threshold.
"""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

MODEL_LABEL = 'LIVE — Прогноз на 6 часов'

import evaluate_final as ef  # noqa: E402
from swxlib.tiered_6h import KP_GRID, tier_point  # noqa: E402

SHARP_GAMMA = 7.0  # display default chosen by the user (slider gamma=7)
# Display-only peak scenario parameters (originally diagnosed at gamma=4).
# The boosted curve is sharp_gamma + PEAK_STD_K * sigma_gamma, optionally
# shifted left by DISPLAY_LEAD_BINS target bins (3 h each).  It is a purely
# visual "peak/lead scenario" and never changes probabilities, alerts or
# the formal TASK_SPEC evaluation.  The raw causal sharp forecast is kept
# as a separate trace.
PEAK_STD_K = 1.5
DISPLAY_LEAD_BINS = 1


def sharpened_stats(pmf, gamma: float = SHARP_GAMMA):
    """Mean and std of Kp under the re-normalized PMF^gamma distribution."""
    arr = np.asarray(pmf, dtype=float)
    p = np.clip(arr, 1e-12, None)
    w = p ** float(gamma)
    w /= w.sum(axis=1, keepdims=True)
    mean = w @ KP_GRID
    var = np.sum(w * (KP_GRID[None, :] - mean[:, None]) ** 2, axis=1)
    return mean, np.sqrt(np.maximum(var, 0.0))


def sharpened_expected(pmf, gamma: float = SHARP_GAMMA) -> np.ndarray:
    """Re-normalized PMF^gamma expected Kp (gamma=1 is the plain E[Kp])."""
    return sharpened_stats(pmf, gamma)[0]


def peak_display_curve(times, pmf, gamma: float = SHARP_GAMMA,
                       k: float = PEAK_STD_K,
                       lead_bins: int = DISPLAY_LEAD_BINS) -> np.ndarray:
    """Display-only boosted and optionally left-shifted peak scenario."""
    mean, std = sharpened_stats(pmf, gamma)
    boosted = np.clip(mean + float(k) * std, 0.0, 9.0)
    if int(lead_bins) == 0:
        return boosted
    series = pd.Series(boosted, index=pd.DatetimeIndex(times))
    shifted = series.reindex(pd.DatetimeIndex(times) + pd.Timedelta(hours=3 * int(lead_bins)))
    return shifted.to_numpy(dtype=float)


def load_split(path: Path, split: str, row_rule: str = 'latest_issue',
               peak_k: float = PEAK_STD_K,
               lead_bins: int = DISPLAY_LEAD_BINS):
    with np.load(path, allow_pickle=False) as z:
        issue = pd.DatetimeIndex(z[f'{split}_issue_time'].astype('datetime64[ns]'))
        truth = z[f'{split}_truth'].astype(float)
        pmf = z[f'{split}_probability'].astype(float)
    pmf = pmf / np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)
    tail = ef.tail_probability(pmf, ef.STORM_THRESHOLD)
    frame = pd.DataFrame({
        'issue_time': issue,
        'target_bin': ef.target_bins(issue),
        'truth': truth,
        'tail': tail,
        'row': np.arange(len(issue)),
    })
    if row_rule == 'latest_issue':
        idx = frame.groupby('target_bin')['issue_time'].idxmax().to_numpy()
    elif row_rule == 'max_score':
        idx = frame.groupby('target_bin')['tail'].idxmax().to_numpy()
    else:
        raise ValueError(f'Unknown row_rule: {row_rule}')
    chosen = frame.iloc[idx].set_index('target_bin').sort_index()
    chosen['observation_cutoff'] = chosen['issue_time'] - pd.Timedelta(hours=1)
    chosen_pmf = pmf[chosen['row'].to_numpy()]
    chosen['expected_kp'] = chosen_pmf @ KP_GRID
    chosen['sharp_kp'], chosen['sharp_std'] = sharpened_stats(chosen_pmf, SHARP_GAMMA)
    chosen['tier_point'] = tier_point(chosen_pmf)
    chosen['peak_kp'] = peak_display_curve(
        chosen.index, chosen_pmf, SHARP_GAMMA, peak_k, lead_bins)
    # 10-90% PMF quantiles for an honest uncertainty band (display only).
    cdf = np.cumsum(chosen_pmf, axis=1)
    idx10 = (cdf < 0.10).sum(axis=1).clip(0, len(KP_GRID) - 1)
    idx90 = (cdf < 0.90).sum(axis=1).clip(0, len(KP_GRID) - 1)
    chosen['q10_kp'] = KP_GRID[idx10]
    chosen['q90_kp'] = KP_GRID[idx90]
    chosen['pmf'] = list(chosen_pmf)
    chosen['selected_row'] = chosen['row']
    chosen = chosen.drop(columns=['row'])
    return chosen.reset_index()


def storm_spans(times, mask):
    """Return list of (start, end) datetime intervals for contiguous mask runs."""
    spans = []
    in_run = False
    start = None
    for i, flag in enumerate(mask):
        if flag and not in_run:
            in_run, start = True, times[i]
        if in_run and (not flag or i == len(mask) - 1):
            end_i = i - 1 if not flag else i
            spans.append((start, times[end_i]))
            in_run = False
    return spans


def plot_timeseries(bins: pd.DataFrame, title: str, threshold: float,
                    outpath: Path, figsize=(18, 7),
                    peak_k: float = PEAK_STD_K,
                    lead_bins: int = DISPLAY_LEAD_BINS) -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=figsize, sharex=True,
        gridspec_kw={'height_ratios': [1.6, 1.0], 'hspace': 0.08})
    times = pd.DatetimeIndex(bins['target_bin'])
    truth = bins['truth'].to_numpy(dtype=float)
    expected = bins['expected_kp'].to_numpy(dtype=float)
    sharp = bins['sharp_kp'].to_numpy(dtype=float)
    peak = bins['peak_kp'].to_numpy(dtype=float)
    point = bins['tier_point'].to_numpy(dtype=float)
    prob = bins['calibrated'].to_numpy(dtype=float)

    # Shade all target bins with observed Kp >= 5 in both panels.
    storm_mask = truth >= ef.STORM_THRESHOLD
    for start, end in storm_spans(times, storm_mask):
        ax1.axvspan(start, end, color='#e63946', alpha=0.10, lw=0)
        ax2.axvspan(start, end, color='#e63946', alpha=0.10, lw=0)

    if 'q10_kp' in bins.columns and 'q90_kp' in bins.columns:
        ax1.fill_between(times, bins['q10_kp'].to_numpy(dtype=float),
                         bins['q90_kp'].to_numpy(dtype=float),
                         color='#1d70b8', alpha=0.12, lw=0,
                         label='80% интервал PMF (10–90%)')
    ax1.plot(times, sharp, color='#6ba3d6', lw=0.9, alpha=0.85, ls=':',
             label=f'Причинный резкий прогноз (PMF^{SHARP_GAMMA:g})')
    lead_label = (f', сдвиг −{lead_bins * 3}ч' if lead_bins else '')
    ax1.plot(times, peak, color='#0b4f8a', lw=1.45, alpha=0.98,
             label=f'Пиковый сценарий (+{peak_k:g}σ{lead_label}; display-only)')
    ax1.plot(times, expected, color='#8bb8e8', lw=0.9, alpha=0.9, ls='--',
             label='Плавный E[Kp] (PMF^1)')
    ax1.plot(times, point, color='#f4a261', lw=0.7, alpha=0.8,
             label='Предсказанный tier-point Kp')
    # Observed Kp including storm segments, highlighted.
    ax1.plot(times, truth, color='#222222', lw=0.9, alpha=0.95,
             label='Наблюдаемый Kp (target bin)')
    ax1.plot(times[storm_mask], truth[storm_mask], '.', color='#d62828',
             ms=3.5, label='Наблюдаемый Kp >= 5')
    ax1.axhline(5.0, color='#d62828', ls='--', lw=1.0)
    ax1.set_ylim(0.0, 9.5)
    ax1.set_ylabel('Kp (0–9)')
    ax1.set_title(title)
    ax1.grid(alpha=0.2, lw=0.5)
    ax1.legend(loc='upper right', ncol=3, fontsize=7.5, framealpha=0.92)

    ax2.plot(times, prob, color='#1d70b8', lw=1.0,
             label='Калиброванная P(Kp>=5)')
    ax2.axhline(threshold, color='#d62828', ls='--', lw=1.1,
                label=f'Порог алерта val cap 0.1 = {threshold:.3f}')
    ax2.set_ylim(-0.01, 1.0)
    ax2.set_ylabel('Вероятность')
    ax2.set_xlabel('UTC target-бин (начало 3-часового интервала)')
    ax2.grid(alpha=0.2, lw=0.5)
    ax2.legend(loc='upper right', ncol=2, fontsize=8, framealpha=0.9)
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    for label in ax2.get_xticklabels():
        label.set_rotation(45)
        label.set_ha('right')

    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_scatter(all_bins: dict, threshold: float, outpath: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True, sharey=True)
    for ax, (name, bins) in zip(axes, all_bins.items()):
        truth = bins['truth'].to_numpy(dtype=float)
        expected = bins['expected_kp'].to_numpy(dtype=float)
        sharp = bins['sharp_kp'].to_numpy(dtype=float)
        point = bins['tier_point'].to_numpy(dtype=float)
        ax.scatter(truth, sharp, s=8, alpha=0.35, color='#1d70b8',
                   label=f'Причинный резкий прогноз (γ={SHARP_GAMMA:g})', rasterized=True)
        ax.plot([0, 9], [0, 9], color='#222222', lw=1.0, ls='--',
                label='Идеальное совпадение')
        ax.axvline(5.0, color='#d62828', lw=0.9, ls=':')
        ax.axhline(5.0, color='#d62828', lw=0.9, ls=':')
        mae = float(np.mean(np.abs(sharp - truth)))
        corr = float(np.corrcoef(truth, sharp)[0, 1])
        mae_e = float(np.mean(np.abs(expected - truth)))
        mae_pt = float(np.mean(np.abs(point - truth)))
        ax.set_title(f'{name}\n'
                     f'MAE резк.={mae:.2f}, MAE E={mae_e:.2f}, MAE tier={mae_pt:.2f}, r={corr:.3f}')
        ax.set_xlabel('Наблюдаемый Kp')
        if ax is axes[0]:
            ax.set_ylabel('Резкий прогноз Kp')
        ax.set_xlim(0.0, 9.2)
        ax.set_ylim(0.0, 9.2)
        ax.grid(alpha=0.2, lw=0.5)
        ax.legend(loc='upper left', fontsize=8, framealpha=0.9)
    fig.suptitle('Сравнение наблюдаемого и причинного резкого прогноза Kp на target-бинах')
    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=160, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', type=Path,
                        default=PACKAGE_ROOT / 'model' / 'ensemble_predictions.npz')
    parser.add_argument('--row-rule', choices=('latest_issue', 'max_score'),
                        default='latest_issue')
    parser.add_argument('--outdir', type=Path,
                        default=PACKAGE_ROOT / 'plots')
    parser.add_argument('--peak-std-k', type=float, default=PEAK_STD_K,
                        help='Display-only peak boost in PMF-sigma units (0 disables amplitude boost)')
    parser.add_argument('--display-lead-bins', type=int, choices=(0, 1), default=DISPLAY_LEAD_BINS,
                        help='Display-only left shift in 3h target bins (not causal, not for alerts)')
    args = parser.parse_args()
    bundle = args.bundle if args.bundle.is_absolute() else PACKAGE_ROOT / args.bundle
    bundle = bundle.resolve()
    row_rule = args.row_rule
    peak_k = float(args.peak_std_k)
    lead_bins = int(args.display_lead_bins)
    outdir = args.outdir if args.outdir.is_absolute() else PACKAGE_ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    val = load_split(bundle, 'val', row_rule=row_rule,
                     peak_k=peak_k, lead_bins=lead_bins)
    test = load_split(bundle, 'test', row_rule=row_rule,
                      peak_k=peak_k, lead_bins=lead_bins)

    # Validation-only Platt calibrator for G1+ and validation-fixed alarm threshold.
    def cal_bins(bins: pd.DataFrame, calibrator: dict) -> pd.DataFrame:
        out = bins.copy()
        out['calibrated'] = ef.apply_calibrator(
            out['tail'].to_numpy(dtype=float), calibrator)
        return out

    val_bins = ef.build_target_bins(
        val['target_bin'].to_numpy(dtype='datetime64[ns]'),
        val['truth'].to_numpy(dtype=float),
        val['tail'].to_numpy(dtype=float),
    )
    calibrator = ef.fit_calibrator(
        val_bins['score'].to_numpy(dtype=float),
        (val_bins['truth'].to_numpy(dtype=float) >= 5.0).astype(int),
    )
    sel = ef.select_threshold_fp_day(
        val_bins.assign(score=ef.apply_calibrator(
            val_bins['score'].to_numpy(dtype=float), calibrator)),
        0.1,
    )
    threshold = float(sel['threshold'])
    val = cal_bins(val, calibrator)
    test = cal_bins(test, calibrator)

    metrics = {
        '_meta': {
            'bundle': str(bundle.relative_to(PACKAGE_ROOT)) if bundle.is_relative_to(PACKAGE_ROOT) else str(bundle),
            'row_rule': row_rule,
            'display_only_note': (
                'Static plots show one issue row per target bin; latest_issue is '
                'the latest operational forecast for the 6h horizon '
                '(normally issue=T-4h, causal cutoff=T-5h). '
                'Formal target-bin evaluation uses max score over all hourly rows '
                '(TASK_SPEC.md) and is reported separately.'
            ),
            'sharp_gamma': SHARP_GAMMA,
            'peak_std_k': peak_k,
            'display_lead_bins': lead_bins,
            'peak_display_note': (
                'Peak scenario is display-only: sharp_gamma + peak_std_k * '
                'sigma_gamma, then optionally shifted left by display_lead_bins '
                'target bins (3h each). It is NOT a causal forecast, does not '
                'alter model probabilities/alerts/formal metrics, and the raw '
                'causal sharp forecast is shown separately as a dotted line.'
            ),
        }
    }
    periods = {
        'val_2023': val,
        'test_2024': test[test['target_bin'].dt.year == 2024].reset_index(drop=True),
        'test_2025': test[test['target_bin'].dt.year == 2025].reset_index(drop=True),
        'test_2024_2025': test,
    }
    for key, bins in periods.items():
        truth = bins['truth'].to_numpy(dtype=float)
        expected = bins['expected_kp'].to_numpy(dtype=float)
        sharp = bins['sharp_kp'].to_numpy(dtype=float)
        peak = bins['peak_kp'].to_numpy(dtype=float)
        peak_ok = np.isfinite(peak)
        point = bins['tier_point'].to_numpy(dtype=float)
        metrics[key] = {
            'bins': int(len(bins)),
            'storm_bins': int((truth >= 5.0).sum()),
            'mae_expected_kp': float(np.mean(np.abs(expected - truth))),
            'mae_sharp_kp': float(np.mean(np.abs(sharp - truth))),
            'mae_peak_display_kp': float(np.mean(np.abs(peak[peak_ok] - truth[peak_ok]))),
            'mae_tier_point': float(np.mean(np.abs(point - truth))),
            'corr_expected_kp': float(np.corrcoef(truth, expected)[0, 1]),
            'corr_sharp_kp': float(np.corrcoef(truth, sharp)[0, 1]),
            'sharp_gamma': SHARP_GAMMA,
            'threshold': threshold,
        }
        label = {'val_2023': 'Validation 2023',
                 'test_2024': 'Test 2024',
                 'test_2025': 'Test 2025',
                 'test_2024_2025': 'Test 2024–2025'}[key]
        scenario = (f', пиковый сценарий +{peak_k:g}σ'
                    + (f', сдвиг −{lead_bins * 3}ч' if lead_bins else '')
                    + ' — display-only')
        title = (f'{label}: наблюдаемый Kp и прогноз ({MODEL_LABEL}, '
                 f'latest issue, данные до issue−1ч{scenario})')
        plot_timeseries(
            bins, title, threshold,
            outdir / f'kp_timeseries_{key}.png',
            figsize=(18, 6.5) if key != 'test_2024_2025' else (24, 7),
            peak_k=peak_k, lead_bins=lead_bins,
        )

    plot_scatter(
        {'Validation 2023': val, 'Test 2024–2025': test},
        threshold,
        outdir / 'kp_pred_vs_actual_scatter.png',
    )

    import json
    (outdir / 'plot_metrics.json').write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f'Saved plots to {outdir}')


if __name__ == '__main__':
    main()
