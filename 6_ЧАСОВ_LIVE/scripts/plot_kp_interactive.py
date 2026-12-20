"""Create a self-contained interactive HTML dashboard for Kp predictions.

Open `plots/kp_interactive.html` in any modern browser.  The file embeds
Plotly.js and all target-bin data, so no network access is required.  Tabs
switch between validation 2023, test 2024, test 2025, full test 2024-2025 and
the actual-vs-predicted scatter; every chart supports wheel zoom, pan,
hover, range-selector buttons and a bottom range slider.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.offline as po

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

MODEL_LABEL = 'LIVE — Прогноз на 6 часов'

import evaluate_final as ef  # noqa: E402
from plot_kp_predictions import load_split  # noqa: E402
from swxlib.tiered_6h import HORIZON, KP_GRID, tier_point  # noqa: E402

DEFAULT_GAMMA = 5.0  # display default matching the published LIVE dashboard (slider gamma=5)
# Display-only peak/lead scenario (originally diagnosed at validation-2023 gamma=4).
PEAK_STD_K = 1.5
DISPLAY_LEAD_BINS = 1


def sharpened_expected(pmf, gamma: float = DEFAULT_GAMMA) -> np.ndarray:
    """Re-normalized PMF^gamma expected Kp (gamma=1 is the plain E[Kp])."""
    arr = np.asarray(pmf)
    if arr.dtype == object:
        arr = np.vstack([np.asarray(row, dtype=float) for row in pmf])
    else:
        arr = arr.astype(float, copy=False)
    p = np.clip(arr, 1e-12, None)
    w = p ** float(gamma)
    w /= w.sum(axis=1, keepdims=True)
    return w @ KP_GRID


def _iso(times) -> list[str]:
    return [pd.Timestamp(t).strftime('%Y-%m-%d %H:%M') for t in times]


def _prepare(bins: pd.DataFrame, time_col: str = 'target_bin') -> dict:
    truth = bins['truth'].to_numpy(dtype=float)
    pmf = np.vstack(bins['pmf'].to_numpy())
    return {
        'time': _iso(bins[time_col]),
        'target': _iso(bins['target_bin']),
        'issue': _iso(bins['issue_time']),
        'cutoff': _iso(bins['observation_cutoff']),
        'truth': np.round(truth, 3).tolist(),
        'expected': np.round(bins['expected_kp'].to_numpy(dtype=float), 3).tolist(),
        'q10': np.round(bins['q10_kp'].to_numpy(dtype=float), 3).tolist(),
        'q90': np.round(bins['q90_kp'].to_numpy(dtype=float), 3).tolist(),
        'tier': np.round(bins['tier_point'].to_numpy(dtype=float), 3).tolist(),
        'prob': np.round(bins['calibrated'].to_numpy(dtype=float), 4).tolist(),
        'storm': (truth >= 5.0).astype(int).tolist(),
        'pmf': np.round(pmf, 4).tolist(),
    }


def load_hourly(path: Path, split: str) -> pd.DataFrame:
    """All hourly issue rows for the time-series display (1h step).

    Each hourly issue row points to a 3-hour target bin; display x is
    issue_time + 6h, which lies inside that target bin (hourly grid).
    Truth is the 3-hour Kp index of the target bin, repeated on its three
    hourly display points.
    """
    with np.load(path, allow_pickle=False) as z:
        issue = pd.DatetimeIndex(z[f'{split}_issue_time'].astype('datetime64[ns]'))
        truth = z[f'{split}_truth'].astype(float)
        pmf = z[f'{split}_probability'].astype(float)
    pmf = pmf / np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)
    target_bin = ef.target_bins(issue)
    cdf = np.cumsum(pmf, axis=1)
    idx10 = (cdf < 0.10).sum(axis=1).clip(0, len(KP_GRID) - 1)
    idx90 = (cdf < 0.90).sum(axis=1).clip(0, len(KP_GRID) - 1)
    frame = pd.DataFrame({
        'time': issue + pd.Timedelta(hours=HORIZON),
        'issue_time': issue,
        'target_bin': target_bin,
        'observation_cutoff': issue - pd.Timedelta(hours=1),
        'truth': truth,
        'tail': ef.tail_probability(pmf, ef.STORM_THRESHOLD),
        'pmf': list(pmf),
        'expected_kp': pmf @ KP_GRID,
        'q10_kp': KP_GRID[idx10],
        'q90_kp': KP_GRID[idx90],
        'tier_point': tier_point(pmf),
    })
    return frame.sort_values('time').reset_index(drop=True)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', type=Path,
                        default=PACKAGE_ROOT / 'model' / 'ensemble_predictions.npz')
    parser.add_argument('--row-rule', choices=('latest_issue', 'max_score'),
                        default='latest_issue')
    parser.add_argument('--outdir', type=Path,
                        default=PACKAGE_ROOT / 'plots')
    args = parser.parse_args()
    bundle = args.bundle if args.bundle.is_absolute() else PACKAGE_ROOT / args.bundle
    bundle = bundle.resolve()
    row_rule = args.row_rule
    outdir = args.outdir if args.outdir.is_absolute() else PACKAGE_ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    bundle_label = MODEL_LABEL

    val = load_split(bundle, 'val', row_rule=row_rule)
    test = load_split(bundle, 'test', row_rule=row_rule)
    val_hourly = load_hourly(bundle, 'val')
    test_hourly = load_hourly(bundle, 'test')

    val_bins = ef.build_target_bins(
        val['target_bin'].to_numpy(dtype='datetime64[ns]'),
        val['truth'].to_numpy(dtype=float),
        val['tail'].to_numpy(dtype=float),
    )
    calibrator = ef.fit_calibrator(
        val_bins['score'].to_numpy(dtype=float),
        (val_bins['truth'].to_numpy(dtype=float) >= 5.0).astype(int),
    )
    val['calibrated'] = ef.apply_calibrator(
        val['tail'].to_numpy(dtype=float), calibrator)
    test['calibrated'] = ef.apply_calibrator(
        test['tail'].to_numpy(dtype=float), calibrator)
    val_hourly['calibrated'] = ef.apply_calibrator(
        val_hourly['tail'].to_numpy(dtype=float), calibrator)
    test_hourly['calibrated'] = ef.apply_calibrator(
        test_hourly['tail'].to_numpy(dtype=float), calibrator)
    val_cal_bins = val_bins.assign(score=ef.apply_calibrator(
        val_bins['score'].to_numpy(dtype=float), calibrator))
    sel = ef.select_threshold_fp_day(val_cal_bins, 0.1)
    threshold = float(sel['threshold'])

    datasets = {
        'val_2023': ('Validation 2023', _prepare(val_hourly, time_col='time')),
        'test_2024': ('Test 2024', _prepare(
            test_hourly[test_hourly['target_bin'].dt.year == 2024],
            time_col='time')),
        'test_2025': ('Test 2025', _prepare(
            test_hourly[test_hourly['target_bin'].dt.year == 2025],
            time_col='time')),
        'test_full': ('Test 2024–2025', _prepare(test_hourly, time_col='time')),
    }

    scatter_data = {}
    for key, bins in (('val', val), ('test', test)):
        truth = bins['truth'].to_numpy(dtype=float)
        expected = sharpened_expected(bins['pmf'].to_numpy(), DEFAULT_GAMMA)
        scatter_data[key] = {
            'x': np.round(truth, 3).tolist(),
            'y': np.round(expected, 3).tolist(),
            'mae': float(np.mean(np.abs(expected - truth))),
            'corr': float(np.corrcoef(truth, expected)[0, 1]),
        }

    plotlyjs = po.get_plotlyjs()
    html = TMPL.replace('__PLOTLYJS__', plotlyjs)
    html = html.replace('__DATA__', json.dumps({
        'datasets': datasets,
        'threshold': threshold,
        'scatter': scatter_data,
        'grid': KP_GRID.tolist(),
        'sharpness': DEFAULT_GAMMA,
        'peak_std_k': PEAK_STD_K,
        'display_lead_bins': DISPLAY_LEAD_BINS,
        'bundle_label': bundle_label,
        'bundle_path': str(bundle.relative_to(PACKAGE_ROOT)) if bundle.is_relative_to(PACKAGE_ROOT) else str(bundle),
        'row_rule': row_rule,
        'display_step_hours': 1,
    }, ensure_ascii=False))
    out = outdir / 'kp_interactive.html'
    out.write_text(html, encoding='utf-8')
    print(f'Saved {out} ({out.stat().st_size / 1e6:.2f} MB)')


TMPL = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Kp: наблюдаемые значения и прогноз</title>
<style>
  body { font-family: Segoe UI, Arial, sans-serif; margin: 0; background: #f5f7fa; color: #1f2933; }
  .wrap { max-width: 1600px; margin: 0 auto; padding: 16px 20px 30px; }
  h1 { font-size: 20px; margin: 0 0 4px; }
  .sub { color: #52606d; font-size: 13px; margin-bottom: 14px; line-height: 1.45; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  .tab { border: 1px solid #c7d2de; background: #fff; color: #1f2933; padding: 8px 14px;
         border-radius: 6px; cursor: pointer; font-size: 14px; }
  .tab:hover { background: #eef4fb; }
  .tab.active { background: #1d70b8; color: #fff; border-color: #1d70b8; }
  .panel { display: none; background: #fff; border-radius: 8px; padding: 8px;
           box-shadow: 0 1px 4px rgba(0,0,0,.08); }
  .panel.active { display: block; }
  .hint { margin-top: 10px; color: #52606d; font-size: 12px; line-height: 1.5; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
              padding: 10px 12px 4px; border-bottom: 1px solid #e6ecf2; }
  .controls button { border: 1px solid #c7d2de; background: #fff; color: #1f2933;
              padding: 6px 11px; border-radius: 6px; cursor: pointer; font-size: 13px; }
  .controls button:hover { background: #eef4fb; }
  .controls button.primary { background: #1d70b8; color: #fff; border-color: #1d70b8; }
  .controls button:disabled { opacity: .45; cursor: default; }
  .range-label { color: #52606d; font-size: 12px; margin-left: 4px; white-space: nowrap; }
  .controls .tip { color: #7b8794; font-size: 12px; margin-left: auto; }
  .sharp-control { display: inline-flex; align-items: center; gap: 6px; font-size: 12px;
                   color: #334e68; background: #f5f8fc; border: 1px solid #d9e2ec;
                   border-radius: 6px; padding: 4px 9px; white-space: nowrap; }
  .sharp-control input[type=range] { width: 110px; accent-color: #1d70b8; cursor: pointer; }
  .sharp-control b { color: #1d70b8; min-width: 32px; display: inline-block; }
  .sharp-metrics { color: #52606d; font-size: 12px; white-space: nowrap; }
  #plot { width: 100%; height: 760px; min-height: 360px; resize: vertical; }
  #scatter { width: 100%; height: 620px; min-height: 360px; resize: vertical; }
  .panel.expanded { position: fixed; inset: 0; z-index: 1000; border-radius: 0;
                    display: flex !important; flex-direction: column; padding: 8px 12px;
                    background: #fff; box-sizing: border-box; }
  .panel.expanded #plot, .panel.expanded #scatter { flex: 1 1 auto; height: auto !important;
                    min-height: 0; resize: none; }
  .panel.expanded .hint { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Kp: наблюдаемые уровни и прогноз <span id="model-label">LIVE — Прогноз на 6 часов</span></h1>
  <div class="sub">
    Каждая точка — <b>часовой issue-выпуск (шаг 1 ч)</b> для 3-часового target-бина:
    показаны все три часовых выпуска на бин (X = issue+6ч, час внутри target-бина).
    Для 6-часового горизонта последний выпуск — issue = T−4 ч; причинные наблюдения
    заканчиваются на issue−1 ч = T−5 ч.
    Наблюдаемый Kp — 3-часовой индекс, поэтому он повторён на трёх часовых точках
    своего бина. Верхняя панель: наблюдаемый Kp
    (чёрный), <b>пиковый сценарий</b> (толстая синяя: резкий PMF +1.5σ и, по умолчанию,
    сдвиг на 1 бин/3ч влево), <b>исходный причинный резкий прогноз</b> (синий пунктир,
    PMF^γ при γ=5 по умолчанию), плавный E[Kp] при γ=1 (голубой пунктир), tier-point
    (оранжевый), 80% интервал PMF 10–90% (светло-синяя полоса), красные ромбы —
    наблюдения Kp ≥ 5. <b>Пиковый сценарий — только визуализация для наглядности</b>
    (не причинный прогноз, не используется в алертах и формальных метриках); снимите
    галочки ниже, чтобы увидеть исходный прогноз без усиления/сдвига. Нижняя панель:
    калиброванная на validation P(Kp ≥ 5) и порог алерта (кап 0.1 FP/day). Ползунок
    «Резкость PMF γ» меняет только отображение; вероятности, алерты и формальные
    метрики не меняются. Формальная оценка по TASK_SPEC агрегирует target-бин по
    максимуму score трёх hourly-строк и приведена отдельно в JSON-отчётах; на графике
    для наглядности показаны все часовые выпуски.
  </div>
  <div class="tabs" id="tabs">
    <button class="tab active" data-key="val_2023">Validation 2023</button>
    <button class="tab" data-key="test_2024">Test 2024</button>
    <button class="tab" data-key="test_2025">Test 2025</button>
    <button class="tab" data-key="test_full">Test 2024–2025</button>
    <button class="tab" data-key="scatter">Scatter: факт vs прогноз</button>
  </div>
  <div class="panel active" id="panel-plot">
    <div class="controls">
      <button id="zoom-out" title="Растянуть диапазон времени (уменьшить масштаб)">− Время</button>
      <button id="zoom-in" class="primary" title="Сжать диапазон времени (увеличить детали)">+ Время</button>
      <button id="pan-left" title="Сдвинуть окно назад по времени">← Назад</button>
      <button id="pan-right" title="Сдвинуть окно вперёд по времени">Вперёд →</button>
      <button id="reset-range" title="Показать весь период">Весь период</button>
      <button id="expand-plot" title="Развернуть график на весь экран (или потянуть за нижний правый угол)">⛶ Развернуть</button>
      <label class="sharp-control" title="Обострение PMF: γ=1 — плавный E[Kp], больше γ — резче изменения">
        Резкость PMF γ
        <input type="range" id="sharpness" min="1" max="12" step="0.5" value="5">
        <b id="sharp-label">5.0</b>
      </label>
      <label class="sharp-control" title="Display-only: резкий PMF +1.5σ — выше пики и раньше подъём; не меняет модель/алерты">
        <input type="checkbox" id="peak-mode" checked> Пиковый сценарий
      </label>
      <label class="sharp-control" title="Display-only: сдвиг пикового сценария на 1 target-бин (3ч) влево для наглядности; это не причинный прогноз">
        <input type="checkbox" id="lead-mode" checked> Сдвиг −3ч
      </label>
      <span class="sharp-metrics" id="sharp-metrics"></span>
      <span class="range-label" id="range-label"></span>
      <span class="tip">Колёсико / ползунок = зум по времени; Y-оси зафиксированы</span>
    </div>
    <div id="plot"></div>
  </div>
  <div class="panel" id="panel-scatter">
    <div class="controls">
      <button id="expand-scatter" title="Развернуть график на весь экран">⛶ Развернуть</button>
    </div>
    <div id="scatter"></div>
  </div>
  <div class="hint" id="hint"></div>
</div>
<script>__PLOTLYJS__</script>
<script>
const PAYLOAD = __DATA__;
document.addEventListener('DOMContentLoaded', () => {
  const el = document.getElementById('model-label');
  if (el) el.textContent = PAYLOAD.bundle_label || 'ensemble';
});
const CONFIG = {scrollZoom: true, responsive: true, displaylogo: false,
  modeBarButtonsToRemove: ['sendDataToCloud', 'lasso2d', 'select2d']};
let plotted = {};
let currentKey = 'test_full';
let currentGamma = PAYLOAD.sharpness || 5.0;
let fullRangeMs = null;
const MIN_WINDOW_MS = 6 * 3600 * 1000;

function sharpenedStats(d, gamma) {
  const grid = PAYLOAD.grid;
  const means = [], stds = [];
  for (const row of d.pmf) {
    let m = 0;
    for (let j = 0; j < row.length; j++) if (row[j] > m) m = row[j];
    if (!(m > 0)) { means.push(0); stds.push(0); continue; }
    let num = 0, den = 0, num2 = 0;
    for (let j = 0; j < row.length; j++) {
      const w = Math.pow(row[j] / m, gamma);
      num += w * grid[j];
      num2 += w * grid[j] * grid[j];
      den += w;
    }
    const mean = den > 0 ? num / den : 0;
    const variance = den > 0 ? Math.max(0, num2 / den - mean * mean) : 0;
    means.push(mean); stds.push(Math.sqrt(variance));
  }
  return {mean: means, std: stds};
}

function sharpenedExpected(d, gamma) {
  return sharpenedStats(d, gamma).mean;
}

function shiftLeftBins(values, times, bins) {
  if (!bins) return values.slice();
  const binMs = 3 * 3600 * 1000;
  const map = new Map();
  for (let i = 0; i < times.length; i++) map.set(parseMs(times[i]), values[i]);
  return times.map(t => {
    const v = map.get(parseMs(t) + bins * binMs);
    return v === undefined ? null : v;
  });
}

function peakModeOn() {
  const el = document.getElementById('peak-mode');
  return el ? el.checked : true;
}

function leadModeOn() {
  const el = document.getElementById('lead-mode');
  return el ? el.checked : true;
}

function peakScenario(d, raw, std) {
  const k = PAYLOAD.peak_std_k != null ? PAYLOAD.peak_std_k : 1.5;
  const bins = leadModeOn() ? (PAYLOAD.display_lead_bins != null ? PAYLOAD.display_lead_bins : 1) : 0;
  const boosted = raw.map((v, i) => Math.max(0, Math.min(9, v + k * (std[i] || 0))));
  return shiftLeftBins(boosted, d.time, bins);
}

function sharpMetrics(d, sharp) {
  let mae = 0, n = 0, mt = 0, ms = 0;
  const valid = [];
  for (let i = 0; i < sharp.length; i++) {
    if (sharp[i] === null || sharp[i] === undefined || !isFinite(sharp[i])) continue;
    valid.push(i); mae += Math.abs(sharp[i] - d.truth[i]); n++;
    mt += d.truth[i]; ms += sharp[i];
  }
  if (!n) return {mae: NaN, corr: 0};
  mae /= n; mt /= n; ms /= n;
  let cov = 0, vt = 0, vs = 0;
  for (const i of valid) {
    const a = d.truth[i] - mt, b = sharp[i] - ms;
    cov += a * b; vt += a * a; vs += b * b;
  }
  const corr = (vt > 0 && vs > 0) ? cov / Math.sqrt(vt * vs) : 0;
  return {mae, corr};
}

function updateSharpMetrics(sharp, peak) {
  const el = document.getElementById('sharp-metrics');
  if (!el) return;
  const d = PAYLOAD.datasets[currentKey];
  if (!d) { el.textContent = ''; return; }
  const m = sharpMetrics(d[1], sharp);
  let text = 'Исх.: MAE=' + m.mae.toFixed(2) + ' · r=' + m.corr.toFixed(3);
  if (peakModeOn() && peak) {
    const mp = sharpMetrics(d[1], peak);
    if (isFinite(mp.mae)) text += ' · Сценарий: MAE=' + mp.mae.toFixed(2) + ' · r=' + mp.corr.toFixed(3);
  }
  el.textContent = text;
}

function parseMs(s) {
  return Date.parse(s.replace(' ', 'T') + ':00Z');
}
function parseAxisMs(v) {
  if (typeof v === 'number' && isFinite(v)) return v;
  let s = String(v).trim();
  if (s.endsWith('Z') || /[+-]\d\d:\d\d$/.test(s)) return Date.parse(s);
  s = s.replace(' ', 'T');
  if (/^\d{4}-\d{2}-\d{2}$/.test(s)) s += 'T00:00:00Z';
  else if (s.length === 16) s += ':00Z';
  return Date.parse(s);
}
function currentAxisRangeMs() {
  const gd = document.getElementById('plot');
  const ax = gd && gd._fullLayout && gd._fullLayout.xaxis;
  if (ax && ax.range && ax.range.length === 2) {
    const a = parseAxisMs(ax.range[0]);
    const b = parseAxisMs(ax.range[1]);
    if (isFinite(a) && isFinite(b)) return [a, b];
  }
  return fullRangeMs ? [...fullRangeMs] : null;
}
function isoFromMs(ms) {
  return new Date(ms).toISOString().slice(0, 16).replace('T', ' ');
}
function updateRangeLabel(range) {
  const el = document.getElementById('range-label');
  if (!el) return;
  if (!range) { el.textContent = ''; return; }
  el.textContent = 'Показано: ' + isoFromMs(range[0]) + ' → ' + isoFromMs(range[1]);
}
function setTimeRange(a, b) {
  if (!fullRangeMs) return;
  const span = fullRangeMs[1] - fullRangeMs[0];
  let start = Math.max(fullRangeMs[0], Math.min(a, fullRangeMs[1] - MIN_WINDOW_MS));
  let end = Math.min(fullRangeMs[1], Math.max(b, start + MIN_WINDOW_MS));
  if (end - start > span) { start = fullRangeMs[0]; end = fullRangeMs[1]; }
  if (start < fullRangeMs[0]) { end += fullRangeMs[0] - start; start = fullRangeMs[0]; }
  if (end > fullRangeMs[1]) { start -= end - fullRangeMs[1]; end = fullRangeMs[1]; }
  const xr = [start, end];
  Plotly.relayout('plot', {'xaxis.range': xr, 'xaxis2.range': xr,
                           'xaxis.autorange': false, 'xaxis2.autorange': false});
  updateRangeLabel([start, end]);
  updateZoomButtons();
}
function updateZoomButtons() {
  const r = currentAxisRangeMs();
  if (!r || !fullRangeMs) return;
  const fullSpan = fullRangeMs[1] - fullRangeMs[0];
  const span = r[1] - r[0];
  document.getElementById('zoom-in').disabled = span <= MIN_WINDOW_MS * 1.01;
  document.getElementById('zoom-out').disabled = span >= fullSpan * 0.999;
  document.getElementById('pan-left').disabled = r[0] <= fullRangeMs[0] + 1;
  document.getElementById('pan-right').disabled = r[1] >= fullRangeMs[1] - 1;
}
function zoomTime(factor) {
  const r = currentAxisRangeMs();
  if (!r) return;
  const center = (r[0] + r[1]) / 2;
  const half = Math.max(MIN_WINDOW_MS / 2, (r[1] - r[0]) * factor / 2);
  setTimeRange(center - half, center + half);
}
function panTime(fraction) {
  const r = currentAxisRangeMs();
  if (!r) return;
  const shift = (r[1] - r[0]) * fraction;
  setTimeRange(r[0] + shift, r[1] + shift);
}

function timeseriesTraces(d) {
  const stats = sharpenedStats(d, currentGamma);
  const sharp = stats.mean;
  const peak = peakScenario(d, sharp, stats.std);
  d.sharp = sharp;
  d.sharpStd = stats.std;
  d.peak = peak;
  const peakOn = peakModeOn();
  const leadBins = leadModeOn() ? (PAYLOAD.display_lead_bins != null ? PAYLOAD.display_lead_bins : 1) : 0;
  const stormIdx = [];
  for (let i = 0; i < d.storm.length; i++) if (d.storm[i]) stormIdx.push(i);
  const stormX = stormIdx.map(i => d.time[i]);
  const stormY = stormIdx.map(i => d.truth[i]);
  const dateFmt = '%{x|%Y-%m-%d %H:%M}';
  const meta = d.time.map((_, i) => 'issue: ' + d.issue[i] + ' · target: ' + (d.target ? d.target[i] : '') + ' · данные до: ' + d.cutoff[i]);
  return [
    {x: d.time, y: d.q10, type: 'scatter', mode: 'lines', name: 'PMF 10–90%', showlegend: false,
     line: {color: '#8bb8e8', width: 0}, xaxis: 'x', yaxis: 'y', hoverinfo: 'skip'},
    {x: d.time, y: d.q90, type: 'scatter', mode: 'lines', name: '80% интервал PMF (10–90%)',
     fill: 'tonexty', fillcolor: 'rgba(29,112,184,0.12)', line: {color: '#8bb8e8', width: 0},
     xaxis: 'x', yaxis: 'y', hoverinfo: 'skip'},
    {x: d.time, y: d.truth, type: 'scatter', mode: 'lines', name: 'Наблюдаемый Kp',
     line: {color: '#222222', width: 1.2}, xaxis: 'x', yaxis: 'y', customdata: meta,
     hovertemplate: '<b>' + dateFmt + '</b><br>Наблюдаемый Kp: %{y:.2f}<br>%{customdata}<extra></extra>'},
    {x: d.time, y: sharp, type: 'scatter', mode: 'lines',
     name: peakOn ? 'Причинный резкий прогноз (PMF^γ)' : 'Резкий прогноз Kp (PMF^γ)',
     line: {color: peakOn ? '#6ba3d6' : '#1d70b8', width: peakOn ? 0.9 : 1.5,
            dash: peakOn ? 'dot' : 'solid'}, xaxis: 'x', yaxis: 'y',
     opacity: peakOn ? 0.85 : 1.0,
     hovertemplate: 'Причинный резкий прогноз: %{y:.2f}<extra></extra>'},
    {x: d.time, y: peak, type: 'scatter', mode: 'lines', visible: peakOn,
     name: 'Пиковый сценарий (+' + (PAYLOAD.peak_std_k != null ? PAYLOAD.peak_std_k : 1.5) +
           'σ' + (leadBins ? ', −' + (leadBins * 3) + 'ч' : '') + '; display-only)',
     line: {color: '#0b4f8a', width: 1.8}, xaxis: 'x', yaxis: 'y', opacity: 0.97,
     connectgaps: false,
     hovertemplate: 'Пиковый сценарий (display-only): %{y:.2f}<extra></extra>'},
    {x: d.time, y: d.expected, type: 'scatter', mode: 'lines', name: 'Плавный E[Kp] (γ=1)',
     line: {color: '#8bb8e8', width: 1.0, dash: 'dash'}, xaxis: 'x', yaxis: 'y',
     opacity: 0.9, hovertemplate: 'Плавный E[Kp]: %{y:.2f}<extra></extra>'},
    {x: d.time, y: d.tier, type: 'scatter', mode: 'lines', name: 'Tier-point Kp',
     line: {color: '#f4a261', width: 0.9}, xaxis: 'x', yaxis: 'y', opacity: 0.85,
     hovertemplate: 'Tier-point: %{y:.2f}<extra></extra>'},
    {x: stormX, y: stormY, type: 'scatter', mode: 'markers', name: 'Наблюдаемый Kp >= 5',
     marker: {color: '#d62828', size: 6, symbol: 'diamond'}, xaxis: 'x', yaxis: 'y',
     hovertemplate: '<b>' + dateFmt + '</b><br>Наблюдаемый Kp: %{y:.2f} (буря)<extra></extra>'},
    {x: d.time, y: d.prob, type: 'scatter', mode: 'lines', name: 'Калиброванная P(Kp>=5)',
     line: {color: '#1d70b8', width: 1.5}, xaxis: 'x2', yaxis: 'y2',
     hovertemplate: 'P(Kp>=5): %{y:.3f}<extra></extra>'},
  ];
}

function timeseriesLayout(title) {
  return {
    title: {text: title, font: {size: 17}},
    hovermode: 'x unified',
    dragmode: 'zoom',
    margin: {l: 62, r: 25, t: 52, b: 105},
    plot_bgcolor: '#ffffff',
    paper_bgcolor: '#ffffff',
    legend: {orientation: 'h', x: 0.0, y: 1.05, xanchor: 'left', bgcolor: 'rgba(255,255,255,.85)'},
    grid: {rows: 2, columns: 1, pattern: 'independent', roworder: 'top to bottom'},
    xaxis: {domain: [0, 1], anchor: 'y', matches: 'x2', showticklabels: false,
            showgrid: true, gridcolor: '#e6ecf2', fixedrange: false,
            rangeslider: {visible: false}},
    yaxis: {domain: [0.42, 0.93], anchor: 'x', title: 'Kp (0–9)', range: [0, 9.5],
            gridcolor: '#e6ecf2', zeroline: false, fixedrange: true},
    xaxis2: {domain: [0, 1], anchor: 'y2', showgrid: true, gridcolor: '#e6ecf2',
             fixedrange: false,
             rangeslider: {visible: true, thickness: 0.08, bgcolor: '#f0f4f8'},
             rangeselector: {
               buttons: [
                 {count: 1, label: '1 сут', step: 'day', stepmode: 'backward'},
                 {count: 7, label: '1 нед', step: 'day', stepmode: 'backward'},
                 {count: 1, label: '1 мес', step: 'month', stepmode: 'backward'},
                 {count: 3, label: '3 мес', step: 'month', stepmode: 'backward'},
                 {count: 6, label: '6 мес', step: 'month', stepmode: 'backward'},
                 {step: 'all', label: 'Всё'}
               ], x: 0, y: 1.16, xanchor: 'left', yanchor: 'top'
             }},
    yaxis2: {domain: [0.0, 0.36], anchor: 'x2', title: 'P(Kp>=5)', range: [0, 1],
             gridcolor: '#e6ecf2', zeroline: false, fixedrange: true},
    shapes: [
      {type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 5, y1: 5,
       line: {color: '#d62828', dash: 'dash', width: 1.2}},
      {type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y2', y0: PAYLOAD.threshold,
       y1: PAYLOAD.threshold, line: {color: '#d62828', dash: 'dash', width: 1.4}}
    ],
    annotations: [
      {xref: 'paper', x: 0.005, xanchor: 'left', yref: 'y2', y: PAYLOAD.threshold + 0.03,
       text: 'Порог алерта val = ' + PAYLOAD.threshold.toFixed(3),
       showarrow: false, font: {size: 11, color: '#d62828'}},
      {xref: 'paper', x: 1.0, xanchor: 'right', yref: 'y', y: 5.15,
       text: 'Kp = 5', showarrow: false, font: {size: 11, color: '#d62828'}}
    ]
  };
}

function scatterTraces() {
  const style = (key, name, color) => {
    const s = PAYLOAD.scatter[key];
    return {
      x: s.x, y: s.y, type: 'scattergl', mode: 'markers', name: name,
      marker: {size: 5, color: color, opacity: 0.35},
      hovertemplate: 'Наблюдаемый: %{x:.2f}<br>Резкий прогноз: %{y:.2f}<extra></extra>'
    };
  };
  return [
    style('val', 'Validation 2023', '#1d70b8'),
    style('test', 'Test 2024–2025', '#d62828'),
    {x: [0, 9], y: [0, 9], type: 'scatter', mode: 'lines', name: 'Идеальное совпадение',
     line: {color: '#222222', dash: 'dash', width: 1.3}, hoverinfo: 'skip'}
  ];
}

function scatterLayout() {
  return {
    title: {text: 'Наблюдаемый vs резкий прогноз Kp (target-бины)', font: {size: 17}},
    hovermode: 'closest',
    margin: {l: 62, r: 25, t: 70, b: 55},
    plot_bgcolor: '#ffffff', paper_bgcolor: '#ffffff',
    legend: {orientation: 'h', x: 0, y: 1.08},
    xaxis: {title: 'Наблюдаемый Kp', range: [0, 9.2], gridcolor: '#e6ecf2', zeroline: false},
    yaxis: {title: 'Резкий прогноз Kp', range: [0, 9.2], gridcolor: '#e6ecf2', zeroline: false},
    shapes: [
      {type: 'line', xref: 'x', x0: 5, x1: 5, yref: 'paper', y0: 0, y1: 1,
       line: {color: '#d62828', dash: 'dot', width: 1.1}},
      {type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 5, y1: 5,
       line: {color: '#d62828', dash: 'dot', width: 1.1}}
    ],
    annotations: [
      {xref: 'paper', x: 0.01, y: 1.09, xanchor: 'left', yanchor: 'bottom', showarrow: false,
       text: 'Validation MAE=' + PAYLOAD.scatter.val.mae.toFixed(2) + ', r=' + PAYLOAD.scatter.val.corr.toFixed(3), font: {size: 12}},
      {xref: 'paper', x: 0.34, y: 1.09, xanchor: 'left', yanchor: 'bottom', showarrow: false,
       text: 'Test MAE=' + PAYLOAD.scatter.test.mae.toFixed(2) + ', r=' + PAYLOAD.scatter.test.corr.toFixed(3), font: {size: 12}}
    ]
  };
}

function showTab(key) {
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b.dataset.key === key));
  const isScatter = key === 'scatter';
  document.getElementById('panel-plot').classList.toggle('active', !isScatter);
  document.getElementById('panel-scatter').classList.toggle('active', isScatter);
  if (!isScatter) {
    const d = PAYLOAD.datasets[key];
    currentKey = key;
    const peakOn = peakModeOn();
    const leadBins = leadModeOn() ? (PAYLOAD.display_lead_bins != null ? PAYLOAD.display_lead_bins : 1) : 0;
    const scenario = peakOn ? ' — пиковый сценарий' + (leadBins ? ' (−' + (leadBins * 3) + 'ч)' : '') + ', display-only' : ' — причинный прогноз';
    const title = d[0] + ': наблюдаемый Kp и прогноз ' + (PAYLOAD.bundle_label || 'ensemble') + scenario;
    fullRangeMs = [parseMs(d[1].time[0]), parseMs(d[1].time[d[1].time.length - 1])];
    const layout = timeseriesLayout(title);
    const xr = [fullRangeMs[0], fullRangeMs[1]];
    layout.xaxis.range = xr;
    layout.xaxis.autorange = false;
    layout.xaxis2.range = xr;
    layout.xaxis2.autorange = false;
    Plotly.react('plot', timeseriesTraces(d[1]), layout, CONFIG).then(() => {
      const gd = document.getElementById('plot');
      if (gd._zoomRelayoutBound !== true) {
        gd._zoomRelayoutBound = true;
        gd.on('plotly_relayout', () => {
          const r = currentAxisRangeMs();
          updateRangeLabel(r);
          updateZoomButtons();
        });
      }
      updateSharpMetrics(d[1].sharp, d[1].peak);
      updateRangeLabel(fullRangeMs);
      updateZoomButtons();
    });
    document.getElementById('hint').textContent =
      'Шаг по времени — 1 час: показаны все часовые issue-выпуски для каждого 3-часового target-бина; наблюдаемый Kp — 3-часовой индекс. ' +
      'Кнопки «+ Время / − Время» меняют длину окна, «Назад / Вперёд» двигают окно; ' +
      'колёсико, выделение мышью, нижний ползунок и кнопки 1 сут–6 мес меняют только ось времени. ' +
      'Ползунок «Резкость PMF γ» меняет только отображение. Галочки «Пиковый сценарий» (+1.5σ) и «Сдвиг −3ч» — display-only для наглядности; снимите их, чтобы увидеть исходный причинный прогноз.';
    setTimeout(() => Plotly.Plots.resize('plot'), 40);
  } else {
    Plotly.react('scatter', scatterTraces(), scatterLayout(), CONFIG);
    document.getElementById('hint').textContent =
      'Каждая точка — target-бин; показан резкий прогноз при γ=' + currentGamma.toFixed(1) +
      '. Красный пунктир — уровень Kp = 5.';
    setTimeout(() => Plotly.Plots.resize('scatter'), 40);
  }
}

document.getElementById('tabs').addEventListener('click', e => {
  if (!e.target.classList.contains('tab')) return;
  showTab(e.target.dataset.key);
});
document.getElementById('zoom-in').addEventListener('click', () => zoomTime(0.6));
document.getElementById('zoom-out').addEventListener('click', () => zoomTime(1.6));
document.getElementById('pan-left').addEventListener('click', () => panTime(-0.3));
document.getElementById('pan-right').addEventListener('click', () => panTime(0.3));
document.getElementById('reset-range').addEventListener('click', () => {
  if (fullRangeMs) setTimeRange(fullRangeMs[0], fullRangeMs[1]);
});
function toggleExpand(panelId, plotId, button) {
  const panel = document.getElementById(panelId);
  const on = panel.classList.toggle('expanded');
  button.textContent = on ? '✕ Свернуть' : '⛶ Развернуть';
  document.body.style.overflow = on ? 'hidden' : '';
  setTimeout(() => Plotly.Plots.resize(plotId), 60);
}
function collapseExpanded() {
  document.querySelectorAll('.panel.expanded').forEach(panel => {
    panel.classList.remove('expanded');
    const btn = panel.querySelector('.controls button[id^="expand-"]');
    if (btn) btn.textContent = '⛶ Развернуть';
  });
  document.body.style.overflow = '';
  setTimeout(() => {
    if (document.getElementById('panel-plot').classList.contains('active')) Plotly.Plots.resize('plot');
    else Plotly.Plots.resize('scatter');
  }, 60);
}
document.getElementById('expand-plot').addEventListener('click', e => toggleExpand('panel-plot', 'plot', e.currentTarget));
document.getElementById('expand-scatter').addEventListener('click', e => toggleExpand('panel-scatter', 'scatter', e.currentTarget));
document.addEventListener('keydown', e => { if (e.key === 'Escape') collapseExpanded(); });
function refreshPlotTraces(raw, peak) {
  const on = peakModeOn();
  Plotly.restyle('plot', {
    y: [raw],
    'line.color': on ? '#6ba3d6' : '#1d70b8',
    'line.width': on ? 0.9 : 1.5,
    'line.dash': on ? 'dot' : 'solid',
    opacity: on ? 0.85 : 1.0
  }, [3]);
  Plotly.restyle('plot', {y: [peak], visible: on ? true : false}, [4]);
  const d = PAYLOAD.datasets[currentKey];
  if (d) {
    const leadBins = leadModeOn() ? (PAYLOAD.display_lead_bins != null ? PAYLOAD.display_lead_bins : 1) : 0;
    const scenario = on ? ' — пиковый сценарий' + (leadBins ? ' (−' + (leadBins * 3) + 'ч)' : '') + ', display-only' : ' — причинный прогноз';
    Plotly.relayout('plot', {'title.text': d[0] + ': наблюдаемый Kp и прогноз ' + (PAYLOAD.bundle_label || 'ensemble') + scenario});
  }
}

function recomputeAndRefresh() {
  if (currentKey === 'scatter') return;
  const d = PAYLOAD.datasets[currentKey];
  if (!d) return;
  const stats = sharpenedStats(d[1], currentGamma);
  const raw = stats.mean;
  const peak = peakScenario(d[1], raw, stats.std);
  d[1].sharp = raw;
  d[1].sharpStd = stats.std;
  d[1].peak = peak;
  refreshPlotTraces(raw, peak);
  updateSharpMetrics(raw, peak);
}

document.getElementById('sharpness').addEventListener('input', e => {
  currentGamma = parseFloat(e.target.value);
  document.getElementById('sharp-label').textContent = currentGamma.toFixed(1);
  if (currentKey === 'scatter') {
    const marker = document.getElementById('hint');
    if (marker) marker.textContent = 'Резкость влияет на вкладку временного ряда; переключитесь на неё.';
    return;
  }
  recomputeAndRefresh();
});
document.getElementById('peak-mode').addEventListener('change', recomputeAndRefresh);
document.getElementById('lead-mode').addEventListener('change', recomputeAndRefresh);
const sharpEl = document.getElementById('sharpness');
if (sharpEl) {
  sharpEl.value = String(currentGamma);
  document.getElementById('sharp-label').textContent = currentGamma.toFixed(1);
}
function resizeActivePlot() {
  if (document.getElementById('panel-plot').classList.contains('active')) Plotly.Plots.resize('plot');
  else Plotly.Plots.resize('scatter');
}
window.addEventListener('resize', resizeActivePlot);
if (window.ResizeObserver) {
  const ro = new ResizeObserver(resizeActivePlot);
  ro.observe(document.getElementById('plot'));
  ro.observe(document.getElementById('scatter'));
}
showTab('val_2023');
</script>
</body>
</html>
"""


if __name__ == '__main__':
    main()
