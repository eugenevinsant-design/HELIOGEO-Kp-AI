"""Create a self-contained interactive HTML dashboard for Kp predictions.

Open `plots/kp_interactive.html` in any modern browser.  The file embeds
Plotly.js and all target-bin data, so no network access is required.  Tabs
switch between validation 2023, test 2024, test 2025, full test 2024-2025 and
the actual-vs-predicted scatter; every chart supports wheel zoom, pan,
hover, range-selector buttons and a bottom range slider.

Every time-series point is one 3-hour target bin placed at X = target_bin
start (UTC).  The selected hourly issue row and causal cutoff are shown in
hover; no time shift or peak scenario is applied.  E[Kp] (gamma=1),
tier-point, the 10-90% PMF band and calibrated P(Kp>=5) come directly from
the saved model PMF.  The optional "Резкость PMF γ" control is explicitly
display-only: it applies PMF^gamma to the plotted E[Kp] curve and reported
display MAE only, never to the model, probabilities, alerts or thresholds.
The lower panel also marks the formal max-score alert rule (maximum
calibrated P(Kp>=5) over hourly issues of a target bin) alongside the
latest-issue probability.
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
from plot_kp_predictions import load_formal_calibration, load_split  # noqa: E402
from swxlib.tiered_6h import KP_GRID  # noqa: E402


def _iso(times) -> list[str]:
    return [pd.Timestamp(t).strftime('%Y-%m-%d %H:%M') for t in times]


def _prepare(bins: pd.DataFrame) -> dict:
    truth = bins['truth'].to_numpy(dtype=float)
    pmf = np.vstack(bins['pmf'].to_numpy())
    return {
        'time': _iso(bins['target_bin']),
        'target': _iso(bins['target_bin']),
        'issue': _iso(bins['issue_time']),
        'cutoff': _iso(bins['observation_cutoff']),
        'truth': np.round(truth, 3).tolist(),
        'expected': np.round(bins['expected_kp'].to_numpy(dtype=float), 3).tolist(),
        'q10': np.round(bins['q10_kp'].to_numpy(dtype=float), 3).tolist(),
        'q90': np.round(bins['q90_kp'].to_numpy(dtype=float), 3).tolist(),
        'tier': np.round(bins['tier_point'].to_numpy(dtype=float), 3).tolist(),
        'prob': np.round(bins['calibrated'].to_numpy(dtype=float), 4).tolist(),
        'alert_prob': np.round(bins['alert_prob'].to_numpy(dtype=float), 4).tolist(),
        'alert_flag': bins['alert_flag'].astype(int).tolist(),
        'alert_issue': bins['alert_issue'].fillna('').tolist(),
        'storm': (truth >= 5.0).astype(int).tolist(),
        'pmf': np.round(pmf, 4).tolist(),
    }


def _attach_max_score_alerts(bins: pd.DataFrame, bundle: Path, split: str,
                             calibrator: dict, threshold: float) -> pd.DataFrame:
    """Attach formal max-score alert probability/marker to a latest-issue view."""
    max_bins = load_split(bundle, split, row_rule='max_score')
    max_p = ef.apply_calibrator(
        max_bins['tail'].to_numpy(dtype=float), calibrator)
    prob_by_bin = pd.Series(max_p, index=max_bins['target_bin'])
    issue_by_bin = pd.Series(
        max_bins['issue_time'].dt.strftime('%Y-%m-%d %H:%M').to_numpy(),
        index=max_bins['target_bin'])
    out = bins.copy()
    out['alert_prob'] = out['target_bin'].map(prob_by_bin).astype(float)
    out['alert_issue'] = out['target_bin'].map(issue_by_bin)
    out['alert_flag'] = (out['alert_prob'] >= float(threshold)).astype(int)
    return out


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

    val = load_split(bundle, 'val', row_rule=row_rule)
    test = load_split(bundle, 'test', row_rule=row_rule)

    calibrator, threshold, _cal_source = load_formal_calibration()
    if calibrator is None:
        val_bins = ef.build_target_bins(
            val['target_bin'].to_numpy(dtype='datetime64[ns]'),
            val['truth'].to_numpy(dtype=float),
            val['tail'].to_numpy(dtype=float),
        )
        calibrator = ef.fit_calibrator(
            val_bins['score'].to_numpy(dtype=float),
            (val_bins['truth'].to_numpy(dtype=float) >= 5.0).astype(int),
        )
        val_cal_bins = val_bins.assign(score=ef.apply_calibrator(
            val_bins['score'].to_numpy(dtype=float), calibrator))
        sel = ef.select_threshold_fp_day(val_cal_bins, 0.1)
        threshold = float(sel['threshold'])
    val['calibrated'] = ef.apply_calibrator(
        val['tail'].to_numpy(dtype=float), calibrator)
    test['calibrated'] = ef.apply_calibrator(
        test['tail'].to_numpy(dtype=float), calibrator)
    val = _attach_max_score_alerts(val, bundle, 'val', calibrator, threshold)
    test = _attach_max_score_alerts(test, bundle, 'test', calibrator, threshold)

    datasets = {
        'val_2023': ('Validation 2023', _prepare(val)),
        'test_2024': ('Test 2024', _prepare(
            test[test['target_bin'].dt.year == 2024].reset_index(drop=True))),
        'test_2025': ('Test 2025', _prepare(
            test[test['target_bin'].dt.year == 2025].reset_index(drop=True))),
        'test_full': ('Test 2024–2025', _prepare(test)),
    }

    scatter_data = {}
    for key, bins in (('val', val), ('test', test)):
        truth = bins['truth'].to_numpy(dtype=float)
        expected = bins['expected_kp'].to_numpy(dtype=float)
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
        'bundle_label': MODEL_LABEL,
        'bundle_path': str(bundle.relative_to(PACKAGE_ROOT)) if bundle.is_relative_to(PACKAGE_ROOT) else str(bundle),
        'row_rule': row_rule,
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
    Каждая точка — <b>один 3-часовой target-бин</b> на оси X (начало бина, UTC).
    Для каждого бина показан один часовой issue-выпуск (по умолчанию последний
    доступный на момент выпуска, обычно issue = T−4 ч; причинные наблюдения
    заканчиваются на issue−1 ч = T−5 ч); точное время issue и cutoff видны в hover.
    Верхняя панель: наблюдаемый Kp (чёрный), <b>E[Kp] из модели</b> (синий),
    tier-point Kp (оранжевый), 80% интервал PMF 10–90% (полоса), красные точки —
    Наблюдения Kp ≥ 5. Нижняя панель: калиброванная на validation 2023
    P(Kp ≥ 5) на latest issue (синяя), максимум по всем hourly-выпускам
    target-бина и срабатывания алерта по формальному правилу (оранжевый
    пунктир / красные треугольники, порог val). Ползунок «Резкость PMF γ» —
    display-only обострение формы PMF для просмотра (γ=1 — исходный PMF);
    он не меняет модель, вероятности и алерты. Временных сдвигов нет.
    Формальная оценка приведена в JSON-отчётах.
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
      <label class="sharp-control" title="Display-only: PMF^γ обостряет форму распределения (γ=1 — исходный PMF; больше γ концентрирует массу около моды). Не меняет модель, вероятности и алерты.">
        Резкость PMF γ
        <input type="range" id="sharpness" min="1" max="12" step="0.5" value="1">
        <b id="sharp-label">1.0</b>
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
let currentKey = 'val_2023';
let currentGamma = 1.0;
let fullRangeMs = null;
const MIN_WINDOW_MS = 12 * 3600 * 1000;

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
function sharpenedExpected(d, gamma) {
  if (!d.pmf || Math.abs(gamma - 1.0) < 1e-9) return d.expected.slice();
  const grid = PAYLOAD.grid;
  const out = new Array(d.pmf.length);
  for (let i = 0; i < d.pmf.length; i++) {
    const row = d.pmf[i];
    let m = 0;
    for (let j = 0; j < row.length; j++) m += row[j];
    if (!(m > 0)) { out[i] = d.expected[i]; continue; }
    let num = 0, den = 0;
    for (let j = 0; j < row.length; j++) {
      const w = Math.pow(Math.max(row[j] / m, 1e-12), gamma);
      num += w * grid[j]; den += w;
    }
    out[i] = den > 0 ? num / den : d.expected[i];
  }
  return out;
}
function metricsFor(d, values) {
  let mae = 0, n = 0, mt = 0, ms = 0;
  const valid = [];
  for (let i = 0; i < d.truth.length; i++) {
    const v = values[i];
    if (v === null || v === undefined || !isFinite(v)) continue;
    valid.push(i); mae += Math.abs(v - d.truth[i]);
    mt += d.truth[i]; ms += v;
  }
  if (!valid.length) return {mae: NaN, corr: 0};
  mae /= valid.length; mt /= valid.length; ms /= valid.length;
  let cov = 0, vt = 0, vs = 0;
  for (const i of valid) {
    const a = d.truth[i] - mt, b = values[i] - ms;
    cov += a * b; vt += a * a; vs += b * b;
  }
  return {mae: mae, corr: (vt > 0 && vs > 0) ? cov / Math.sqrt(vt * vs) : 0};
}
function updateMetrics(d, gamma) {
  const el = document.getElementById('sharp-metrics');
  if (!el) return;
  const shown = sharpenedExpected(d, gamma);
  const m = metricsFor(d, shown);
  const prefix = Math.abs(gamma - 1.0) < 1e-9 ? 'E[Kp]' :
    'Отображение PMF^' + gamma.toFixed(1) + ' (display-only)';
  let text = prefix + ': MAE=' + m.mae.toFixed(2) + ' · r=' + m.corr.toFixed(3);
  if (Math.abs(gamma - 1.0) >= 1e-9) {
    const raw = metricsFor(d, d.expected);
    text += ' · исходный E[Kp]: MAE=' + raw.mae.toFixed(2) + ' · r=' + raw.corr.toFixed(3);
  }
  el.textContent = text;
}
function timeseriesTraces(d, gamma) {
  const expected = sharpenedExpected(d, gamma);
  const stormIdx = [];
  for (let i = 0; i < d.storm.length; i++) if (d.storm[i]) stormIdx.push(i);
  const stormX = stormIdx.map(i => d.time[i]);
  const stormY = stormIdx.map(i => d.truth[i]);
  const alertIdx = [];
  for (let i = 0; i < d.alert_flag.length; i++) if (d.alert_flag[i]) alertIdx.push(i);
  const alertX = alertIdx.map(i => d.time[i]);
  const alertY = alertIdx.map(i => d.alert_prob[i]);
  const alertMeta = alertIdx.map(i =>
    'target: ' + d.target[i] + ' · лучший hourly issue: ' + d.alert_issue[i] +
    ' · факт Kp: ' + d.truth[i].toFixed(2));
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
    {x: d.time, y: expected, type: 'scatter', mode: 'lines', name: 'Модель: E[Kp] из PMF',
     line: {color: '#1d70b8', width: 1.7}, xaxis: 'x', yaxis: 'y', customdata: meta,
     hovertemplate: '<b>' + dateFmt + '</b><br>E[Kp]: %{y:.2f}<br>%{customdata}<extra></extra>'},
    {x: d.time, y: d.tier, type: 'scatter', mode: 'lines', name: 'Tier-point Kp',
     line: {color: '#f4a261', width: 0.9}, xaxis: 'x', yaxis: 'y', opacity: 0.85,
     hovertemplate: 'Tier-point: %{y:.2f}<extra></extra>'},
    {x: stormX, y: stormY, type: 'scatter', mode: 'markers', name: 'Наблюдаемый Kp >= 5',
     marker: {color: '#d62828', size: 6, symbol: 'diamond'}, xaxis: 'x', yaxis: 'y',
     hovertemplate: '<b>' + dateFmt + '</b><br>Наблюдаемый Kp: %{y:.2f} (буря)<extra></extra>'},
    {x: d.time, y: d.prob, type: 'scatter', mode: 'lines', name: 'P(Kp>=5), latest issue',
     line: {color: '#1d70b8', width: 1.5}, xaxis: 'x2', yaxis: 'y2',
     hovertemplate: 'P(Kp>=5), latest issue: %{y:.3f}<extra></extra>'},
    {x: d.time, y: d.alert_prob, type: 'scatter', mode: 'lines',
     name: 'Макс. P(Kp>=5) по hourly выпускам (алерт-правило)',
     line: {color: '#e07a1f', width: 1.0, dash: 'dot'}, xaxis: 'x2', yaxis: 'y2',
     hovertemplate: 'Макс. P(Kp>=5): %{y:.3f}<extra></extra>'},
    {x: alertX, y: alertY, type: 'scatter', mode: 'markers', name: 'Алерт (max-score >= порога)',
     marker: {color: '#d62828', size: 7, symbol: 'triangle-up'}, xaxis: 'x2', yaxis: 'y2',
     customdata: alertMeta,
     hovertemplate: '<b>' + dateFmt + '</b><br>Алерт P(Kp>=5)=%{y:.3f}<br>%{customdata}<extra></extra>'},
  ];
}
function timeseriesLayout(title) {
  return {
    title: {text: title, font: {size: 17}},
    hovermode: 'x unified',
    dragmode: 'zoom',
    margin: {l: 62, r: 25, t: 78, b: 105},
    plot_bgcolor: '#ffffff',
    paper_bgcolor: '#ffffff',
    legend: {orientation: 'h', x: 0.0, y: 1.06, xanchor: 'left',
             bgcolor: 'rgba(255,255,255,.85)', font: {size: 9.5}},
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
      hovertemplate: 'Наблюдаемый: %{x:.2f}<br>E[Kp]: %{y:.2f}<extra></extra>'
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
    title: {text: 'Наблюдаемый vs E[Kp] модели (target-бины)', font: {size: 17}},
    hovermode: 'closest',
    margin: {l: 62, r: 25, t: 70, b: 55},
    plot_bgcolor: '#ffffff', paper_bgcolor: '#ffffff',
    legend: {orientation: 'h', x: 0, y: 1.08},
    xaxis: {title: 'Наблюдаемый Kp', range: [0, 9.2], gridcolor: '#e6ecf2', zeroline: false},
    yaxis: {title: 'E[Kp] модели', range: [0, 9.2], gridcolor: '#e6ecf2', zeroline: false},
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
    const title = d[0] + ': наблюдаемый Kp и прогноз ' + (PAYLOAD.bundle_label || 'ensemble') +
      ' (X = target-бин; PMF γ=' + currentGamma.toFixed(1) + ' для отображения, без сдвигов)';
    fullRangeMs = [parseMs(d[1].time[0]), parseMs(d[1].time[d[1].time.length - 1])];
    const layout = timeseriesLayout(title);
    const xr = [fullRangeMs[0], fullRangeMs[1]];
    layout.xaxis.range = xr;
    layout.xaxis.autorange = false;
    layout.xaxis2.range = xr;
    layout.xaxis2.autorange = false;
    Plotly.react('plot', timeseriesTraces(d[1], currentGamma), layout, CONFIG).then(() => {
      const gd = document.getElementById('plot');
      if (gd._zoomRelayoutBound !== true) {
        gd._zoomRelayoutBound = true;
        gd.on('plotly_relayout', () => {
          const r = currentAxisRangeMs();
          updateRangeLabel(r);
          updateZoomButtons();
        });
      }
      updateMetrics(d[1], currentGamma);
      updateRangeLabel(fullRangeMs);
      updateZoomButtons();
    });
    document.getElementById('hint').textContent =
      'Одна точка = один 3-часовой target-бин (X — начало бина UTC). В hover указаны issue и causal cutoff. ' +
      'Синяя линия внизу — P(Kp>=5) на latest issue; оранжевый пунктир и красные треугольники — формальное алерт-правило ' +
      '(максимум P(Kp>=5) по всем hourly-выпускам target-бина, порог val). ' +
      'Ползунок «Резкость PMF γ» — display-only обострение формы PMF для визуализации (γ=1 — исходный PMF); ' +
      'он не меняет модель, вероятности и алерты. ' +
      'Кнопки «+ Время / − Время» меняют длину окна, «Назад / Вперёд» двигают окно; ' +
      'колёсико, выделение мышью, нижний ползунок и кнопки 1 сут–6 мес меняют только ось времени.';
    setTimeout(() => Plotly.Plots.resize('plot'), 40);
  } else {
    Plotly.react('scatter', scatterTraces(), scatterLayout(), CONFIG);
    document.getElementById('hint').textContent =
      'Каждая точка — target-бин; показан E[Kp] из модели (γ=1, без обострения отображения). ' +
      'Красный пунктир — уровень Kp = 5.';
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
function recomputeAndRefresh() {
  if (currentKey === 'scatter') return;
  const d = PAYLOAD.datasets[currentKey];
  if (!d) return;
  const data = d[1];
  const shown = sharpenedExpected(data, currentGamma);
  const title = d[0] + ': наблюдаемый Kp и прогноз ' + (PAYLOAD.bundle_label || 'ensemble') +
    ' (X = target-бин; PMF γ=' + currentGamma.toFixed(1) + ' для отображения, без сдвигов)';
  Plotly.relayout('plot', {'title.text': title});
  Plotly.restyle('plot', {y: [shown]}, [3]);
  updateMetrics(data, currentGamma);
}
document.getElementById('sharpness').addEventListener('input', e => {
  currentGamma = parseFloat(e.target.value);
  const label = document.getElementById('sharp-label');
  if (label) label.textContent = currentGamma.toFixed(1);
  if (currentKey === 'scatter') {
    const hint = document.getElementById('hint');
    if (hint) hint.textContent = 'Резкость PMF влияет только на вкладки временного ряда; scatter всегда показывает исходный E[Kp] (γ=1).';
    return;
  }
  recomputeAndRefresh();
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
