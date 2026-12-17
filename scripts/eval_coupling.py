"""Chronos-2 + coupling-признаки (Akasofu epsilon, Newell dPhi/dt).

Гипотеза: физические функции связи v/B/clock-angle улучшают именно штормовые
режимы (G1-G2, G3+), где сырые Bz/Vsw дают заниженный прогноз.

Конфигурации (поверх базового набора bz, vsw, density, dst, bz_roll3, dvsw):
  base     — без новых каналов (берётся из rigorous_cache.npz);
  cpl      — + epsilon, newell (сырые часовые);
  cpl_log  — + log1p(epsilon), log1p(newell) (сжатие длинного хвоста).

Пороги hybrid подбираются на val 2023 заново для каждой конфигурации,
финальный замер — тест 2024-2025. Полная схема метрик из eval_storm_tiers:
MAE/RMSE/bias по ярусам, event recall/precision/FAR для Kp>=5 и Kp>=7.

Кэши: data/plots/coupling_cache_{tag}.npz
Результат: data/plots/coupling_eval.json
"""

from __future__ import annotations

import json
import os

import numpy as np

from swxlib.dataset import build_kp_dataset
from swxlib.coupling import add_coupling
from scripts.eval_rigorous import (
    HORIZONS, STORM_KP, CONTEXT, MAX_STEPS, snap, true_values,
)
from scripts.eval_storm_tiers import (
    STRONG_KP, TIER_NAMES, to_tier, fit_params_on_val, regression_metrics,
    binary_detection, per_class_prf, predict_with_params, hss_tss,
)

COUPLING_CONFIGS = ("cpl", "cpl_log")


def run_chronos_with_coupling(tag: str, log_scale: bool) -> dict:
    """Прогнать Chronos-2 на val/test с coupling-каналами. Кэшируется."""
    cache = f"data/plots/coupling_cache_{tag}.npz"
    if os.path.exists(cache):
        print(f"загрузка из кэша: {cache}")
        z = np.load(cache, allow_pickle=True)
        return {"val": {"rows": list(z["val_rows"]), "kp": z["val_kp"]},
                "test": {"rows": list(z["test_rows"]), "kp": z["test_kp"]}}

    import torch
    from chronos import Chronos2Pipeline

    df = build_kp_dataset(range(2014, 2026), horizons=(24,), lags=None)
    df = add_coupling(df)

    kp = df["kp"].to_numpy(dtype=np.float32)
    bz_s = df["bz_gsm"].fillna(0)
    vsw_s = df["speed"].fillna(df["speed"].median())
    den_s = df["density"].fillna(df["density"].median())
    bz = bz_s.to_numpy(dtype=np.float32)
    vsw = vsw_s.to_numpy(dtype=np.float32)
    den = den_s.to_numpy(dtype=np.float32)
    dst = df["dst"].fillna(0).to_numpy(dtype=np.float32)
    bz_roll3 = bz_s.rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32)
    dvsw = vsw_s.diff().fillna(0).clip(-100, 100).to_numpy(dtype=np.float32)

    eps_s = df["epsilon"].fillna(df["epsilon"].median())
    new_s = df["newell"].fillna(df["newell"].median())
    if log_scale:
        eps_s = np.log1p(eps_s.clip(lower=0))
        new_s = np.log1p(new_s.clip(lower=0))
    eps = eps_s.to_numpy(dtype=np.float32)
    new = new_s.to_numpy(dtype=np.float32)
    year = df.index.year

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device, dtype=torch.float32)

    out = {}
    for split, mask in (("val", year == 2023), ("test", year >= 2024)):
        pos = np.where(mask)[0]
        pos = pos[pos >= CONTEXT]
        pos = pos[pos <= len(kp) - MAX_STEPS - 1]
        pos = pos[::6]
        rows = []
        batch = 32
        for i in range(0, len(pos), batch):
            chunk = pos[i:i + batch]
            inputs = [{
                "target": torch.tensor(kp[p - CONTEXT:p], dtype=torch.float32),
                "past_covariates": {
                    "bz": torch.tensor(bz[p - CONTEXT:p], dtype=torch.float32),
                    "vsw": torch.tensor(vsw[p - CONTEXT:p], dtype=torch.float32),
                    "density": torch.tensor(den[p - CONTEXT:p], dtype=torch.float32),
                    "dst": torch.tensor(dst[p - CONTEXT:p], dtype=torch.float32),
                    "bz_roll3": torch.tensor(bz_roll3[p - CONTEXT:p], dtype=torch.float32),
                    "dvsw": torch.tensor(dvsw[p - CONTEXT:p], dtype=torch.float32),
                    "epsilon": torch.tensor(eps[p - CONTEXT:p], dtype=torch.float32),
                    "newell": torch.tensor(new[p - CONTEXT:p], dtype=torch.float32),
                },
            } for p in chunk]
            pred = pipe.predict(inputs, prediction_length=MAX_STEPS)
            for j, p in enumerate(chunk):
                q = pred[j].cpu().numpy() if isinstance(pred[j], torch.Tensor) else np.asarray(pred[j])
                if q.ndim == 3:
                    q = q[0]
                rows.append({
                    "p": int(p),
                    "bz": float(bz[p - 1]), "vsw": float(vsw[p - 1]),
                    "dvsw": float(dvsw[p - 1]), "dst": float(dst[p - 1]),
                    "bz_trend": float(bz[p - 1] - bz[p - 4]) if p >= 4 else 0.0,
                    "q": q,
                })
            if (i // batch) % 20 == 0:
                print(f"  {tag}/{split}: {i + len(chunk)}/{len(pos)}", flush=True)
        out[split] = {"rows": rows, "kp": kp}
        print(f"{tag}/{split}: {len(rows)} точек")

    np.savez(cache,
             val_rows=np.array(out["val"]["rows"], dtype=object), val_kp=kp,
             test_rows=np.array(out["test"]["rows"], dtype=object), test_kp=kp)
    print(f"кэш сохранён: {cache}")
    return out


def full_metrics(rows, kp, params, h):
    """Полный набор метрик hybrid для горизонта h."""
    yt = true_values(rows, kp, h)
    yp = snap(predict_with_params(rows, params, h))
    yt_tier = to_tier(yt)
    entry = {"overall": regression_metrics(yt, yp)}
    by_tier = {}
    for c, tname in enumerate(TIER_NAMES):
        m = yt_tier == c
        if m.sum() >= 5:
            by_tier[tname] = {"n": int(m.sum()), **regression_metrics(yt[m], yp[m])}
    entry["by_tier"] = by_tier
    entry["class4"] = per_class_prf(yt_tier, to_tier(yp))
    entry["storm_ge5"] = binary_detection(yt, yp, STORM_KP)
    entry["storm_ge7"] = binary_detection(yt, yp, STRONG_KP)
    return entry


def val_score(rows, kp, params):
    """Критерий сравнения конфигураций на val: mean TSS(Kp>=5) по горизонтам."""
    scores = []
    for h in HORIZONS:
        yt = true_values(rows, kp, h)
        yp = snap(predict_with_params(rows, params, h))
        _, tss = hss_tss(yt >= STORM_KP, yp >= STORM_KP)
        if not np.isnan(tss):
            scores.append(tss)
    return float(np.mean(scores)) if scores else float("nan")


def main() -> None:
    # базовая конфигурация — из существующего кэша
    z = np.load("data/plots/rigorous_cache.npz", allow_pickle=True)
    base = {"val": {"rows": list(z["val_rows"]), "kp": z["val_kp"]},
            "test": {"rows": list(z["test_rows"]), "kp": z["test_kp"]}}

    configs = {"base": base}
    for tag in COUPLING_CONFIGS:
        print(f"\n=== Chronos-2, конфигурация {tag} ===")
        configs[tag] = run_chronos_with_coupling(tag, log_scale=(tag == "cpl_log"))

    report = {}
    for tag, data in configs.items():
        params = fit_params_on_val(data["val"]["rows"], data["val"]["kp"])
        vs = val_score(data["val"]["rows"], data["val"]["kp"], params)
        print(f"\n--- {tag}: пороги из val {params['thresholds']}, val mean-TSS5 = {vs:.4f} ---")
        hrep = {}
        for h in HORIZONS:
            entry = full_metrics(data["test"]["rows"], data["test"]["kp"], params, h)
            hrep[str(h)] = entry
            o = entry["overall"]
            e5 = entry["storm_ge5"]["event"]
            e7 = entry["storm_ge7"]["event"]
            g3 = entry["by_tier"].get("G3+", {})
            print(f"h={h:>2}: ±1.5={o['acc15']:.1f}% MAE={o['mae']:.2f} | "
                  f"G3+ MAE={g3.get('mae', float('nan')):.2f} bias={g3.get('bias', float('nan')):+.2f} | "
                  f"ev5 rec={e5['recall']*100:.0f}% FAR={e5['far']*100:.0f}% | "
                  f"ev7 rec={e7['recall']*100 if e7['recall']==e7['recall'] else float('nan'):.0f}% "
                  f"FAR={e7['far']*100 if e7['far']==e7['far'] else float('nan'):.0f}%")
        report[tag] = {"val_mean_tss5": vs,
                       "params": list(params["thresholds"]), "horizons": hrep}

    with open("data/plots/coupling_eval.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\nсохранено data/plots/coupling_eval.json")


if __name__ == "__main__":
    main()
