"""Оценка fine-tuned Chronos-2 против занижения пиков G3+.

Генерирует предсказания fine-tuned чекпоинта на ТЕХ ЖЕ точках, что и
eval_rigorous (val 2023, test 2024-2025, шаг 6 ч), затем считает те же
метрики, что и eval_storm_tiers: MAE/RMSE/bias, допуски ±0.5/±1.0/±1.5,
детекция Kp>=5 и Kp>=7 (точечная и событийная, FAR, бутстрап-CI),
G3-правило по вероятности. Пороги hybrid и G3-правила подбираются заново
на val 2023 (как для базовой модели) — честное сравнение.

Запуск:  py -3.13 scripts/eval_finetuned.py [--ckpt models/chronos2-ft-g3/finetuned-ckpt]
Выход:   data/plots/ft_cache.npz + data/plots/ft_tiers.json
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

from swxlib.dataset import build_kp_dataset
from scripts.eval_rigorous import (
    CONTEXT, MAX_STEPS, HORIZONS, snap, true_values,
    predict_with_params, predict_median,
)
from scripts.eval_storm_tiers import (
    STORM_KP, STRONG_KP, TIER_NAMES, to_tier, regression_metrics,
    per_class_prf, binary_detection, fit_params_on_val, fit_strong_rule,
    p_ge,
)


def load_and_predict(ckpt: str) -> dict:
    """То же, что eval_rigorous.load_and_predict, но с локальным чекпоинтом."""
    import torch
    from chronos import Chronos2Pipeline

    df = build_kp_dataset(range(2014, 2026), horizons=(24,), lags=None)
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
    year = df.index.year

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained(ckpt, device_map=device, dtype=torch.float32)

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
                },
            } for p in chunk]
            pred = pipe.predict(inputs, prediction_length=MAX_STEPS)
            for j, p in enumerate(chunk):
                q = pred[j].cpu().numpy() if isinstance(pred[j], torch.Tensor) else np.asarray(pred[j])
                if q.ndim == 3:
                    q = q[0]
                rows.append({
                    "p": p,
                    "bz": float(bz[p - 1]),
                    "vsw": float(vsw[p - 1]),
                    "dvsw": float(dvsw[p - 1]),
                    "dst": float(dst[p - 1]),
                    "bz_trend": float(bz[p - 1] - bz[p - 4]) if p >= 4 else 0.0,
                    "q": q,
                })
        out[split] = {"rows": rows, "kp": kp}
        print(f"{split}: {len(rows)} точек", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/chronos2-ft-g3/finetuned-ckpt")
    ap.add_argument("--cache", default="data/plots/ft_cache.npz")
    ap.add_argument("--out", default="data/plots/ft_tiers.json")
    args = ap.parse_args()

    import os
    if os.path.exists(args.cache):
        z = np.load(args.cache, allow_pickle=True)
        val_rows, val_kp = list(z["val_rows"]), z["val_kp"]
        test_rows, test_kp = list(z["test_rows"]), z["test_kp"]
        print("кэш загружен:", args.cache)
    else:
        out = load_and_predict(args.ckpt)
        np.savez(args.cache,
                 val_rows=np.array(out["val"]["rows"], dtype=object), val_kp=out["val"]["kp"],
                 test_rows=np.array(out["test"]["rows"], dtype=object), test_kp=out["test"]["kp"])
        val_rows, val_kp = out["val"]["rows"], out["val"]["kp"]
        test_rows, test_kp = out["test"]["rows"], out["test"]["kp"]

    params = fit_params_on_val(val_rows, val_kp)
    print(f"пороги hybrid из val (ft): {params['thresholds']}")
    strong_thetas = fit_strong_rule(val_rows, val_kp)
    print(f"пороги P(kp>=7) из val (ft): {strong_thetas}")

    report = {"params": {"hybrid_thresholds": list(params["thresholds"]),
                          "strong_thetas": {str(k): v for k, v in strong_thetas.items()}},
              "horizons": {}}

    for h in HORIZONS:
        yt = true_values(test_rows, test_kp, h)
        preds = {
            "ft_hybrid": snap(predict_with_params(test_rows, params, h)),
            "ft_median": snap(predict_median(test_rows, h)),
        }
        strong_flag = p_ge(test_rows, h, STRONG_KP) >= strong_thetas[h]

        yt_tier = to_tier(yt)
        hrep = {}
        for name, yp in preds.items():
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
            hrep[name] = entry
        hrep["g3_rule_proba"] = {
            "theta": strong_thetas[h],
            "storm_ge7": binary_detection(yt, np.where(strong_flag, 7.0, 0.0), STRONG_KP),
        }
        report["horizons"][str(h)] = hrep

        print(f"\n===== h={h} ч (fine-tuned) =====")
        print(f"{'модель':<14}{'MAE':>6}{'RMSE':>7}{'bias':>7}{'±0.5':>7}{'±1.0':>7}{'±1.5':>7}")
        for name, yp in preds.items():
            m = hrep[name]["overall"]
            print(f"{name:<14}{m['mae']:>6.2f}{m['rmse']:>7.2f}{m['bias']:>7.2f}"
                  f"{m['acc05']:>6.1f}%{m['acc10']:>6.1f}%{m['acc15']:>6.1f}%")
        for name in preds:
            hyb = hrep[name]
            for thr, key in ((STORM_KP, "storm_ge5"), (STRONG_KP, "storm_ge7")):
                e = hyb[key]["event"]
                print(f"  {name} Kp>={thr:g}: события {e['hits']}/{e['n_true_events']},"
                      f" FA={e['false_alarms']}, recall={e['recall']*100:.1f}%,"
                      f" FAR={e['far']*100:.1f}%")
        g3 = hrep["g3_rule_proba"]["storm_ge7"]["event"]
        print(f"  G3-правило (P>={strong_thetas[h]:.2f}): {g3['hits']}/{g3['n_true_events']},"
              f" FA={g3['false_alarms']}, recall={g3['recall']*100:.1f}%, FAR={g3['far']*100:.1f}%")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\nсохранено", args.out)


if __name__ == "__main__":
    main()
