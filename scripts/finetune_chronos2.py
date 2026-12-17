"""Fine-tune Chronos-2 против занижения пиков G3+ (Kp>=7).

Идея: zero-shot Chronos-2 тянет прогноз к медиане и занижает пики сильных
бурь (bias G3+ до -2 на горизонте 6 ч). Дообучаем на 2014-2022 с
перевзвешиванием штормовых окон:
  - окна, где в будущих 24 ч есть Kp>=7  -> дублируем x W_STRONG
  - окна с будущим максимумом Kp 5..7    -> дублируем x W_STORM
  - спокойные окна                       -> случайная подвыборка N_QUIET
val 2023 и test 2024-2025 в обучение НЕ входят.

Окно: context 512 ч + горизонт 24 ч (как в eval_rigorous/forecast_kp),
ковариаты те же 6: bz, vsw, density, dst, bz_roll3, dvsw.

Запуск:  py -3.13 scripts/finetune_chronos2.py [--steps 1500] [--smoke]
Выход:   models/chronos2-ft-g3/finetuned-ckpt/
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from swxlib.dataset import build_kp_dataset

CONTEXT = 512
MAX_STEPS = 24
TRAIN_END = 2023  # годы < TRAIN_END
W_STRONG = 4      # дубли окон с будущим Kp>=7
W_STORM = 2       # дубли окон с будущим Kp 5..7
N_QUIET = 4000    # подвыборка спокойных окон
STRIDE_QUIET = 12
STRIDE_STORM = 2
SEED = 42

OUT = Path("models/chronos2-ft-g3")


def build_windows():
    df = build_kp_dataset(range(2014, TRAIN_END), horizons=(24,), lags=None)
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

    n = len(kp)
    lo, hi = CONTEXT, n - MAX_STEPS
    ends = np.arange(lo, hi)
    fut_max = np.array([kp[p:p + MAX_STEPS].max() for p in ends])

    idx_strong = ends[fut_max >= 7.0][::1]
    idx_storm = ends[(fut_max >= 5.0) & (fut_max < 7.0)][::STRIDE_STORM]
    idx_quiet_pool = ends[fut_max < 5.0][::STRIDE_QUIET]
    rng = np.random.default_rng(SEED)
    idx_quiet = rng.choice(idx_quiet_pool, size=min(N_QUIET, len(idx_quiet_pool)), replace=False)

    print(f"окон: G3+ {len(idx_strong)} (x{W_STRONG}), G1-G2 {len(idx_storm)} (x{W_STORM}), "
          f"спокойных {len(idx_quiet)} из {len(idx_quiet_pool)}")

    arrays = {"kp": kp, "bz": bz, "vsw": vsw, "density": den, "dst": dst,
              "bz_roll3": bz_roll3, "dvsw": dvsw}
    cov_names = ["bz", "vsw", "density", "dst", "bz_roll3", "dvsw"]

    def make(p):
        s, e = p - CONTEXT, p + MAX_STEPS
        return {
            "target": arrays["kp"][s:e],
            "past_covariates": {c: arrays[c][s:e] for c in cov_names},
        }

    inputs = []
    for p in idx_strong:
        inputs.extend([make(p)] * W_STRONG)
    for p in idx_storm:
        inputs.extend([make(p)] * W_STORM)
    for p in idx_quiet:
        inputs.append(make(p))
    rng.shuffle(inputs)
    print(f"всего серий для fine-tune: {len(inputs)}")
    return inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--mode", choices=["full", "lora"], default="full")
    ap.add_argument("--smoke", action="store_true", help="5 шагов на малой подвыборке")
    args = ap.parse_args()

    import torch
    from chronos import Chronos2Pipeline

    t0 = time.time()
    inputs = build_windows()
    if args.smoke:
        inputs = inputs[:512]
        args.steps = 5
        OUT_SM = Path("models/chronos2-ft-smoke")
    else:
        OUT_SM = OUT
    OUT_SM.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device, dtype=torch.float32)
    print(f"fit: mode={args.mode} steps={args.steps} batch={args.batch} lr={args.lr} device={device}")
    ft = pipe.fit(
        inputs,
        prediction_length=MAX_STEPS,
        context_length=CONTEXT,
        finetune_mode=args.mode,
        learning_rate=args.lr,
        num_steps=args.steps,
        batch_size=args.batch,
        output_dir=OUT_SM,
        finetuned_ckpt_name="finetuned-ckpt",
        remove_printer_callback=True,
        logging_steps=50,
    )
    meta = {
        "steps": args.steps, "batch": args.batch, "lr": args.lr, "mode": args.mode,
        "n_series": len(inputs), "train_years": f"2014-{TRAIN_END - 1}",
        "w_strong": W_STRONG, "w_storm": W_STORM, "n_quiet": N_QUIET,
        "wall_min": round((time.time() - t0) / 60, 1),
    }
    (OUT_SM / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print("готово:", OUT_SM / "finetuned-ckpt", meta)


if __name__ == "__main__":
    main()
