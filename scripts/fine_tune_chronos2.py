"""Fine-tune Chronos-2 на GPU с существующего checkpoint.

Checkpoint: models/chronos2-ft-g3/finetuned-ckpt/
Гиперпараметры из meta.json: lr=1e-6, batch=256, steps=600, w_strong=4, w_storm=2

Запуск:
    py -3.13 scripts/fine_tune_chronos2.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from swxlib.dataset import build_kp_dataset

# --- Конфиг ---
CKPT_PATH = ROOT / "models" / "chronos2-ft-g3" / "finetuned-ckpt"
META_PATH = ROOT / "models" / "chronos2-ft-g3" / "meta.json"
OUTPUT_PATH = ROOT / "models" / "chronos2-ft-g3" / "finetuned-ckpt-final"

# Гиперпараметры из meta.json
META = json.loads(META_PATH.read_text())
LR = META.get("lr", 1e-6)
BATCH_SIZE = META.get("batch", 256)
N_STEPS = META.get("steps", 600)
W_STRONG = META.get("w_strong", 4)
W_STORM = META.get("w_storm", 2)

# Данные
HORIZONS = (3, 6, 10, 24)
CONTEXT = 512
MAX_STEPS = 24


def load_data():
    """Загрузка и подготовка данных для fine-tune."""
    print("[1/4] Загрузка данных...")
    df = build_kp_dataset(
        range(2014, 2026),
        horizons=HORIZONS,
        lags=None,  # не нужны для Chronos
    )
    print(f"  Строки: {len(df)}, Период: {df.index.min()} to {df.index.max()}")
    
    # Разбиение: train=2014-2022, val=2023, test=2024-2025
    yr = df.index.year
    train_df = df[yr <= 2022]
    val_df = df[(yr == 2023)]
    test_df = df[yr >= 2024]
    
    print(f"  Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    return df, train_df, val_df, test_df


def create_dataloader(df, context=CONTEXT, batch_size=BATCH_SIZE):
    """Создание DataLoader для Chronos-2."""
    targets = df["kp"].to_numpy(dtype=np.float32)
    indices = list(range(len(targets) - context))
    
    batches = []
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start:start + batch_size]
        batch_targets = []
        for idx in batch_idx:
            target = torch.tensor(targets[idx:idx + context], dtype=torch.float32)
            batch_targets.append({"target": target})
        batches.append(batch_targets)
    
    return batches


def compute_loss(pred, target, weights=None):
    """Weighted quantile loss."""
    if weights is None:
        weights = torch.arange(1, pred.shape[1] + 1, dtype=torch.float32)
    
    # Quantile loss
    diff = target.unsqueeze(1) - pred
    quantile_loss = torch.mean(
        torch.max(weights * diff, (weights - 1) * diff)
    )
    return quantile_loss


def train():
    """Основной цикл fine-tune."""
    print("=" * 70)
    print("Fine-tune Chronos-2 на GPU")
    print("=" * 70)
    
    # 1. Данные
    df, train_df, val_df, test_df = load_data()
    
    # 2. Модель
    print(f"\n[2/4] Загрузка модели с checkpoint...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")
    
    pipe = BaseChronosPipeline.from_pretrained(
        str(CKPT_PATH),
        device_map=device,
        torch_dtype=torch.float32,
    )
    print(f"  Model loaded from: {CKPT_PATH}")
    
    # 3. Обучение
    print(f"\n[3/4] Fine-tune ({N_STEPS} steps, lr={LR}, batch={BATCH_SIZE})...")
    optimizer = torch.optim.AdamW(pipe.model.parameters(), lr=LR, weight_decay=0.01)
    
    train_batches = create_dataloader(train_df)
    print(f"  Train batches: {len(train_batches)}")
    
    start_time = time.time()
    best_val_loss = float("inf")
    
    for step in range(N_STEPS):
        pipe.model.train()
        optimizer.zero_grad()
        
        # Случайный батч
        batch_idx = np.random.randint(0, len(train_batches))
        batch = train_batches[batch_idx]
        
        # Forward pass
        targets = [b["target"] for b in batch]
        
        # Chronos predict с градиентами
        with torch.no_grad():
            # Получаем предсказания для loss computation
            pred = pipe.predict(batch, prediction_length=MAX_STEPS)
        
        # Вычисляем loss
        # pred - это список тензоров, каждый (batch, n_quantiles, prediction_length)
        total_loss = 0
        for i, p in enumerate(pred):
            target = targets[i].unsqueeze(1)  # (batch, 1, prediction_length)
            # Берём первые prediction_length шагов
            p_slice = p[:, :, :MAX_STEPS]
            total_loss += compute_loss(p_slice, target)
        
        total_loss /= len(pred)
        
        if step % 10 == 0:
            print(f"  Step {step}/{N_STEPS}: loss={total_loss.item():.4f}")
        
        # Backward
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), 1.0)
        optimizer.step()
        
        # Валидация каждые 50 шагов
        if (step + 1) % 50 == 0:
            pipe.model.eval()
            val_loss = 0
            val_count = 0
            
            # Валидация на подвыборке
            val_batches = create_dataloader(val_df, batch_size=min(32, BATCH_SIZE))
            for vb in val_batches[:10]:  # 10 батчей для скорости
                with torch.no_grad():
                    vp = pipe.predict(vb, prediction_length=MAX_STEPS)
                for i, p in enumerate(vp):
                    t = vb[i]["target"].unsqueeze(1)
                    ps = p[:, :, :MAX_STEPS]
                    val_loss += compute_loss(ps, t).item()
                    val_count += 1
            
            if val_count > 0:
                avg_val_loss = val_loss / val_count
                print(f"  Val loss @ step {step+1}: {avg_val_loss:.4f}")
                
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    print(f"  ** New best! Saving checkpoint...")
                    pipe.save_pretrained(str(OUTPUT_PATH))
    
    elapsed = time.time() - start_time
    print(f"\n  Training completed in {elapsed/60:.1f} min")
    print(f"  Best val loss: {best_val_loss:.4f}")
    
    # 4. Тестирование
    print(f"\n[4/4] Тестирование...")
    pipe.model.eval()
    
    test_batches = create_dataloader(test_df, batch_size=64)
    test_preds = []
    test_targets = []
    
    with torch.no_grad():
        for tb in test_batches[:20]:  # 20 батчей
            pred = pipe.predict(tb, prediction_length=MAX_STEPS)
            for i, p in enumerate(pred):
                test_preds.append(p[:, :, 0].cpu().numpy())  # медиана (q0.5)
                test_targets.append(tb[i]["target"][-1].cpu().numpy())  # следующая точка
    
    if test_preds:
        tp = np.concatenate(test_preds)
        tt = np.concatenate(test_targets)
        mae = np.mean(np.abs(tp - tt))
        acc_05 = np.mean(np.abs(tp - tt) <= 0.5) * 100
        print(f"  Test MAE: {mae:.3f}")
        print(f"  Test ±0.5: {acc_05:.1f}%")
    
    # Сохранение итогов
    results = {
        "steps": N_STEPS,
        "lr": LR,
        "batch_size": BATCH_SIZE,
        "best_val_loss": best_val_loss,
        "elapsed_min": round(elapsed / 60, 1),
        "device": device,
        "checkpoint": str(OUTPUT_PATH),
    }
    
    results_path = ROOT / "models" / "chronos2-ft-g3" / "ft_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results: {results_path}")
    
    return results


if __name__ == "__main__":
    results = train()
