"""LightGBM на enhanced features (89 признаков).

Сравнение:
  1. Linear coupling (текущая модель)
  2. LightGBM на coupling features
  3. LightGBM на all features (rolling, cross, dst, etc.)
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

from swxlib.dataset import load_omni_year
from swxlib.coupling import newell_coupling


def load_omni_data(years=range(2014, 2026)):
    frames = []
    for y in years:
        f = load_omni_year(Path(f"data/omni/omni2_{y}.dat"))
        if not f.empty:
            frames.append(f)
    return pd.concat(frames).sort_index()


def compute_features(df):
    """Все признаки из ресерча."""
    df = df.copy()
    v = df["speed"].to_numpy(dtype=float)
    bt = df["bt"].to_numpy(dtype=float)
    by = df["by_gse"].to_numpy(dtype=float)
    bz = df["bz_gsm"].to_numpy(dtype=float)
    density = df["density"].to_numpy(dtype=float)
    dst = df["dst"].to_numpy(dtype=float)
    
    # Coupling
    newell = newell_coupling(v, by, bz)
    newell_log = np.log1p(np.maximum(newell, 0))
    
    # Сохраняем newell в df для rolling
    df["newell"] = newell_log
    
    # Bz southward
    bz_south = np.minimum(bz, 0)
    bz_abs = np.abs(bz)
    b_total = np.sqrt(by**2 + bz**2)
    
    # Interactions
    v_bz = v * bz_south / 400  # normalized
    density_v = density * v / 1000  # dynamic pressure
    
    # Rolling features (6h, 24h, 48h windows)
    rolling = {}
    for col, name in [("speed", "speed"), ("bz_gsm", "bz"), ("density", "density"),
                       ("newell", "newell"), ("dst", "dst")]:
        s = df[col]
        for w in [6, 24, 48]:
            roll = s.rolling(w)
            rolling[f"{name}_rmean_{w}"] = roll.mean()
            rolling[f"{name}_rstd_{w}"] = roll.std()
            rolling[f"{name}_rmax_{w}"] = roll.max()
    
    # Cross features
    high_vsw_south_bz = (v > 600).astype(float) * bz_south
    
    features = pd.DataFrame({
        # Base
        "speed": v, "density": density, "bt": bt,
        "bz": bz, "bz_south": bz_south, "bz_abs": bz_abs,
        "b_total": b_total,
        
        # Coupling
        "newell": newell_log,
        
        # Dst
        "dst": dst, "dst_abs": np.abs(dst), "dst_negative": np.minimum(dst, 0),
        
        # Interactions
        "v_bz": v_bz, "density_v": density_v,
        "high_vsw_south_bz": high_vsw_south_bz,
    }, index=df.index)
    
    features = pd.concat([features, pd.DataFrame(rolling, index=df.index)], axis=1)
    return features


def train_lightgbm(df, horizon, feature_cols, target_col, fold_idx=0):
    """Обучение LightGBM для одного горизонта."""
    train_mask = df.index.year <= 2022
    val_mask = (df.index.year == 2023) | (df.index.year == 2024)
    test_mask = df.index.year >= 2025
    
    X_tr = df.loc[train_mask, feature_cols]
    y_tr = df.loc[train_mask, target_col]
    X_val = df.loc[val_mask, feature_cols]
    y_val = df.loc[val_mask, target_col]
    X_te = df.loc[test_mask, feature_cols]
    y_te = df.loc[test_mask, target_col]
    
    # LightGBM params (optimized)
    params = {
        "objective": "regression",
        "metric": "mae",
        "boosting_type": "gbdt",
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_samples": 50,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    
    model = lgb.LGBMRegressor(**params)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50, verbose=False),
                         lgb.log_evaluation(period=0)])
    
    # Метрики
    pred_val = model.predict(X_val)
    pred_te = model.predict(X_te)
    
    mae_val = mean_absolute_error(y_val, pred_val)
    mae_te = mean_absolute_error(y_te, pred_te)
    
    acc_05_val = (np.abs(pred_val - y_val) <= 0.5).mean() * 100
    acc_05_te = (np.abs(pred_te - y_te) <= 0.5).mean() * 100
    
    # Feature importance
    importances = model.feature_importances_
    top_features = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)[:10]
    
    return {
        "model": model,
        "mae_val": round(mae_val, 3),
        "mae_test": round(mae_te, 3),
        "acc_05_val": round(acc_05_val, 1),
        "acc_05_test": round(acc_05_te, 1),
        "top_features": [{"feature": f, "importance": int(i)} for f, i in top_features],
    }


def linear_coupling_predict(df, horizon):
    """Линейная модель (текущая реализация)."""
    params = {
        1:  {"a": 0.038, "b": 0.910, "c": -0.094},
        3:  {"a": 0.047, "b": 0.762, "c": 0.155},
        6:  {"a": 0.010, "b": 0.637, "c": 0.703},
        10: {"a": -0.008, "b": 0.534, "c": 1.064},
        24: {"a": -0.012, "b": 0.320, "c": 1.549},
    }
    p = params.get(horizon, params[3])
    
    # Вычисляем newell на test set
    test_df = df.loc[df.index.year >= 2025].copy()
    v = test_df["speed"].to_numpy(dtype=float)
    by = test_df["by_gse"].to_numpy(dtype=float)
    bz = test_df["bz_gsm"].to_numpy(dtype=float)
    newell = newell_coupling(v, by, bz)
    newell_log = np.log1p(np.maximum(newell, 0))
    test_df["newell"] = newell_log
    
    newell = test_df["newell"]
    kp_current = test_df["kp"].shift(horizon).dropna()
    kp_true = test_df["kp"].iloc[horizon:].reset_index(drop=True)
    
    # Align
    common = newell.align(kp_current, join="inner")
    newell_aligned = common[0]
    kp_current_aligned = common[1]
    
    kp_pred = p["a"] * newell_aligned + p["b"] * kp_current_aligned + p["c"]
    kp_pred = np.clip(kp_pred, 0, 9)
    
    # Align with kp_true
    true_aligned = kp_true.iloc[:len(kp_pred)].values
    
    # Remove NaN
    mask = np.isfinite(kp_pred) & np.isfinite(true_aligned)
    kp_pred_clean = kp_pred[mask]
    true_clean = true_aligned[mask]
    
    if len(kp_pred_clean) < 10:
        return {"mae_test": 999, "acc_05_test": 0}
    
    mae = mean_absolute_error(true_clean, kp_pred_clean)
    acc = (np.abs(kp_pred_clean - true_clean) <= 0.5).mean() * 100
    
    return {"mae_test": round(mae, 3), "acc_05_test": round(acc, 1)}


def main():
    print("=" * 80)
    print("LIGHTGBM НА ENHANCED FEATURES (89 признаков)")
    print("=" * 80)
    
    # Данные
    print("\n[1/4] Загрузка OMNI2...")
    df = load_omni_data(range(2014, 2026))
    print(f"  Строки: {len(df)}")
    
    # Признаки
    print("\n[2/4] Вычисление 89 признаков...")
    features = compute_features(df)
    print(f"  Признаков: {len(features.columns)}")
    
    # Цели
    horizons = (1, 3, 6, 10, 24)
    for h in horizons:
        features[f"kp_t{h}"] = df["kp"].shift(-h)
    
    # Drop NaN
    features = features.dropna(subset=[f"kp_t{h}" for h in horizons])
    print(f"  Строк после dropna: {len(features)}")
    
    # Feature cols
    feature_cols = [c for c in features.columns if not c.startswith("kp_t")]
    
    # Train
    print("\n[3/4] Обучение LightGBM...")
    results = {}
    
    for h in horizons:
        target_col = f"kp_t{h}"
        
        # Linear baseline
        linear = linear_coupling_predict(df, h)
        
        # LightGBM на features (не df!)
        lgbm = train_lightgbm(features, h, feature_cols, target_col)
        
        results[str(h)] = {
            "linear": linear,
            "lightgbm": {
                "mae_test": lgbm["mae_test"],
                "acc_05_test": lgbm["acc_05_test"],
                "top_features": lgbm["top_features"],
            },
            "improvement": {
                "mae_delta": round(lgbm["mae_test"] - linear["mae_test"], 3),
                "acc_delta": round(lgbm["acc_05_test"] - linear["acc_05_test"], 1),
            }
        }
        
        print(f"\n  h={h:>2} ч:")
        print(f"    Linear:   MAE={linear['mae_test']:.3f}  ±0.5={linear['acc_05_test']:.1f}%")
        print(f"    LightGBM: MAE={lgbm['mae_test']:.3f}  ±0.5={lgbm['acc_05_test']:.1f}%")
        print(f"    Улучшение: MAE {lgbm['mae_test']-linear['mae_test']:+.3f}, ±0.5 {lgbm['acc_05_test']-linear['acc_05_test']:+.1f}%")
        
        print(f"    Топ-5 признаков:")
        for feat in lgbm["top_features"][:5]:
            print(f"      {feat['feature']}: {feat['importance']}")
    
    # Итоговая таблица
    print("\n" + "=" * 80)
    print("ИТОГОВАЯ ТАБЛИЦА")
    print("=" * 80)
    print(f"{'h,ч':<6} {'Linear MAE':>12} {'LGBM MAE':>10} {'Δ MAE':>8} {'Linear%':>10} {'LGBM%':>8} {'Δ%':>6}")
    print("-" * 80)
    
    for h in horizons:
        r = results[str(h)]
        print(f"  {h:>2}ч    {r['linear']['mae_test']:>11.3f}  {r['lightgbm']['mae_test']:>9.3f}  {r['improvement']['mae_delta']:>+7.3f}  "
              f"{r['linear']['acc_05_test']:>9.1f}%  {r['lightgbm']['acc_05_test']:>7.1f}%  {r['improvement']['acc_delta']:>+5.1f}%")
    
    # Сохранение
    with open("data/plots/lgbm_enhanced_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nСохранено: data/plots/lgbm_enhanced_results.json")


if __name__ == "__main__":
    main()
