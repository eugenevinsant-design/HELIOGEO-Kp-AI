"""Исследование: какие признаки лучше предсказывают Kp.

Анализ:
  1. Корреляции между признаками и Kp на разных горизонтах
  2. Оптимальные lags для каждого признака
  3. Rolling statistics (mean, std, max за окна)
  4. Dst index как предиктор
  5. Nonlinear combinations (interaction features)
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import product

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swxlib.dataset import load_omni_year
from swxlib.coupling import newell_coupling, akasofu_epsilon, clock_angle_sin_half


def load_omni_data(years=range(2014, 2026)):
    """Загрузка OMNI2 данных."""
    frames = []
    for y in years:
        f = load_omni_year(Path(f"data/omni/omni2_{y}.dat"))
        if not f.empty:
            frames.append(f)
    df = pd.concat(frames).sort_index()
    return df


def compute_all_features(df):
    """Вычисление всех возможных признаков."""
    df = df.copy()
    
    # Базовые солнечного ветра
    v = df["speed"].to_numpy(dtype=float)
    bt = df["bt"].to_numpy(dtype=float)
    by = df["by_gse"].to_numpy(dtype=float)
    bz = df["bz_gsm"].to_numpy(dtype=float)
    density = df["density"].to_numpy(dtype=float)
    dst = df["dst"].to_numpy(dtype=float)
    
    # Coupling функции
    newell = newell_coupling(v, by, bz)
    akasofu = akasofu_epsilon(v, bt, by, bz)
    sin_half = clock_angle_sin_half(by, bz)
    
    # Bz southward (только южное)
    bz_south = np.minimum(bz, 0)
    bz_south_sq = bz_south ** 2
    
    # Bz absolute
    bz_abs = np.abs(bz)
    
    # B total
    b_total = np.sqrt(by**2 + bz**2)
    
    # Dst (negativ = буря)
    dst_abs = np.abs(dst)
    dst_negative = np.minimum(dst, 0)
    
    # Interaction features
    newell_bz = np.log1p(np.maximum(newell, 0)) * bz_south
    v_bz = v * bz_south / 1000  # normalized
    density_v = density * v / 1000  # dynamic pressure
    
    # Pack all features
    features = {
        # Solar wind
        "speed": v,
        "density": density,
        "bt": bt,
        "by": by,
        "bz": bz,
        
        # Coupling
        "newell": np.log1p(np.maximum(newell, 0)),
        "akasofu": np.log1p(np.maximum(akasofu, 0)),
        "sin_half": sin_half,
        
        # Bz variants
        "bz_south": bz_south,
        "bz_south_sq": bz_south_sq,
        "bz_abs": bz_abs,
        
        # B total
        "b_total": b_total,
        
        # Dst
        "dst": dst,
        "dst_abs": dst_abs,
        "dst_negative": dst_negative,
        
        # Interactions
        "newell_bz": newell_bz,
        "v_bz": v_bz,
        "density_v": density_v,  # dynamic pressure
    }
    
    return pd.DataFrame(features, index=df.index)


def compute_rolling_features(df, windows=(6, 12, 24, 48)):
    """Rolling statistics для ключевых признаков."""
    rolling = {}
    
    for col in ["speed", "bz_gsm", "density", "newell", "akasofu", "dst"]:
        if col not in df.columns:
            continue
        
        base = df[col]
        
        for w in windows:
            rolling[f"{col}_roll_mean_{w}h"] = base.rolling(w).mean()
            rolling[f"{col}_roll_std_{w}h"] = base.rolling(w).std()
            rolling[f"{col}_roll_max_{w}h"] = base.rolling(w).max()
            rolling[f"{col}_roll_min_{w}h"] = base.rolling(w).min()
        
        # Rolling trend (slope)
        if w >= 6:
            roll = base.rolling(w)
            rolling[f"{col}_trend_{w}h"] = roll.mean().diff(w)
    
    return pd.DataFrame(rolling, index=df.index)


def compute_cross_features(df):
    """Cross-feature interactions."""
    cross = {}
    
    # Bz × Vsw (режимы)
    cross["bz_vsw_mode"] = df["bz_gsm"] * df["speed"] / 400
    
    # High Vsw + south Bz = storm
    cross["high_vsw_south_bz"] = (df["speed"] > 600).astype(float) * np.minimum(df["bz_gsm"], 0)
    
    # Low Dst + high Vsw
    if "dst" in df.columns:
        cross["dst_vsw"] = df["dst"] * df["speed"] / 400
    
    return pd.DataFrame(cross, index=df.index)


def analyze_correlations(df, features_df, horizons=(1, 3, 6, 10, 24)):
    """Анализ корреляций признаков с будущим Kp."""
    print("=" * 80)
    print("КОРРЕЛЯЦИИ ПРИЗНАКОВ С БУДУЩИМ Kp")
    print("=" * 80)
    
    kp = df["kp"]
    results = {}
    
    for h in horizons:
        # Kp через h часов
        kp_future = kp.shift(-h)
        
        # Корреляции
        corrs = {}
        for col in features_df.columns:
            s1 = kp_future
            s2 = features_df[col]
            mask = s1.notna() & s2.notna()
            if mask.sum() > 100:
                c = s1[mask].corr(s2[mask])
                if not np.isnan(c):
                    corrs[col] = round(float(c), 3)
        
        # Сортировка по абсолютной корреляции
        corrs_sorted = sorted(corrs.items(), key=lambda x: abs(x[1]), reverse=True)
        
        results[h] = corrs_sorted
        
        print(f"\n--- h={h} ч ---")
        print(f"{'Признак':<30} {'Корреляция':>12}")
        print("-" * 60)
        for col, corr in corrs_sorted[:15]:
            marker = "*" if abs(corr) > 0.3 else ("**" if abs(corr) > 0.5 else "")
            print(f"  {col:<28} {corr:>+12.3f} {marker}")
    
    return results


def analyze_optimal_lags(df, feature_name, horizon=3):
    """Поиск оптимального lag для признака."""
    print(f"\n--- Оптимальный lag для '{feature_name}' (h={horizon}ч) ---")
    
    kp_future = df["kp"].shift(-horizon)
    
    best_lag = 0
    best_corr = 0
    
    for lag in range(0, 49):
        feat_lagged = df[feature_name].shift(lag)
        mask = kp_future.notna() & feat_lagged.notna()
        if mask.sum() > 100:
            c = float(kp_future[mask].corr(feat_lagged[mask]))
            if not np.isnan(c) and abs(c) > abs(best_corr):
                best_corr = c
                best_lag = lag
    
    print(f"  Lag: {best_lag} ч, Корреляция: {best_corr:.3f}")
    return best_lag, best_corr


def build_enhanced_dataset(df, horizons=(3, 6, 10, 24)):
    """Построение улучшенного датасета."""
    print("\n" + "=" * 80)
    print("ПОСТРОЕНИЕ УЛУЧШЕННОГО ДАТАСЕТА")
    print("=" * 80)
    
    # Базовые признаки
    features = compute_all_features(df)
    
    # Rolling features
    print("  Вычисление rolling features...")
    rolling = compute_rolling_features(df)
    
    # Cross features
    print("  Вычисление cross features...")
    cross = compute_cross_features(df)
    
    # Объединяем
    all_features = pd.concat([features, rolling, cross], axis=1)
    
    # Добавляем цели
    target_cols = {}
    for h in horizons:
        target_cols[f"kp_t{h}"] = df["kp"].shift(-h)
    
    targets = pd.DataFrame(target_cols, index=df.index)
    
    # Объединяем
    dataset = pd.concat([all_features, targets], axis=1)
    
    # Drop NaN
    dataset = dataset.dropna(subset=[f"kp_t{h}" for h in horizons])
    
    print(f"\n  Итого признаков: {len(dataset.columns) - len(horizons)}")
    print(f"  Строк: {len(dataset)}")
    
    return dataset


def main():
    print("=" * 80)
    print("РЕСЕРЧ: УЛУЧШЕНИЕ МОДЕЛИ ПРОГНОЗА Kp")
    print("=" * 80)
    
    # Загрузка данных
    print("\n[1/5] Загрузка OMNI2 (2014-2025)...")
    df = load_omni_data(range(2014, 2026))
    print(f"  Строки: {len(df)}")
    
    # Вычисление признаков
    print("\n[2/5] Вычисление признаков...")
    features = compute_all_features(df)
    
    # Корреляционный анализ
    print("\n[3/5] Корреляционный анализ...")
    corrs = analyze_correlations(df, features)
    
    # Оптимальные lags
    print("\n[4/5] Поиск оптимальных lags...")
    optimal_lags = {}
    for feat in ["speed", "bz_gsm", "newell", "dst", "density"]:
        if feat in df.columns:
            lag, corr = analyze_optimal_lags(df, feat, horizon=3)
            optimal_lags[feat] = {"lag": lag, "corr": corr}
    
    # Построение улучшенного датасета
    print("\n[5/5] Построение улучшенного датасета...")
    dataset = build_enhanced_dataset(df)
    
    # Сохранение результатов
    output = {
        "correlations": {str(h): [{"feature": f, "correlation": c} for f, c in corrs[h]] for h in corrs},
        "optimal_lags": optimal_lags,
        "dataset_shape": list(dataset.shape),
        "dataset_columns": list(dataset.columns),
    }
    
    with open("data/plots/research_results.json", "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"\nСохранено: data/plots/research_results.json")
    
    # Ключевые выводы
    print("\n" + "=" * 80)
    print("КЛЮЧЕВЫЕ ВЫВОДЫ")
    print("=" * 80)
    
    print("\nТоп-5 признаков для h=3ч:")
    for feat, corr in corrs[3][:5]:
        print(f"  {feat}: {corr:.3f}")
    
    print("\nОптимальные lags (h=3ч):")
    for feat, info in optimal_lags.items():
        print(f"  {feat}: lag={info['lag']}ч, corr={info['corr']:.3f}")
    
    print(f"\nУлучшенный датасет: {dataset.shape[0]} строк × {dataset.shape[1]} признаков")


if __name__ == "__main__":
    main()
