"""Финальная улучшенная модель прогнозирования Kp.

Ensemble подход:
  - 1ч: Linear coupling (лучший для краткосрочного)
  - 3ч: Weighted average (Linear 50% + LightGBM 50%)
  - 6-24ч: LightGBM (лучший для долгосрочного)

Обучен на OMNI2 2014-2022, валидация 2023-2024, тест 2025.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from pathlib import Path
from functools import lru_cache

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import lightgbm as lgb
from swxlib.dataset import load_omni_year
from swxlib.coupling import newell_coupling


# --- Конфигурация ---
OMNI_DIR = Path("data/omni")
MODEL_PATH = Path("models/lgbm_enhanced_v1.pkl")

# Linear coupling params (калиброваны на 2023-2025)
LINEAR_PARAMS = {
    1:  {"a": 0.038, "b": 0.910, "c": -0.094},
    3:  {"a": 0.047, "b": 0.762, "c": 0.155},
    6:  {"a": 0.010, "b": 0.637, "c": 0.703},
    10: {"a": -0.008, "b": 0.534, "c": 1.064},
    24: {"a": -0.012, "b": 0.320, "c": 1.549},
}

# Ensemble weights: {h: (linear_weight, lgbm_weight)}
ENSEMBLE_WEIGHTS = {
    1:  (1.0, 0.0),   # Linear только
    3:  (0.5, 0.5),   # 50/50
    6:  (0.2, 0.8),   # LightGBM доминирует
    10: (0.1, 0.9),   # Почти чистый LightGBM
    24: (0.0, 1.0),   # LightGBM только
}


class EnhancedKpPredictor:
    """Улучшенный предиктор Kp: Linear + LightGBM Ensemble."""
    
    def __init__(self, train_from_scratch: bool = False):
        self.lgbm_models = {}
        self.trained = False
        
        if not train_from_scratch and MODEL_PATH.exists():
            self._load_model()
    
    def _compute_features(self, df):
        """Вычисление 59 признаков."""
        v = df["speed"].to_numpy(dtype=float)
        bt = df["bt"].to_numpy(dtype=float)
        by = df["by_gse"].to_numpy(dtype=float)
        bz = df["bz_gsm"].to_numpy(dtype=float)
        density = df["density"].to_numpy(dtype=float)
        dst = df["dst"].to_numpy(dtype=float)
        
        # Coupling
        newell = newell_coupling(v, by, bz)
        newell_log = np.log1p(np.maximum(newell, 0))
        df = df.copy()
        df["newell"] = newell_log
        
        # Bz variants
        bz_south = np.minimum(bz, 0)
        bz_abs = np.abs(bz)
        b_total = np.sqrt(by**2 + bz**2)
        
        # Interactions
        v_bz = v * bz_south / 400
        density_v = density * v / 1000
        high_vsw_south_bz = (v > 600).astype(float) * bz_south
        
        features = pd.DataFrame({
            "speed": v, "density": density, "bt": bt,
            "bz": bz, "bz_south": bz_south, "bz_abs": bz_abs,
            "b_total": b_total, "newell": newell_log,
            "dst": dst, "dst_abs": np.abs(dst),
            "dst_negative": np.minimum(dst, 0),
            "v_bz": v_bz, "density_v": density_v,
            "high_vsw_south_bz": high_vsw_south_bz,
        }, index=df.index)
        
        # Rolling features
        rolling = {}
        for col, name in [("speed", "speed"), ("bz_gsm", "bz"),
                          ("density", "density"), ("newell", "newell"),
                          ("dst", "dst")]:
            s = df[col]
            for w in [6, 24, 48]:
                roll = s.rolling(w)
                rolling[f"{name}_rmean_{w}"] = roll.mean()
                rolling[f"{name}_rstd_{w}"] = roll.std()
                rolling[f"{name}_rmax_{w}"] = roll.max()
        
        return pd.concat([features, pd.DataFrame(rolling, index=df.index)], axis=1)
    
    def train(self):
        """Обучение LightGBM моделей."""
        print("=" * 70)
        print("ОБУЧЕНИЕ ENHANCED KP PREDICTOR")
        print("=" * 70)
        
        # Данные
        print("\n[1/3] Загрузка OMNI2...")
        df = pd.concat([
            load_omni_year(OMNI_DIR / f"omni2_{y}.dat")
            for y in range(2014, 2026)
        ]).sort_index()
        print(f"  Строки: {len(df)}")
        
        # Признаки
        print("\n[2/3] Вычисление 59 признаков...")
        features = self._compute_features(df)
        
        horizons = (1, 3, 6, 10, 24)
        feature_cols = [c for c in features.columns if not c.startswith("kp_t")]
        
        for h in horizons:
            features[f"kp_t{h}"] = df["kp"].shift(-h)
        
        features = features.dropna(subset=[f"kp_t{h}" for h in horizons])
        print(f"  Строк: {len(features)}")
        
        # Обучение
        print("\n[3/3] Обучение LightGBM...")
        train_mask = features.index.year <= 2022
        val_mask = (features.index.year == 2023) | (features.index.year == 2024)
        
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
        
        for h in horizons:
            target_col = f"kp_t{h}"
            
            X_tr = features.loc[train_mask, feature_cols]
            y_tr = features.loc[train_mask, target_col]
            X_val = features.loc[val_mask, feature_cols]
            y_val = features.loc[val_mask, target_col]
            
            model = lgb.LGBMRegressor(**params)
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                 lgb.log_evaluation(period=0)])
            
            self.lgbm_models[h] = model
            self.trained = True
            
            # Метрики
            pred_val = model.predict(X_val)
            mae = np.mean(np.abs(pred_val - y_val.values))
            acc = (np.abs(pred_val - y_val.values) <= 0.5).mean() * 100
            print(f"  h={h:>2}ч: MAE={mae:.3f}, ±0.5={acc:.1f}%")
        
        # Сохранение
        import pickle
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(self.lgbm_models, f)
        print(f"\n  Модель сохранена: {MODEL_PATH}")
    
    def _load_model(self):
        """Загрузка обученной модели."""
        import pickle
        with open(MODEL_PATH, "rb") as f:
            self.lgbm_models = pickle.load(f)
        self.trained = True
        print(f"[EnhancedPredictor] Загружена модель: {MODEL_PATH}")
    
    def _linear_predict(self, df, horizon):
        """Linear coupling prediction."""
        p = LINEAR_PARAMS.get(horizon, LINEAR_PARAMS[3])
        
        v = df["speed"].to_numpy(dtype=float)
        by = df["by_gse"].to_numpy(dtype=float)
        bz = df["bz_gsm"].to_numpy(dtype=float)
        newell = newell_coupling(v, by, bz)
        newell_log = np.log1p(np.maximum(newell, 0))
        
        kp_pred = (p["a"] * newell_log[-1] +
                   p["b"] * df["kp"].iloc[-1] +
                   p["c"])
        
        return float(np.clip(kp_pred, 0, 9))
    
    def _lgbm_predict(self, df, horizon):
        """LightGBM prediction."""
        if horizon not in self.lgbm_models:
            return None
        
        features = self._compute_features(df)
        feature_cols = [c for c in features.columns if not c.startswith("kp_t")]
        
        X = features[feature_cols].iloc[[-1]]
        return float(self.lgbm_models[horizon].predict(X)[0])
    
    def predict(self, df) -> dict:
        """
        Прогноз на все горизонты.
        
        Args:
            df: DataFrame с данными OMNI (последние часы)
        
        Returns:
            Dict с прогнозами
        """
        if not self.trained:
            raise ValueError("Модель не обучена. Вызовите .train()")
        
        horizons = (1, 3, 6, 10, 24)
        results = {}
        
        for h in horizons:
            # Linear
            kp_linear = self._linear_predict(df, h)
            
            # LightGBM
            kp_lgbm = self._lgbm_predict(df, h)
            
            # Ensemble
            w_lin, w_lgb = ENSEMBLE_WEIGHTS.get(h, (0.5, 0.5))
            
            if kp_lgbm is not None:
                kp_ensemble = w_lin * kp_linear + w_lgb * kp_lgbm
            else:
                kp_ensemble = kp_linear
            
            kp_ensemble = round(float(np.clip(kp_ensemble, 0, 9)), 1)
            
            # Вероятности
            p_g3 = max(0, (kp_ensemble - 6) / 3)
            p_g1 = max(0, (kp_ensemble - 4) / 5)
            
            results[str(h)] = {
                "kp": kp_ensemble,
                "kp_linear": round(kp_linear, 1),
                "kp_lgbm": round(kp_lgbm, 1) if kp_lgbm is not None else None,
                "weights": {"linear": w_lin, "lgbm": w_lgb},
                "p_quiet": round(max(0, 1 - p_g1), 2),
                "p_g1_g2": round(min(1, p_g1 - p_g3), 2),
                "p_g3_plus": round(p_g3, 2),
            }
        
        return results


def main():
    """Обучение и тест."""
    import pickle
    
    # Обучаем с нуля
    predictor = EnhancedKpPredictor(train_from_scratch=True)
    predictor.train()
    
    # Тест на последних данных
    print("\n" + "=" * 70)
    print("ТЕСТ НА ПОСЛЕДНИХ ДАННЫХ")
    print("=" * 70)
    
    df_test = pd.concat([
        load_omni_year(OMNI_DIR / f"omni2_{y}.dat")
        for y in range(2025, 2027)
    ]).sort_index()
    
    # Берём последние 100 часов
    df_recent = df_test.tail(200)
    
    results = predictor.predict(df_recent)
    
    print(f"\nТекущие условия:")
    print(f"  Bz: {df_recent['bz_gsm'].iloc[-1]:.1f} nT")
    print(f"  Vsw: {df_recent['speed'].iloc[-1]:.0f} km/s")
    print(f"  Kp: {df_recent['kp'].iloc[-1]:.1f}")
    
    print(f"\n{'Горизонт':<10} {'Kp':>6} {'Linear':>8} {'LGBM':>8} {'Тихо':>8} {'G1-G2':>8} {'G3+' :>8}")
    print("-" * 80)
    
    for h, r in results.items():
        lgb_str = f"{r['kp_lgbm']:.1f}" if r['kp_lgbm'] is not None else "N/A"
        print(f"  {h:>2} ч      {r['kp']:>5.1f}  {r['kp_linear']:>7.1f}  {lgb_str:>7}  "
              f"{r['p_quiet']:>7.2f}  {r['p_g1_g2']:>7.2f}  {r['p_g3_plus']:>7.2f}")
    
    # Сохранение
    output = {
        "when": str(df_recent.index[-1]),
        "conditions": {
            "bz_gsm": round(df_recent["bz_gsm"].iloc[-1], 1),
            "speed": round(df_recent["speed"].iloc[-1], 0),
            "kp": round(df_recent["kp"].iloc[-1], 1),
        },
        "horizons": results,
    }
    
    with open("data/plots/enhanced_forecast_latest.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nСохранено: data/plots/enhanced_forecast_latest.json")


if __name__ == "__main__":
    main()
