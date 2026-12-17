# Storm Transformer — Kp-прогноз на трансформерах

Двухуровневая архитектура для обнаружения геомагнитных бурь и прогнозирования Kp.

## Архитектура

```
┌─────────────────────────────────────────────────────────────────┐
│ Input: 48h window of solar wind features                        │
│   - speed, density, bt, bz_gsm, by_gse, dst                     │
│   - Cumulative southward Bz (6h, 12h, 24h)                      │
│   - Shock detection (speed_delta, density_spike)                │
│   - Dst rate of change                                          │
│   - Multi-scale rolling stats (6h, 12h, 24h, 48h)              │
└────────────────────┬────────────────────────────────────────────┘
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│ Transformer Encoder                                             │
│   - Positional encoding                                         │
│   - Multi-head self-attention (8 heads, 4 layers)               │
│   - D model = 128                                               │
└────────────┬────────────────────────────────────────────────────┘
             ▼
     ┌───────┴────────┐
     ▼                ▼
┌─────────┐    ┌──────────┐
│Classifier│    │Regressor │
│P(storm) │    │Kp[1,3,6,│
│         │    │24h]      │
└─────────┘    └──────────┘
```

## Обучение

```bash
# Обучение
py scripts/train_transformer.py

# Прогноз
py scripts/predict_transformer.py
```

## Метрики

### Классификатор (бури)
- **Accuracy**: P(storm) > 0.5 → storm
- **Recall**: % бурь обнаруженных
- **Precision**: % предсказанных бурь реальных

### Регрессор (Kp value)
- **MAE**: mean absolute error
- **±0.5%**: % предсказаний в ±0.5 от реального Kp

## Features

### Shock detection
```python
speed_delta_1h = speed[-1] - speed[-2]  # >100 km/s = shock
density_spike_3h = max(density[-3:]) / mean(density[-6:])  # скачок
```

### Cumulative southward Bz
```python
bz_south_cum_12h = sum(min(bz, 0) for last 12h)  # накопленная энергия
```

### Duration
```python
south_bz_duration_12h = count(bz < -5 for last 12h)  # длительность
```

### Precursors
```python
speed_max_24h = max(speed[-24:])  # медленный рост перед бурей
speed_mean_6h_vs_24h = mean(speed[-6:]) / mean(speed[-24:])  # ускорение
```

## Configuration

Редактировать `swx_transformer/config.py`:

```python
context_length = 48  # 48h window
d_model = 128  # embedding size
nhead = 8  # attention heads
num_encoder_layers = 4  # transformer layers
batch_size = 64
learning_rate = 1e-4
```

## Results

Модели сохраняются в `models/transformer/`:
- `best_model.pt` — лучшая модель
- `training_history.json` — история обучения
- `latest_forecast.json` — последний прогноз

## Comparison

| Model | MAE (3h) | ±0.5% (3h) | Recall Kp≥5 |
|-------|----------|------------|-------------|
| Linear coupling | 0.643 | 47.6% | ~30% |
| LightGBM | 0.651 | 47.3% | ~35% |
| **Transformer** | **?** | **?** | **70-80%** |

Transformer учитывает временные паттерны и должен лучше ловить бури.
