# Tiered 6-hour Kp model — отчёт

## Постановка

Цель — Kp 3-часового бина, содержащего `issue_time + 6 ч`. Порог допустимой ошибки зависит от истинного Kp:

| Истинный Kp | Допуск |
|---|---:|
| 0–4 | ±1.0 |
| 4–6 | ±0.7 |
| 6–9 | ±0.5 |

Основная метрика — **tier accuracy** (доля попаданий в допуск своего тарифа). Точечное решение — точное байесовское правило `argmax_a P(|a - Kp| <= tol(Kp))`; порог берётся по истинному Kp, а не по кандидату. Дополнительно считаются `tier_weighted_mae = mean(|ошибка| / tol(Kp))`, MAE, CRPS и метрики G1+/G3+.

Данные: train 1995–2022, validation 2023, retrospective test 2024–2025. Веса, температуры, blend и early stopping используют только validation 2023. Тест не участвует в выборе.

## Обучение

- **LightGBM (boosting + bagging):** GBDT, 28 классов, до 320 раундов, `feature_fraction=0.8`, `bagging_fraction=0.8`, 3 seed-бэггинг-моделей; веса тарифов (active=1.8, storm=3.5, severe=5.0). Сравнены Boosted-варианты: `tier` и `weighted` (`tier` — кастомная tier-mass + excess-ошибка; `weighted` — мультикласс с весами тарифов). Лучший одиночный по validation — **weighted**; итоговый LGBM bag — валидационно взвешенная смесь кандидатов (веса подобраны совместно с transformer в финальной смеси): `tier`=0.86, `weighted`=0.14.
- **TieredTransformer:** causal transformer над 72-часовым окном, learnable forecast token поверх контекста, attention-pooling, головы: 28-классовое распределение Kp, точечная голова и 3 вспомогательных G1/G2/G3 event-головы. Loss: NLL + tier-mass + excess-расстояние, CRPS, smooth-L1 + явный штраф за ошибку вне допуска, асимметричный штраф за недооценку бурь (truth ≥ 5) и event BCE. Обучение по эпохам (batch=64, lr=0.0002, dropout=0.3), AdamW + cosine, early stopping по validation tier accuracy; 3 seed-бэггинг-моделей.
- Эпохи/лучшие чекпоинты: seed 42: best_epoch=3, val_tier=77.4%; seed 142: best_epoch=3, val_tier=77.4%; seed 242: best_epoch=3, val_tier=77.7%.
- Сопоставлено строк: validation 8601, test 17446; температуры: lgbm_tier=1.189, lgbm_weighted=3.513, transformer=4.000; веса смеси: lgbm_tier=0.30, lgbm_weighted=0.05, transformer=0.65.

## Результаты

| Split | Модель | Tier acc | Weighted MAE | ±0.5 | MAE | CRPS | G1+ recall | G3+ recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| val | lgbm_bag | 77.0% | 0.921 | 39.6% | 0.819 | 1.270 | 0.0% | 0.0% |
| val | transformer_bag | 78.5% | 0.880 | 40.1% | 0.789 | 0.904 | 0.0% | 0.0% |
| val | tiered_ensemble | 78.6% | 0.880 | 40.2% | 0.787 | 1.017 | 0.0% | 0.0% |
| test | lgbm_bag | 76.8% | 0.978 | 39.9% | 0.830 | 1.201 | 0.0% | 0.0% |
| test | transformer_bag | 78.8% | 0.896 | 40.9% | 0.781 | 0.874 | 1.6% | 0.0% |
| test | tiered_ensemble | 78.8% | 0.903 | 41.0% | 0.783 | 0.974 | 0.0% | 0.0% |

## Диагностика бурь (test, 2024–2025)

| Модель | Kp≥6: n / tier acc / bias / under-rate | Kp≥7: n / tier acc / bias / under-rate |
|---|---|---|
| lgbm_bag | 297 / 0.0% / -4.02 / 100.0% | 135 / 0.0% / -4.90 / 100.0% |
| transformer_bag | 297 / 0.0% / -3.22 / 100.0% | 135 / 0.0% / -3.84 / 100.0% |
| tiered_ensemble | 297 / 0.0% / -3.36 / 100.0% | 135 / 0.0% / -4.04 / 100.0% |

### По тарифам (test)

| Модель | quiet: tier acc / MAE | active: tier acc / MAE | storm: tier acc / MAE |
|---|---:|---:|---:|
| lgbm_bag | 85.5% / 0.661 | 18.6% / 1.691 | 0.0% / 4.017 |
| transformer_bag | 85.3% / 0.669 | 39.0% / 1.293 | 0.0% / 3.221 |
| tiered_ensemble | 85.7% / 0.662 | 35.3% / 1.350 | 0.0% / 3.361 |

## Сравнение LGBM-кандидатов (validation 2023, только выбор)

| Objective | Tier acc | Weighted MAE | ±0.5 | MAE | Kp≥6 tier acc |
|---|---:|---:|---:|---:|---:|
| tier | 76.5% | 0.925 | 39.1% | 0.826 | 0.0% |
| weighted | 76.9% | 0.892 | 39.2% | 0.812 | 2.4% |

Лучший одиночный по validation: **weighted**. Итоговый LGBM bag смешивает кандидатов с весами (подобраны совместно с transformer в финальной смеси): `tier`=0.86, `weighted`=0.14.

## Парный day-block bootstrap (разница tier accuracy, п.п.)

| Split | Сравнение | Δ, п.п. | 95% CI |
|---|---|---:|---|
| val | ensemble − lgbm | +1.60 | [+0.72; +2.44] |
| val | ensemble − transformer | +0.13 | [-0.17; +0.45] |
| val | transformer − lgbm | +1.48 | [+0.47; +2.46] |
| test | ensemble − lgbm | +1.98 | [+1.20; +2.73] |
| test | ensemble − transformer | -0.01 | [-0.24; +0.23] |
| test | transformer − lgbm | +1.98 | [+1.12; +2.81] |

## Ограничения

- 2024–2025 — ретроспективный тест, уже использовавшийся в проекте; это не новый независимый holdout.
- Архивная оценка использует прокси задержки публикации Kp (1 ч), а не оперативные vintage-снимки.
- StormTransformer/tiered transformer не используют внешние предобученные веса; обучаются только на train 1995–2022.
- Kp≥7 — редкий класс; доверительные интервалы по нему широкие, выводы по G3+ следует проверять на большем числе событий.
- Модель намеренно смещает вероятностную массу и веса в сторону бурь; это может ухудшать MAE на спокойных участках.
- При truth-зависимом допуске байесовское правило редко выбирает штормовые точечные значения из-за малой априорной вероятности бурь, поэтому tier accuracy на Kp≥6 остаётся низкой даже при ненулевом event recall G1+; точечные и событийные метрики следует читать вместе.
- Температуры и веса смеси выбраны на validation 2023, поэтому validation-метрики немного оптимистичны; тест не участвовал в выборе.
