# Tiered 3-hour Kp model — отчёт

## Постановка

Цель — Kp 3-часового бина, содержащего `issue_time + 3 ч`. Порог допустимой ошибки зависит от истинного Kp:

| Истинный Kp | Допуск |
|---|---:|
| 0–4 | ±1.0 |
| 4–6 | ±0.7 |
| 6–9 | ±0.5 |

Основная метрика — **tier accuracy** (доля попаданий в допуск своего тарифа). Точечное решение — точное байесовское правило `argmax_a P(|a - Kp| <= tol(Kp))`; порог берётся по истинному Kp, а не по кандидату. Дополнительно считаются `tier_weighted_mae = mean(|ошибка| / tol(Kp))`, MAE, CRPS и метрики G1+/G3+.

Данные: train 1995–2022, validation 2023, retrospective test 2024–2025. Веса, температуры, blend и early stopping используют только validation 2023. Тест не участвует в выборе.

## Обучение

- **LightGBM (boosting + bagging):** GBDT, 28 классов, до 320 раундов, `feature_fraction=0.8`, `bagging_fraction=0.8`, 3 seed-бэггинг-моделей; веса тарифов (active=1.8, storm=3.5, severe=5.0). Сравнены Boosted-варианты: `tier` и `weighted` (`tier` — кастомная tier-mass + excess-ошибка; `weighted` — мультикласс с весами тарифов). Лучший одиночный по validation — **weighted**; итоговый LGBM bag — валидационно взвешенная смесь кандидатов (веса подобраны совместно с transformer в финальной смеси): `tier`=0.62, `weighted`=0.38.
- **TieredTransformer:** causal transformer над 72-часовым окном, learnable forecast token поверх контекста, attention-pooling, головы: 28-классовое распределение Kp, точечная голова и 3 вспомогательных G1/G2/G3 event-головы. Loss: NLL + tier-mass + excess-расстояние, CRPS, smooth-L1 + явный штраф за ошибку вне допуска, асимметричный штраф за недооценку бурь (truth ≥ 5) и event BCE. Обучение по эпохам (batch=64, lr=0.0002, dropout=0.3), AdamW + cosine, early stopping по validation tier accuracy; 3 seed-бэггинг-моделей.
- Эпохи/лучшие чекпоинты: seed 42: best_epoch=7, val_tier=83.4%; seed 142: best_epoch=7, val_tier=83.1%; seed 242: best_epoch=7, val_tier=83.8%.
- Сопоставлено строк: validation 8604, test 17449; температуры: lgbm_tier=3.830, lgbm_weighted=3.513, transformer=1.610; веса смеси: lgbm_tier=0.40, lgbm_weighted=0.25, transformer=0.35.

## Результаты

| Split | Модель | Tier acc | Weighted MAE | ±0.5 | MAE | CRPS | G1+ recall | G3+ recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| val | lgbm_bag | 82.1% | 0.789 | 42.7% | 0.716 | 1.050 | 0.0% | 0.0% |
| val | transformer_bag | 83.8% | 0.746 | 44.4% | 0.684 | 0.495 | 15.1% | 0.0% |
| val | tiered_ensemble | 84.0% | 0.748 | 44.1% | 0.685 | 0.765 | 12.1% | 0.0% |
| test | lgbm_bag | 82.6% | 0.809 | 44.6% | 0.709 | 0.999 | 0.0% | 0.0% |
| test | transformer_bag | 83.3% | 0.759 | 45.8% | 0.679 | 0.495 | 24.8% | 12.6% |
| test | tiered_ensemble | 83.6% | 0.764 | 45.8% | 0.679 | 0.742 | 13.2% | 1.5% |

## Диагностика бурь (test, 2024–2025)

| Модель | Kp≥6: n / tier acc / bias / under-rate | Kp≥7: n / tier acc / bias / under-rate |
|---|---|---|
| lgbm_bag | 296 / 0.0% / -2.90 / 100.0% | 135 / 0.0% / -3.59 / 100.0% |
| transformer_bag | 296 / 8.1% / -2.12 / 91.6% | 135 / 4.4% / -2.43 / 95.6% |
| tiered_ensemble | 296 / 5.1% / -2.32 / 94.9% | 135 / 0.7% / -2.72 / 99.3% |

### По тарифам (test)

| Модель | quiet: tier acc / MAE | active: tier acc / MAE | storm: tier acc / MAE |
|---|---:|---:|---:|
| lgbm_bag | 88.5% / 0.617 | 48.0% / 1.103 | 0.0% / 2.895 |
| transformer_bag | 88.0% / 0.619 | 57.7% / 0.934 | 8.1% / 2.140 |
| tiered_ensemble | 88.7% / 0.610 | 54.9% / 0.977 | 5.1% / 2.333 |

## Сравнение LGBM-кандидатов (validation 2023, только выбор)

| Objective | Tier acc | Weighted MAE | ±0.5 | MAE | Kp≥6 tier acc |
|---|---:|---:|---:|---:|---:|
| tier | 81.3% | 0.776 | 42.5% | 0.720 | 20.5% |
| weighted | 82.2% | 0.774 | 42.5% | 0.715 | 9.6% |

Лучший одиночный по validation: **weighted**. Итоговый LGBM bag смешивает кандидатов с весами (подобраны совместно с transformer в финальной смеси): `tier`=0.62, `weighted`=0.38.

## Парный day-block bootstrap (разница tier accuracy, п.п.)

| Split | Сравнение | Δ, п.п. | 95% CI |
|---|---|---:|---|
| val | ensemble − lgbm | +1.88 | [+1.23; +2.54] |
| val | ensemble − transformer | +0.19 | [-0.17; +0.55] |
| val | transformer − lgbm | +1.70 | [+0.91; +2.50] |
| test | ensemble − lgbm | +1.03 | [+0.55; +1.50] |
| test | ensemble − transformer | +0.28 | [-0.01; +0.56] |
| test | transformer − lgbm | +0.75 | [+0.14; +1.34] |

## Ограничения

- 2024–2025 — ретроспективный тест, уже использовавшийся в проекте; это не новый независимый holdout.
- Архивная оценка использует прокси задержки публикации Kp (1 ч), а не оперативные vintage-снимки.
- StormTransformer/tiered transformer не используют внешние предобученные веса; обучаются только на train 2014–2022.
- Kp≥7 — редкий класс; доверительные интервалы по нему широкие, выводы по G3+ следует проверять на большем числе событий.
- Модель намеренно смещает вероятностную массу и веса в сторону бурь; это может ухудшать MAE на спокойных участках.
- При truth-зависимом допуске байесовское правило редко выбирает штормовые точечные значения из-за малой априорной вероятности бурь, поэтому tier accuracy на Kp≥6 остаётся низкой даже при ненулевом event recall G1+; точечные и событийные метрики следует читать вместе.
- Температуры и веса смеси выбраны на validation 2023, поэтому validation-метрики немного оптимистичны; тест не участвовал в выборе.
