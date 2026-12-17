# Tiered 3-hour Kp model — отчёт

## Постановка

Цель — Kp 3-часового бина, содержащего `issue_time + 3 ч`. Порог допустимой ошибки зависит от истинного Kp:

| Истинный Kp | Допуск |
|---|---:|
| 0–4 | ±1.0 |
| 4–6 | ±0.7 |
| 6–9 | ±0.5 |

Основная метрика — **tier accuracy** (доля попаданий в допуск своего тарифа). Точечное решение — точное байесовское правило `argmax_a P(|a - Kp| <= tol(Kp))`; порог берётся по истинному Kp, а не по кандидату. Дополнительно считаются `tier_weighted_mae = mean(|ошибка| / tol(Kp))`, MAE, CRPS и метрики G1+/G3+.

Данные: train 2014–2022, validation 2023, retrospective test 2024–2025. Веса, температуры, blend и early stopping используют только validation 2023. Тест не участвует в выборе.

## Обучение

- **LightGBM (boosting + bagging):** GBDT, 28 классов, до 320 раундов, `feature_fraction=0.8`, `bagging_fraction=0.8`, 3 seed-бэггинг-моделей; веса тарифов (active=1.8, storm=3.5, severe=5.0). Сравнены Boosted-варианты: `tier` и `weighted` (`tier` — кастомная tier-mass + excess-ошибка; `weighted` — мультикласс с весами тарифов). Лучший одиночный по validation — **weighted**; итоговый LGBM bag — валидационно взвешенная смесь кандидатов (веса подобраны совместно с transformer в финальной смеси): `tier`=0.56, `weighted`=0.44.
- **TieredTransformer:** causal transformer над 72-часовым окном, learnable forecast token поверх контекста, attention-pooling, головы: 28-классовое распределение Kp, точечная голова и 3 вспомогательных G1/G2/G3 event-головы. Loss: NLL + tier-mass + excess-расстояние, CRPS, smooth-L1 + явный штраф за ошибку вне допуска, асимметричный штраф за недооценку бурь (truth ≥ 5) и event BCE. Обучение по эпохам (batch=64, lr=0.0002, dropout=0.15), AdamW + cosine, early stopping по validation tier accuracy; 3 seed-бэггинг-моделей.
- Эпохи/лучшие чекпоинты: seed 42: best_epoch=4, val_tier=82.0%; seed 142: best_epoch=2, val_tier=81.8%; seed 242: best_epoch=3, val_tier=82.0%.
- Сопоставлено строк: validation 8604, test 17449; температуры: lgbm_tier=0.958, lgbm_weighted=0.569, transformer=0.917; веса смеси: lgbm_tier=0.25, lgbm_weighted=0.20, transformer=0.55.

## Результаты

| Split | Модель | Tier acc | Weighted MAE | ±0.5 | MAE | CRPS | G1+ recall | G3+ recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| val | lgbm_bag | 81.9% | 0.782 | 42.6% | 0.714 | 0.502 | 3.3% | 0.0% |
| val | transformer_bag | 82.5% | 0.772 | 43.1% | 0.707 | 0.495 | 12.1% | 0.0% |
| val | tiered_ensemble | 82.7% | 0.772 | 42.9% | 0.705 | 0.491 | 7.9% | 0.0% |
| test | lgbm_bag | 82.3% | 0.795 | 44.9% | 0.702 | 0.492 | 6.5% | 8.9% |
| test | transformer_bag | 82.5% | 0.785 | 44.5% | 0.695 | 0.488 | 12.8% | 0.0% |
| test | tiered_ensemble | 83.1% | 0.781 | 45.1% | 0.690 | 0.483 | 6.9% | 2.2% |

## Диагностика бурь (test, 2024–2025)

| Модель | Kp≥6: n / tier acc / bias / under-rate | Kp≥7: n / tier acc / bias / under-rate |
|---|---|---|
| lgbm_bag | 296 / 0.7% / -2.73 / 98.6% | 135 / 1.5% / -3.37 / 98.5% |
| transformer_bag | 296 / 2.4% / -2.54 / 97.6% | 135 / 0.0% / -3.14 / 100.0% |
| tiered_ensemble | 296 / 0.7% / -2.69 / 99.3% | 135 / 0.0% / -3.36 / 100.0% |

### По тарифам (test)

| Модель | quiet: tier acc / MAE | active: tier acc / MAE | storm: tier acc / MAE |
|---|---:|---:|---:|
| lgbm_bag | 87.3% / 0.626 | 54.7% / 0.994 | 0.7% / 2.745 |
| transformer_bag | 87.5% / 0.622 | 54.3% / 0.994 | 2.4% / 2.537 |
| tiered_ensemble | 88.2% / 0.616 | 55.6% / 0.975 | 0.7% / 2.691 |

## Сравнение LGBM-кандидатов (validation 2023, только выбор)

| Objective | Tier acc | Weighted MAE | ±0.5 | MAE | Kp≥6 tier acc |
|---|---:|---:|---:|---:|---:|
| tier | 81.9% | 0.780 | 42.2% | 0.717 | 4.8% |
| weighted | 82.1% | 0.790 | 42.6% | 0.715 | 1.2% |

Лучший одиночный по validation: **weighted**. Итоговый LGBM bag смешивает кандидатов с весами (подобраны совместно с transformer в финальной смеси): `tier`=0.56, `weighted`=0.44.

## Парный day-block bootstrap (разница tier accuracy, п.п.)

| Split | Сравнение | Δ, п.п. | 95% CI |
|---|---|---:|---|
| val | ensemble − lgbm | +0.79 | [+0.23; +1.38] |
| val | ensemble − transformer | +0.28 | [-0.16; +0.78] |
| val | transformer − lgbm | +0.51 | [-0.41; +1.38] |
| test | ensemble − lgbm | +0.83 | [+0.44; +1.22] |
| test | ensemble − transformer | +0.65 | [+0.31; +1.00] |
| test | transformer − lgbm | +0.18 | [-0.39; +0.75] |

## Ограничения

- 2024–2025 — ретроспективный тест, уже использовавшийся в проекте; это не новый независимый holdout.
- Архивная оценка использует прокси задержки публикации Kp (1 ч), а не оперативные vintage-снимки.
- StormTransformer/tiered transformer не используют внешние предобученные веса; обучаются только на train 2014–2022.
- Kp≥7 — редкий класс; доверительные интервалы по нему широкие, выводы по G3+ следует проверять на большем числе событий.
- Модель намеренно смещает вероятностную массу и веса в сторону бурь; это может ухудшать MAE на спокойных участках.
- При truth-зависимом допуске байесовское правило редко выбирает штормовые точечные значения из-за малой априорной вероятности бурь, поэтому tier accuracy на Kp≥6 остаётся низкой даже при ненулевом event recall G1+; точечные и событийные метрики следует читать вместе.
- Температуры и веса смеси выбраны на validation 2023, поэтому validation-метрики немного оптимистичны; тест не участвовал в выборе.
