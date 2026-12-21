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

- **LightGBM (boosting + bagging):** GBDT, 28 классов, до 320 раундов, `feature_fraction=0.8`, `bagging_fraction=0.8`, 3 seed-бэггинг-моделей; веса тарифов (active=1.8, storm=3.5, severe=5.0). Сравнены Boosted-варианты: `tier` и `weighted` (`tier` — кастомная tier-mass + excess-ошибка; `weighted` — мультикласс с весами тарифов). Лучший одиночный по validation — **weighted**; итоговый LGBM bag — валидационно взвешенная смесь кандидатов (веса подобраны совместно с transformer в финальной смеси): `tier`=1.00, `weighted`=0.00.
- **TieredTransformer:** causal transformer над 72-часовым окном, learnable forecast token поверх контекста, attention-pooling, головы: 28-классовое распределение Kp, точечная голова и 3 вспомогательных G1/G2/G3 event-головы. Loss: NLL + tier-mass + excess-расстояние, CRPS, smooth-L1 + явный штраф за ошибку вне допуска, асимметричный штраф за недооценку бурь (truth ≥ 5) и event BCE. Обучение по эпохам (batch=64, lr=0.0002, dropout=0.3), AdamW + cosine, early stopping по validation tier accuracy; 3 seed-бэггинг-моделей.
- Эпохи/лучшие чекпоинты: seed 42: best_epoch=3, val_tier=77.5%; seed 142: best_epoch=5, val_tier=77.5%; seed 242: best_epoch=2, val_tier=77.7%.
- Сопоставлено строк: validation 8601, test 17446; температуры: lgbm_tier=1.000, lgbm_weighted=3.830, transformer=2.000; веса базовой смеси: lgbm_tier=0.05, lgbm_weighted=0.00, transformer=0.95.
- **Storm-специалисты (v2):** бинарные LightGBM-бэгги (4 порога × 3 seed) с pos_weight из конфига; early stopping только на validation 2023. Kp≥5: val pos=239, row AP=0.2868, row AUC=0.9000; Kp≥6: val pos=83, row AP=0.2480, row AUC=0.9258; Kp≥7: val pos=24, row AP=0.1903, row AUC=0.9655; Kp≥8: val pos=9, row AP=0.1125, row AUC=0.9038.
- **Tail-реконструкция PMF (v2):** validation-only логит-стек `P(Kp≥t)` из tail-вероятности базовой PMF и бинарного специалиста для каждого порога (5=logit_stack, 6=logit_stack, 7=logit_stack, 8=base_tail_fallback); затем массы внутри Kp-диапазонов сохраняют форму базовой PMF и пересчитываются под откалиброванные хвосты; итоговая PMF — смесь с validation-выбранным `alpha=0.50` (val target-bin AP=0.3327, CRPS=0.5851).

## Результаты

| Split | Модель | Tier acc | Weighted MAE | ±0.5 | MAE | CRPS | G1+ recall | G3+ recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| val | lgbm_bag | 76.8% | 0.934 | 38.9% | 0.829 | 1.382 | 0.0% | 0.0% |
| val | transformer_bag | 78.3% | 0.889 | 39.5% | 0.797 | 0.615 | 0.0% | 0.0% |
| val | tiered_ensemble | 78.4% | 0.888 | 39.4% | 0.797 | 0.585 | 0.0% | 0.0% |
| test | lgbm_bag | 75.8% | 1.003 | 39.2% | 0.849 | 1.303 | 0.0% | 0.0% |
| test | transformer_bag | 78.8% | 0.881 | 41.9% | 0.770 | 0.604 | 2.1% | 0.0% |
| test | tiered_ensemble | 78.9% | 0.880 | 41.8% | 0.768 | 0.574 | 1.6% | 8.1% |

## Диагностика бурь (test, 2024–2025)

| Модель | Kp≥6: n / tier acc / bias / under-rate | Kp≥7: n / tier acc / bias / under-rate |
|---|---|---|
| lgbm_bag | 297 / 0.0% / -4.15 / 100.0% | 135 / 0.0% / -5.11 / 100.0% |
| transformer_bag | 297 / 0.0% / -3.12 / 100.0% | 135 / 0.0% / -3.69 / 100.0% |
| tiered_ensemble | 297 / 1.0% / -3.13 / 99.0% | 135 / 2.2% / -3.66 / 97.8% |

### По тарифам (test)

| Модель | quiet: tier acc / MAE | active: tier acc / MAE | storm: tier acc / MAE |
|---|---:|---:|---:|
| lgbm_bag | 85.1% / 0.668 | 13.3% / 1.787 | 0.0% / 4.155 |
| transformer_bag | 85.1% / 0.665 | 40.4% / 1.247 | 0.0% / 3.121 |
| tiered_ensemble | 85.3% / 0.662 | 40.2% / 1.251 | 1.0% / 3.136 |

## Сравнение LGBM-кандидатов (validation 2023, только выбор)

| Objective | Tier acc | Weighted MAE | ±0.5 | MAE | Kp≥6 tier acc |
|---|---:|---:|---:|---:|---:|
| tier | 76.8% | 0.934 | 38.9% | 0.829 | 0.0% |
| weighted | 77.1% | 0.897 | 38.7% | 0.814 | 1.2% |

Лучший одиночный по validation: **weighted**. Итоговый LGBM bag смешивает кандидатов с весами (подобраны совместно с transformer в финальной смеси): `tier`=1.00, `weighted`=0.00.

## Парный day-block bootstrap (разница tier accuracy, п.п.)

| Split | Сравнение | Δ, п.п. | 95% CI |
|---|---|---:|---|
| val | ensemble − lgbm | +1.58 | [+0.60; +2.58] |
| val | ensemble − transformer | +0.02 | [-0.15; +0.17] |
| val | transformer − lgbm | +1.56 | [+0.56; +2.57] |
| test | ensemble − lgbm | +3.14 | [+2.22; +4.00] |
| test | ensemble − transformer | +0.17 | [-0.01; +0.35] |
| test | transformer − lgbm | +2.97 | [+2.06; +3.85] |

## Ограничения

- 2024–2025 — ретроспективный тест, уже использовавшийся в проекте; это не новый независимый holdout.
- Архивная оценка использует прокси задержки публикации Kp (1 ч), а не оперативные vintage-снимки.
- StormTransformer/tiered transformer не используют внешние предобученные веса; обучаются только на train 1995–2022.
- Kp≥7 — редкий класс; доверительные интервалы по нему широкие, выводы по G3+ следует проверять на большем числе событий.
- Модель намеренно смещает вероятностную массу и веса в сторону бурь; это может ухудшать MAE на спокойных участках.
- При truth-зависимом допуске байесовское правило редко выбирает штормовые точечные значения из-за малой априорной вероятности бурь, поэтому tier accuracy на Kp≥6 остаётся низкой даже при ненулевом event recall G1+; точечные и событийные метрики следует читать вместе.
- Температуры и веса смеси выбраны на validation 2023, поэтому validation-метрики немного оптимистичны; тест не участвовал в выборе.
