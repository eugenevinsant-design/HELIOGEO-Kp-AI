# MODEL CARD — LIVE «Прогноз на 6 часов»

## Идентификация

- **Пользовательское название:** LIVE — Прогноз на 6 часов.
- **Технический идентификатор:** `tiered_6h_live_v1`.
- **Тип:** заново обученный ансамбль вероятностных 28-классовых моделей Kp
  на 6-часовом горизонте (LightGBM `tier`/`weighted` + causal transformer).
- **Источник весов:** собственные веса этого пакета в `6_ЧАСОВ_LIVE/model/`,
  обученные с нуля на live-контракте; замороженные `FINISH_*` и
  `models/tiered_*` не используются.
- **Горизонт:** 6 часов; target-бин `floor(issue_time + 6h, 3h)` в UTC.
- **Выход:** PMF по сетке Kp `0, 1/3, 2/3, …, 9` (28 классов), из которой
  вычисляются ожидание, tier-point, квантили 10–90%, вероятности
  `P(Kp ≥ 5/6/7/8)`.

## Причинность и признаки

- **Live-контракт:** солнечный ветер/IMF/Dst — OMNI2 hourly в обучении и
  NOAA RTSW / Kyoto Dst в работе; Kp, SN, F10.7 — GFZ daily в обоих
  режимах. Подробности: `DATA.md`, `docs/LIVE_CAUSALITY.md`.
- `observation_lag_hours = 1`: признаки на issue-время `t` используют
  завершённые наблюдения только по `t − 1 ч`.
- `kp_publication_delay_hours = 1`: прокси задержки публикации Kp;
  незавершённый 3-часовой бин не используется.
- Target: `raw['kp'].shift(-6)`; будущие значения Kp и солнечного ветра в
  признаки не попадают.
- Контекст transformer: 72 часа.
- Причинное расширение фазы: one-hot `issue_phase_1h/2h/3h` (фаза часа
  выпуска внутри 3-часового цикла; для горизонта 6 ч — расстояния 4/5/6 ч
  до целевого бина) и UTC-гармоники (1 и 2 цикла в сутки).
- Скалер признаков обучается только на train 1995–2022; всего признаков:
  114.
- RTSW-агрегация live: среднее за UTC-час только при ≥30 валидных минутах;
  без forward-fill. Пропуск часа остаётся `NaN`.

## Обучение и выбор

- **Train:** 1995–2022 (244620 hourly-строк).
- **Validation:** 2023 (8601 строк) — только для early stopping,
  температур, весов смеси, Platt-калибровки, порогов и выбора objective.
- **Retrospective test:** 2024–2025 (17446 строк) — прочитан после
  фиксации выбора на validation; не использовался для выбора.
- **LightGBM:** multiclass 28 классов; кандидаты `tier` и `weighted`
  (веса тарифов: active 1.8, storm 3.5, severe 5.0), до 320 раундов,
  early stopping 30, 3 seed (42, 142, 242), `num_leaves=31`,
  `feature_fraction=0.8`, `bagging_fraction=0.8`, `lambda_l2=1.0`.
  Лучший по validation objective: `weighted`.
- **Transformer:** `TieredTransformer`, 72-часовое окно, d_model 128,
  8 голов, 3 слоя, dropout 0.3, input dropout 0.1,
  input noise 0.05, label smoothing 0.05; loss = NLL + tier-mass + excess + CRPS +
  smooth-L1/штраф вне допуска + асимметричный штраф за недооценку бурь +
  event BCE. 3 seed (42, 142, 242), 8 эпох, early stopping по
  validation tier accuracy (patience 3).
- **Смесь (выбрана только на validation 2023):**
  температуры `lgbm_tier=1.1892`, `lgbm_weighted=3.5125`, `transformer=4.0000`; веса `lgbm_tier=0.30`, `lgbm_weighted=0.05`, `transformer=0.65` (внутри LGBM bag: `lgbm_tier=0.8571`, `lgbm_weighted=0.1429`).
- **Tier-point:** байесовское правило
  `argmax_a P(|a − Kp| ≤ tol(Kp))` с допусками 1.0 / 0.7 / 0.5 для
  истинных Kp 0–4 / 4–6 / 6–9.
- **Валидационные точечные метрики ансамбля:**
  tier accuracy 0.7861, tier-weighted MAE 0.8796,
  Kp MAE 0.7869, Kp accuracy ±0.5 0.4018.

## Формальная оценка

Метод: `TASK_SPEC_LIVE.md` / `scripts/evaluate_model.py`; target-bin
дедупликация по максимуму score среди hourly-строк одного бина; natural
distribution; Platt-калибровка и пороги алертов только на validation 2023;
порог переносится на test без изменений; bootstrap по эпизодам (500 реплик,
seed 42).

| Метрика | Validation 2023 | Test 2024–2025 |
|---|---:|---:|
| Target-бинов / позитивов G1+ | 2875 / 80 | 5824 / 253 |
| G1+ AP | 0.3173 | 0.4472 |
| G1+ AUC | 0.8861 | 0.9003 |
| G1+ Brier | 0.0229 | 0.0312 |
| G1+ BSS | 0.1528 | 0.2498 |
| Cap 0.1 FP/day: threshold | 0.224 | 0.224 (fixed) |
| Cap 0.1 precision / recall | 0.412 / 0.263 | 0.463 / 0.443 |
| Cap 0.1 FP/day | 0.083 | 0.178 |
| Cap 0.1 episode recall | 9/41 (0.220) | 37/103 (0.359) |
| Cap 0.2 FP/day: threshold | 0.153 | 0.153 (fixed) |
| Cap 0.2 precision / recall | 0.389 / 0.350 | 0.422 / 0.538 |
| Cap 0.2 FP/day | 0.121 | 0.254 |
| Cap 0.2 episode recall | 14/41 (0.341) | 46/103 (0.447) |
| G2+ AP / BSS | 0.3015 / 0.1469 | 0.3717 / 0.2068 |
| G3+ AP / BSS (small sample) | 0.1869 / 0.0195 | 0.4248 / 0.0287 |
| G4+ AP / BSS (small sample) | 0.0728 / -6.2739 | 0.2290 / -2.2527 |

Позитивов G2+ / G3+ / G4+: validation 28 / 8 / 3, test 99 / 45 / 16;
G3+ и G4+ помечены `insufficient_validation_sample=true`.

Точечные метрики test 2024–2025: tier accuracy 0.7875, tier-weighted MAE
0.9033, Kp MAE 0.7830, Kp accuracy ±0.5 0.4099
(см. `model/metrics.json`).

Bootstrap 95% CI на test (G1+): AP [0.322, 0.552]; AUC [0.864, 0.929];
Brier [0.024, 0.042]; BSS [0.158, 0.321]; alert precision
[0.345, 0.569]; alert recall [0.342, 0.529];
FP/day [0.104, 0.198]; episode recall
[0.272, 0.456]. На validation интервалы шире из-за меньшего
числа событий.

## Display-only визуализация

В `plots/` и дашборде:

- статические PNG: последняя issue-строка на target-бин (`latest_issue`);
- интерактивный HTML: **шаг 1 ч** — показаны все три часовых выпуска
  каждого 3-часового target-бина (X = issue+6ч, час внутри бина), наблюдаемый
  3-часовой Kp повторён на трёх часовых точках;
- `γ=5.0` по умолчанию в интерактивном дашборде (`γ=7.0` — в статических
  PNG) для резкости `PMF^γ`; открывается вкладка Validation 2023;
- «пиковый сценарий»: `clip(sharp_gamma + 1.5·σ_gamma, 0, 9)`;
- опциональный сдвиг на 1 бин (3 ч) влево включён по умолчанию.

Это только отображение. Оно не меняет PMF, вероятности, алерты, пороги и
формальные метрики; сдвиг влево не причинный. В `plots/plot_metrics.json`
зафиксированы метаданные и MAE отображаемых кривых.

## Ограничения и риски

- Test ретроспективный, а не свежий независимый holdout.
- Задержка публикации Kp — прокси 1 ч, не реальные vintage-данные.
- Солнечный ветер внутри целевого 3-часового бина не наблюдаем; резкие
  пики систематически недооцениваются, возможен сдвиг на бин.
- G3+/G4+ — редкие классы; при малом числе validation-позитивов выводы
  низконадёжны и помечаются `insufficient_validation_sample=true`.
- Оперативный live-режим зависит от публичных NOAA/Kyoto/GFZ feed и
  накопления RTSW в `state/live/accum/`. При нехватке истории/свежести
  `live_predict.py` обязан вернуть `stale` без вероятности (fail-closed).
  Текущий live-статус пакета: `stale` (причины: `context_wind_coverage_below_threshold, critical_features_missing, kp_stale`);
  replay-статус: `ok`.

## Воспроизводимость

`scripts/predict.py` загружает веса из `model/`, строит live-совместимые
признаки из локальных `data/omni/` + `data/gfz/` и воспроизводит
`ensemble_predictions.npz`. `scripts/verify_package.py` проверяет
контрольные суммы, пересчёт PMF, формальную оценку, причинность,
replay-паритет и fail-closed live. Полное переобучение доступно через
`scripts/experiment_live_6h.py` и пишет в `model/`.
