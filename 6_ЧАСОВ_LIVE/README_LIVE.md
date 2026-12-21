# LIVE — Прогноз на 6 часов

Оперативный пакет `6_ЧАСОВ_LIVE` с заново обученной моделью
`tiered_6h_live_v2` на live-совместимом контракте данных. Это не копия
замороженного `FINISH_ПРОГНОЗ_НА_6_ЧАСОВ`: веса, скалеры, калибраторы и
пороги обучены с нуля в этом пакете, а входные данные приведены к тем же
источникам, которые доступны в реальном времени (NOAA RTSW +
propagated-solar-wind backfill, Kyoto Dst, GFZ Kp/SN/F10.7).

## Что это за модель

- **Задача:** распределение Kp (28 классов: `0, 1/3, 2/3, …, 9`) для
  3-часового target-бина `floor(issue_time + 6h, 3h)` (UTC), горизонт 6 ч.
- **Вход (303 признака на полном контракте):** причинные признаки из
  live-контракта: солнечный ветер и IMF (`speed`, `density`, `bt`, `by_gsm`,
  `bz_gsm`), `dst`, завершённый Kp с задержкой публикации, задержанные на
  2 суток дневные SN/F10.7, issue-phase one-hot и UTC-гармоники, а также
  расширенные причинные rolling-средние/экстремумы (3–48 ч), EWM, аномалии,
  тренды/проекции и счётчики Kp-событий за 24/48 ч.
- **Задержка/причинность:** `observation_lag_hours=1`,
  `kp_publication_delay_hours=1`, target `raw['kp'].shift(-6)`. Наблюдения
  на выпуск `t` доступны только по `t − 1 ч`.
- **Архитектура:** базовый ансамбль LightGBM (`tier` и `weighted`, 3 seed:
  42, 142, 242) + causal transformer `TieredTransformer` (контекст 72 ч,
  3 seed); температуры и веса базовой смеси выбраны только на validation
  2023. Поверх базовой PMF — бинарные storm-специалисты LightGBM
  `P(Kp ≥ 5/6/7/8)` (3 seed на порог), validation-only логит-стек хвостов и
  tail-constrained реконструкция PMF (форма массы внутри Kp-диапазонов
  сохраняется, пересчитываются хвосты); итоговая PMF — смесь с `alpha`,
  выбранным на validation с CRPS-slack.
- **Обучение:** train 1995–2022, validation 2023, ретроспективный test
  2024–2025. Test не использовался для выбора весов, температур, порогов,
  `alpha`, early stopping и признаков.
- **Калибровка/пороги формальной оценки:** Platt-калибратор и пороги
  алертов `0.1/0.2 FP/day` обучаются только на validation 2023 и
  переносятся на test без изменений.

## Состав пакета

| Путь | Назначение |
|---|---|
| `model/` | Свежие веса LGBM/transformer и event-LGBM, `event_training.json`, `config.json`, `feature_order.json`, `data_contract.json`, `ensemble_predictions.npz`, `training_history.json`, `metrics.json` |
| `data/omni/` | OMNI2 hourly 1995–2025 (солнечный ветер, IMF, Dst; `omni2_2026.dat` — только для live-хвоста) |
| `data/gfz/Kp_ap_Ap_SN_F107_since_1932.txt` | GFZ Kp/SN/F10.7 — единый источник Kp-таргета и дневных индексов в обучении и live |
| `swxlib/live6h.py` | Live-контракт: парсер GFZ, сборка причинного фрейма, refresh/state, проверки свежести и fail-closed |
| `scripts/experiment_live_6h.py` | Воспроизводимое переобучение live-модели (пишет в `model/`) |
| `scripts/predict.py` | Replay/инференс из сохранённых весов и сверка с `ensemble_predictions.npz` |
| `scripts/live_refresh.py` | Обновление `state/live/` из публичных NOAA/Kyoto/GFZ feed |
| `scripts/live_predict.py` | Оперативный инференс с `status=ok/stale`, fail-closed по умолчанию, `--mode replay` для архива |
| `scripts/evaluate_model.py` | Формальная оценка по `TASK_SPEC_LIVE.md` |
| `scripts/verify_package.py` | Самопроверка SHA256, весов, формальной оценки, причинности, replay-паритета и fail-closed |
| `scripts/plot_kp_predictions.py`, `scripts/plot_kp_interactive.py` | PNG-графики и автономный HTML-дашборд |
| `plots/`, `evaluation/`, `outputs/` | Готовые графики, метрики и отчёты запусков |
| `state/` | Изменяемое live-состояние (накопления RTSW/Dst/Kp, последние снимки); вне `SHA256SUMS.txt` |
| `TASK_SPEC_LIVE.md`, `MODEL_CARD.md`, `DATA.md`, `docs/LIVE_CAUSALITY.md` | Спецификация, карточка модели, описание данных и причинности |

## Быстрый старт

Все команды выполняются из корня папки `6_ЧАСОВ_LIVE` с Python из `.venv`
проекта. Сеть для replay/проверки не требуется.

```powershell
# 1. Полная самопроверка пакета (SHA256, веса, оценка, live-контракт)
python scripts\verify_package.py --device auto

# 2. Replay-инференс по архиву (val 2023 / test 2024-2025)
python scripts\predict.py --split all --device auto

# 3. Пересчёт формальной оценки TASK_SPEC_LIVE
python scripts\evaluate_model.py

# 4. Перерисовать графики и дашборд
python scripts\plot_kp_predictions.py
python scripts\plot_kp_interactive.py

# 5. Оперативное обновление feed и live-прогноз (fail-closed)
python scripts\live_refresh.py
python scripts\live_predict.py --mode live --refresh --out outputs\live_prediction.json

# 6. Replay live-скрипта на историческом archive tail
python scripts\live_predict.py --mode replay --as-of 2025-06-15T12:00:00Z --out outputs\live_replay_prediction.json
```

### Переобучение

```powershell
python scripts\experiment_live_6h.py --stage all --device auto --threads 10
```

По умолчанию пишет в `6_ЧАСОВ_LIVE/model/` (не в замороженные пакеты
`FINISH_*`). Стадии доступны по отдельности: `--stage lgbm`,
`--stage transformer`, `--stage events`, `--stage assemble`.

## Оперативный LIVE-режим и fail-closed

`live_predict.py` строит каузальный часовой фрейм из хвоста архива,
накопленного `state/live/` и свежих RTSW/Kyoto/GFZ. Вероятность выдаётся
только если:

- есть ≥72 часов контекста;
- покрытие `speed`/`bz_gsm` на окне ≥ `min_wind_coverage=0.5`;
- возраст последнего ветра с учётом лага ≤ `max_wind_age_hours=6`;
- все критические каналы конечны в issue-строке;
- последний используемый сырой час (`issue_time − 1h`) полон;
- в режиме `live` последние wind/mag/dst пришли из NOAA RTSW / Kyoto, а не
  из архивного хвоста;
- последний завершённый Kp-бин не старше 12 ч с закрытия.

Иначе скрипт пишет JSON со `status="stale"`, `ok=false`, списком причин и
**без вероятностей**, завершаясь с кодом 2. Флаг `--allow-degraded` — только
для диагностики.

**Текущее состояние live-режима (2026-12-21T09:49Z):**
`outputs/live_prediction.json` имеет `status=ok`, `reasons=[]`,
`coverage_72h=1.0` (issue `2026-12-21T09:00:00Z`, target
`2026-12-21T15:00:00Z`, `E[Kp]=1.94`, `P(Kp≥5)=0.062`); `state/live/accum/`
содержит 7-дневный propagated-solar-wind backfill по `time_tag`
(10068/10069 минутных строк mag/wind с 2026-12-14T09:28Z). Последний
закрытый Kp-бин (`06:00–09:00 UTC`) заполнен NOAA preliminary
(`kp_source=NOAA_SWPC_preliminary_Kp`, `age_hours_since_close=0.0`).
Исторический replay `outputs/live_replay_prediction.json` также
`status=ok`. Если критический feed (RTSW, propagated, Kyoto Dst, GFZ)
недоступен/устарел, покрытие ниже 0.5 или Kp старше 12 ч, `live_predict.py`
обязан вернуть `status="stale"` без вероятности (fail-closed); синтетическое
заполнение и forward-fill запрещены. Подробности и таблица источников — в
`docs/LIVE_CAUSALITY.md` и `DATA.md`.

## Формальные результаты (TASK_SPEC_LIVE) — v2

Оценка по natural-distribution validation 2023 и ретроспективному test
2024–2025; target-bin дедупликация по **максимальному score** среди
почасовых строк, относящихся к одному 3-часовому бину. Калибровка Platt и
пороги алертов обучены только на validation 2023 и перенесены на test без
изменений. Для v2 в `P(Kp≥5)` используется PMF после storm-специалистов и
tail-реконструкции (`alpha` выбран на validation).

| Метрика | Validation 2023 | Test 2024–2025 (retrospective) |
|---|---:|---:|
| Target-бинов / позитивов G1+ | 2875 / 80 | 5824 / 253 |
| G1+ AP | 0.3327 | 0.4743 |
| G1+ AUC | 0.9011 | 0.9112 |
| G1+ Brier | 0.0225 | 0.0301 |
| G1+ BSS | 0.1677 | 0.2756 |
| Alert cap 0.1 FP/day: порог | 0.245 | 0.245 (fixed) |
| Alert precision / recall | 0.400 / 0.300 | 0.469 / 0.470 |
| Alert FP/day | 0.099 | 0.185 |
| Episode recall | 11/41 = 0.268 | 42/103 = 0.408 |
| Alert cap 0.2 FP/day: порог | 0.174 | 0.174 (fixed) |
| Alert precision / recall | 0.360 / 0.400 | 0.393 / 0.585 |
| Alert FP/day | 0.157 | 0.313 |
| Episode recall | 15/41 = 0.366 | 55/103 = 0.534 |

Severity-хвосты (формальный target-bin протокол, калибровка на validation):

| Уровень | Позитивов val / test | Val AP / BSS | Test AP / BSS |
|---|---:|---:|---:|
| G2+ (Kp >= 6) | 28 / 99 | 0.2615 / 0.1546 | 0.3877 / 0.2249 |
| G3+ (Kp >= 7) | 8 / 45 | 0.1896 / 0.0886 | 0.4558 / 0.2928 |
| G4+ (Kp >= 8) | 3 / 16 | 0.0864 / -0.1926 | 0.3145 / 0.0020 |

G3+ и G4+ имеют менее 10 положительных validation-бинов и помечены в JSON
как `insufficient_validation_sample=true`; это диагностические, а не
надёжные оценки.

Bootstrap 95% CI на test для G1+ AP: [0.350, 0.575]; AUC [0.877, 0.936];
Brier [0.023, 0.041]; BSS [0.186, 0.347]; alert precision
[0.360, 0.569]; alert recall [0.370, 0.552];
FP/day [0.111, 0.201]; episode recall
[0.306, 0.505].

Точечные метрики ансамбля (PMF tier-point): validation 2023 — tier accuracy
**0.7836**, tier-weighted MAE **0.8884**,
Kp MAE **0.7969**, Kp accuracy ±0.5 **0.3940**;
ретроспективный test 2024–2025 — tier accuracy **0.7894**,
tier-weighted MAE **0.8797**, Kp MAE **0.7679**,
Kp accuracy ±0.5 **0.4182** (см. `model/metrics.json`).

Относительно v1 (ветка до storm-специалистов и tail-реконструкции) v2
улучшает вероятностный/событийный прогноз на validation и test: G1+ AP
0.3173 → 0.3327 (val) и 0.4472 → 0.4743 (test), BSS 0.1528 → 0.1677 и
0.2498 → 0.2756, event recall при cap 0.1 на test 0.443 → 0.470 и episode
recall 0.370 → 0.408; CRPS ансамбля 1.017 → 0.585 (val) и
0.974 → 0.574 (test). Точечная tier-accuracy на validation немного снизилась
(0.7861 → 0.7836), тогда как на test выросла (0.7875 → 0.7894), а Kp MAE и
tier-weighted MAE на test улучшились.

## Визуализация: без сдвигов, display-only резкость явно помечена

В `plots/` и HTML-дашборде нет display-only «пикового сценария» или сдвига
кривой по времени. По оси X откладывается **начало `target_bin` (UTC)**;
на один 3-часовой target-бин показывается одна точка. Статические PNG по
умолчанию используют последнюю issue-строку бина (`latest_issue`), при
необходимости доступен формальный режим `max_score`. Интерактивный HTML
показывает вкладки Validation 2023 / Test 2024–2025 / Scatter с hover
(issue_time, cutoff, target_bin): E[Kp] (`gamma=1`), tier-point, 80%-й
интервал PMF, Platt-калиброванную на validation вероятность `P(Kp≥5)` на
latest issue и формальное алерт-правило (максимум `P(Kp≥5)` по hourly
выпускам target-бина, порог validation, кап 0.1 FP/day). В нижней панели
оранжевым пунктиром показан max-score ряд, красными треугольниками —
срабатывания алерта.

В HTML есть явно помеченный **display-only** ползунок «Резкость PMF γ»
(1–12, по умолчанию 1.0 = исходный PMF): он применяет `PMF^γ` только к
отображаемой кривой E[Kp] и к подписи display-MAE, но не меняет PMF,
вероятности, алерты, пороги и формальные метрики. Это визуальное
обострение формы распределения, а не коррекция прогноза: при `γ>1` оно
концентрирует массу около моды PMF и может как повышать, так и понижать
отображаемый E[Kp]. В `plots/plot_metrics.json` фиксируются метаданные и
MAE исходных (γ=1) кривых.

## Честные ограничения

- Test 2024–2025 — ретроспективная оценка, уже использовавшаяся в проекте;
  это не новый независимый holdout.
- Задержка публикации Kp моделируется прокси 1 ч; архив не revision-aware.
- Причинный горизонт 6 ч не видит солнечный ветер внутри целевого бина:
  последний причинный выпуск для target-бина `T` (`T−4h`) использует
  наблюдения только до `T−5h`, поэтому резкий приход L1-возмущения в
  `T−3..T−1h` физически не виден. v2 улучшает реакцию за счёт расширенных
  причинных признаков, storm-специалистов и tail-калибровки, но не может
  нарушить этот cutoff; диагностика тайминга показывает умеренный рост
  корреляции на нулевом лаге и вероятности в onset-бине при сохранении
  лучшего кросс-корреляционного лага −6 ч (см. `MODEL_CARD.md`).
- Live RTSW/propagated индексируется по L1-метке `time_tag`, тогда как OMNI2
  в обучении приведён ко времени у носа Земли (~45 мин); это известное
  ограничение контракта, не нарушающее причинность (`index < issue_time`).
- G3+/G4+ — редкие классы с широкими доверительными интервалами;
  помечаются `insufficient_validation_sample=true` при малом числе
  validation-позитивов.
- Live-контракт зависит от публичных NOAA/Kyoto/GFZ feed; при задержках,
  пропусках или недостаточном покрытии RTSW модель обязана вернуть
  `stale`, а не «дорисовывать» историю.

## Проверка и целостность

`scripts/verify_package.py` проверяет:

1. SHA256 файлов из `SHA256SUMS.txt` (без `state/`);
2. наличие ключевых артефактов, скриптов и документации, включая все
   event-бустеры (`event_lgbm/ge5..ge8`) и наличие tail-реконструкции в
   `training_history.json` (schema `tiered_6h_live_v2`);
3. пересчёт PMF validation 2023 и test 2024–2025 из сохранённых весов
   (LGBM + transformer + event-специалисты + tail-стек) и сравнение с
   `model/ensemble_predictions.npz`;
4. детерминированный пересчёт формальной оценки и сравнение с
   `evaluation/candidate_metrics.json`;
5. причинность признаков (усечение будущего не меняет issue-строку),
   replay-паритет `build_live_frame(use_live=False)` с `prepare_live_data`
   и fail-closed live-режима при пустом `state/`.

Отчёт сохраняется в `outputs/verify_report.json`; при любом провале скрипт
завершается ненулевым кодом.
