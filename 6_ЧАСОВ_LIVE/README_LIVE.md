# LIVE — Прогноз на 6 часов

Оперативный пакет `6_ЧАСОВ_LIVE` с заново обученной моделью
`tiered_6h_live_v1` на live-совместимом контракте данных. Это не копия
замороженного `FINISH_ПРОГНОЗ_НА_6_ЧАСОВ`: веса, скалеры, калибраторы и
пороги обучены с нуля в этом пакете, а входные данные приведены к тем же
источникам, которые доступны в реальном времени (NOAA RTSW, Kyoto Dst,
GFZ Kp/SN/F10.7).

## Что это за модель

- **Задача:** распределение Kp (28 классов: `0, 1/3, 2/3, …, 9`) для
  3-часового target-бина `floor(issue_time + 6h, 3h)` (UTC), горизонт 6 ч.
- **Вход:** причинные признаки из live-контракта: солнечный ветер и IMF
  (`speed`, `density`, `bt`, `by_gsm`, `bz_gsm`), `dst`, завершённый Kp с
  задержкой публикации, задержанные на 2 суток дневные SN/F10.7, а также
  issue-phase one-hot (фаза часа выпуска в 3-часовом цикле) и UTC-гармоники.
- **Задержка/причинность:** `observation_lag_hours=1`,
  `kp_publication_delay_hours=1`, target `raw['kp'].shift(-6)`. Наблюдения
  на выпуск `t` доступны только по `t − 1 ч`.
- **Архитектура:** ансамбль LightGBM (`tier` и `weighted`, 3 seed:
  42, 142, 242) + causal transformer `TieredTransformer` (контекст 72 ч,
  3 seed), температуры и веса смеси выбраны только на validation 2023.
- **Обучение:** train 1995–2022, validation 2023, ретроспективный test
  2024–2025. Test не использовался для выбора весов, температур, порогов
  и признаков.
- **Калибровка/пороги формальной оценки:** Platt-калибратор и пороги
  алертов `0.1/0.2 FP/day` обучаются только на validation 2023 и
  переносятся на test без изменений.

## Состав пакета

| Путь | Назначение |
|---|---|
| `model/` | Свежие веса LGBM/transformer, `config.json`, `feature_order.json`, `data_contract.json`, `ensemble_predictions.npz`, `training_history.json`, `metrics.json` |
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

# 5. Оперативное обновление feed и live-прогноз
python scripts\live_refresh.py
python scripts\live_predict.py --as-of 2026-12-21T02:00:00Z

# 6. Replay live-скрипта на историческом archive tail
python scripts\live_predict.py --mode replay --as-of 2025-06-15T12:00:00Z --out outputs\live_replay_prediction.json
```

### Переобучение

```powershell
python scripts\experiment_live_6h.py --stage all --device auto --threads 10
```

По умолчанию пишет в `6_ЧАСОВ_LIVE/model/` (не в замороженные пакеты
`FINISH_*`). Стадии доступны по отдельности: `--stage lgbm`,
`--stage transformer`, `--stage assemble`.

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

**Текущее состояние live-режима:** `outputs/live_prediction.json` имеет
`status=stale` (причины: `context_wind_coverage_below_threshold, critical_features_missing, kp_stale`), а исторический replay
`outputs/live_replay_prediction.json` — `status=ok`. Публичный
NOAA RTSW endpoint отдаёт только ~24 ч минутных данных; для 72-часового окна
с покрытием ≥ 0.5 нужно накопить несколько суток в `state/live/accum/`.
После регулярного запуска `live_refresh.py` (например, ежечасно) live-режим
начнёт выдавать `ok`; до этого использовать его как оперативный источник
нельзя. Подробности и таблица источников — в `docs/LIVE_CAUSALITY.md`.

## Формальные результаты (TASK_SPEC_LIVE)

Оценка по natural-distribution validation 2023 и ретроспективному test
2024–2025; target-bin дедупликация по **максимальному score** среди
почасовых строк, относящихся к одному 3-часовому бину. Калибровка Platt и
пороги алертов обучены только на validation 2023 и перенесены на test без
изменений.

| Метрика | Validation 2023 | Test 2024–2025 (retrospective) |
|---|---:|---:|
| Target-бинов / позитивов G1+ | 2875 / 80 | 5824 / 253 |
| G1+ AP | 0.3173 | 0.4472 |
| G1+ AUC | 0.8861 | 0.9003 |
| G1+ Brier | 0.0229 | 0.0312 |
| G1+ BSS | 0.1528 | 0.2498 |
| Alert cap 0.1 FP/day: порог | 0.224 | 0.224 (fixed) |
| Alert precision / recall | 0.412 / 0.263 | 0.463 / 0.443 |
| Alert FP/day | 0.083 | 0.178 |
| Episode recall | 9/41 = 0.220 | 37/103 = 0.359 |
| Alert cap 0.2 FP/day: порог | 0.153 | 0.153 (fixed) |
| Alert precision / recall | 0.389 / 0.350 | 0.422 / 0.538 |
| Alert FP/day | 0.121 | 0.254 |
| Episode recall | 14/41 = 0.341 | 46/103 = 0.447 |

Severity-хвосты (формальный target-bin протокол, калибровка на validation):

| Уровень | Позитивов val / test | Val AP / BSS | Test AP / BSS |
|---|---:|---:|---:|
| G2+ (Kp >= 6) | 28 / 99 | 0.3015 / 0.1469 | 0.3717 / 0.2068 |
| G3+ (Kp >= 7) | 8 / 45 | 0.1869 / 0.0195 | 0.4248 / 0.0287 |
| G4+ (Kp >= 8) | 3 / 16 | 0.0728 / -6.2739 | 0.2290 / -2.2527 |

G3+ и G4+ имеют менее 10 положительных validation-бинов и помечены в JSON
как `insufficient_validation_sample=true`; это диагностические, а не
надёжные оценки.

Bootstrap 95% CI на test для G1+ AP: [0.322, 0.552]; AUC [0.864, 0.929];
Brier [0.024, 0.042]; BSS [0.158, 0.321]; alert precision
[0.345, 0.569]; alert recall [0.342, 0.529];
FP/day [0.104, 0.198]; episode recall
[0.272, 0.456].

Точечные метрики ансамбля (PMF tier-point): validation 2023 — tier accuracy
**0.7861**, tier-weighted MAE **0.8796**,
Kp MAE **0.7869**, Kp accuracy ±0.5 **0.4018**;
ретроспективный test 2024–2025 — tier accuracy **0.7875**,
tier-weighted MAE **0.9033**, Kp MAE **0.7830**,
Kp accuracy ±0.5 **0.4099** (см. `model/metrics.json`).

## Display-only визуализация

В `plots/` и HTML-дашборде используются display-only настройки. Статические
PNG показывают последнюю issue-строку target-бина; интерактивный HTML
показывает **все часовые выпуски с шагом 1 ч** (X = issue+6ч, час внутри
3-часового target-бина; наблюдаемый 3-часовой Kp повторён на трёх точках бина).
Резкость PMF `γ=5.0` по умолчанию в интерактивном дашборде (в статических
PNG — `γ=7.0`), «пиковый сценарий»
`clip(sharp_gamma + 1.5·σ_gamma, 0, 9)` и сдвиг сценария на 1 бин (3 ч)
влево. Это только отображение; оно не меняет PMF, вероятности, алерты,
пороги и формальные метрики. В `plots/plot_metrics.json` зафиксированы
метаданные и MAE отображаемых кривых.

## Честные ограничения

- Test 2024–2025 — ретроспективная оценка, уже использовавшаяся в проекте;
  это не новый независимый holdout.
- Задержка публикации Kp моделируется прокси 1 ч; архив не revision-aware.
- Причинный горизонт 6 ч не видит солнечный ветер внутри целевого бина,
  поэтому резкие пики систематически недооцениваются, возможен сдвиг на бин.
- G3+/G4+ — редкие классы с широкими доверительными интервалами;
  помечаются `insufficient_validation_sample=true` при малом числе
  validation-позитивов.
- Live-контракт зависит от публичных NOAA/Kyoto/GFZ feed; при задержках,
  пропусках или недостаточном накоплении RTSW модель обязана вернуть
  `stale`, а не «дорисовывать» историю.

## Проверка и целостность

`scripts/verify_package.py` проверяет:

1. SHA256 файлов из `SHA256SUMS.txt` (без `state/`);
2. наличие ключевых артефактов, скриптов и документации;
3. пересчёт PMF validation 2023 и test 2024–2025 из сохранённых весов и
   сравнение с `model/ensemble_predictions.npz`;
4. детерминированный пересчёт формальной оценки и сравнение с
   `evaluation/candidate_metrics.json`;
5. причинность признаков (усечение будущего не меняет issue-строку),
   replay-паритет `build_live_frame(use_live=False)` с `prepare_live_data`
   и fail-closed live-режима при пустом `state/`.

Отчёт сохраняется в `outputs/verify_report.json`; при любом провале скрипт
завершается ненулевым кодом.
