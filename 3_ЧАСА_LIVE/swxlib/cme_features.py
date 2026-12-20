"""CME-признаки из DONKI CMEAnalysis для длинных горизонтов Kp-прогноза.

Мотивация: на горизонтах 6-24 ч солнечный ветер в L1 не содержит информации
о ещё летящих CME (п. 10.10 RESULTS.md). DONKI CMEAnalysis даёт по каждому
выбросу время, скорость, направление и (через ENLIL) оценку времени прихода
к Земле — это реальный источник упреждения на 1-3 суток.

Признаки (все строятся только по прошлой информации на момент t,
т.е. без утечки: CME учитывается с момента time21_5):
  cme_n72        — число CME за последние 72 ч;
  cme_vmax72     — макс. скорость CME за 72 ч (км/с, 0 если нет);
  cme_ed_score72 — макс. "направленность на Землю" за 72 ч:
                   score = speed * angular_factor, где angular_factor=1 для
                   halo (halfAngle>=60), иначе cos(offset) с обрезкой;
  cme_in24       — число ожидаемых приходов CME в ближайшие 24 ч
                   (по оценке времени прихода, см. transit);
  cme_in48       — то же в ближайшие 48 ч;
  cme_arr_vmax   — макс. скорость среди ожидаемых в 48 ч (0 если нет).

Время прихода: при наличии enlilList берём estimatedShockArrivalTime
(модельная оценка ENLIL); иначе простой транзит от 21.5 Rs до L1 со скоростью
CME (без торможения — грубо, но нейтрально).

Оговорка про задержку: DONKI анализы появляются с лагом часы-сутки; для
бэктеста принимаем time21_5 как момент доступности — оптимистично, но
единообразно; это оговорено в отчёте.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

# Пороги "направленности" (см. config: EARTH_DIRECTED_LON_PAD, HALO_HALF_ANGLE)
AU_KM = 1.496e8
RS_KM = 6.957e5
START_R_KM = 21.5 * RS_KM          # точка time21_5
L1_DIST_KM = AU_KM - 1.5e6         # до L1 от Солнца


def _parse_time(s: str | None) -> pd.Timestamp | None:
    if not s:
        return None
    try:
        return pd.Timestamp(s).tz_convert("UTC").tz_localize(None)
    except Exception:
        return None


def _num(v) -> float | None:
    try:
        return float(str(v).strip())
    except Exception:
        return None


def _load_cdaw_table(data_dir: str = "data") -> pd.DataFrame:
    """Каталог CDAW LASCO (univYYYY_MM.html) -> таблица событий.

    Координат источника нет (плоскость неба), поэтому направленность —
    по угловой ширине: AW>=360 (full halo) -> 0.75 (фронт/тыл не различим,
    но именно halo дают G3+); 120<=AW<360 -> 0.4; AW<120 -> 0.05.
    Скорость: 2nd-order at 20 Rs, иначе линейная. Приход — транзит от 20 Rs
    только для halo (AW>=120).
    """
    root = Path(data_dir) / "cdaw"
    rows = []
    for f in sorted(root.glob("univ*.html")):
        try:
            t = pd.read_html(str(f))[0]
        except Exception:
            continue
        cols = list(t.columns)
        try:
            c_date = [c for c in cols if "Date Time" in str(c)][0]
            c_time = [c for c in cols if "Date Time" in str(c)][1]
            c_aw = [c for c in cols if "Angular Width" in str(c)][0]
            c_v1 = [c for c in cols if "Linear Speed" in str(c)][0]
            c_v20 = [c for c in cols if "20 Rs" in str(c)][0]
        except IndexError:
            continue
        for _, r in t.iterrows():
            try:
                ts = pd.Timestamp(f"{r[c_date]} {r[c_time]}")
            except Exception:
                continue
            aw = _num(r[c_aw])
            if aw is None:
                aw = 360.0 if "halo" in str(r[c_aw]).lower() else 0.0
            spd = _num(r[c_v20]) or _num(r[c_v1])
            if spd is None or aw <= 0:
                continue
            if aw >= 360:
                ang = 0.75
            elif aw >= 120:
                ang = 0.4
            else:
                ang = 0.05
            arr = None
            if aw >= 120:
                transit_h = (L1_DIST_KM - 20 * RS_KM) / max(spd, 50.0) / 3600.0
                arr = ts + pd.Timedelta(hours=transit_h)
            else:
                arr = ts + pd.Timedelta(hours=1e6)  # далёкое будущее = не учитывается
            rows.append({
                "t_launch": ts, "speed": float(spd), "lon": 0.0, "lat": 0.0,
                "half_angle": aw / 2.0, "ang_factor": ang, "t_arrival": arr,
                "ed_score": float(spd) * ang,
            })
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def load_cme_table(data_dir: str = "data") -> pd.DataFrame:
    """Каталог CME -> таблица событий.

    Основной источник — CDAW LASCO (data/cdaw). Частичный DONKI
    (data/donki) НЕ смешиваем: одни и те же события дублировались бы
    с другим таймингом/скоростью. DONKI-разбор сохранён ниже на случай
    появления полного архива (персональный ключ api.nasa.gov).
    """
    df = _load_cdaw_table(data_dir)
    if df.empty:
        return df
    df = (df.drop_duplicates(subset=["t_launch", "speed"])
            .sort_values("t_launch").reset_index(drop=True))
    return df


def cme_features_at(times: pd.DatetimeIndex, data_dir: str = "data") -> pd.DataFrame:
    """Матрица признаков для произвольного часового индекса (без утечки)."""
    cme = load_cme_table(data_dir)
    n = len(times)
    cols = ["cme_n72", "cme_vmax72", "cme_ed72", "cme_in24", "cme_in48", "cme_arr_vmax"]
    if cme.empty:
        return pd.DataFrame(np.zeros((n, len(cols)), dtype=np.float32), index=times, columns=cols)

    launch = cme["t_launch"].to_numpy()
    arr = cme["t_arrival"].to_numpy()
    spd = cme["speed"].to_numpy()
    ed = cme["ed_score"].to_numpy()

    out = np.zeros((n, len(cols)), dtype=np.float32)
    t64 = times.to_numpy()
    H = np.timedelta64(1, "h")
    for i, t in enumerate(t64):
        # запущенные за последние 72 ч (t-72h, t]
        m = (launch > t - 72 * H) & (launch <= t)
        if m.any():
            out[i, 0] = m.sum()
            out[i, 1] = spd[m].max()
            out[i, 2] = ed[m].max()
        # ожидаемые приходы: уже запущены (launch<=t), направлены на Землю
        # (ang_factor >= 0.2) и придут в (t, t+24/48h]
        m2 = (launch <= t) & (arr > t) & (arr <= t + 48 * H) & (ed >= 0.2 * spd)
        if m2.any():
            m24 = m2 & (arr <= t + 24 * H)
            out[i, 3] = m24.sum()
            out[i, 4] = m2.sum()
            out[i, 5] = spd[m2].max()
    return pd.DataFrame(out, index=times, columns=cols)
