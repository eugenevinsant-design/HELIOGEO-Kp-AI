@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ========================================
echo  Kp-прогноз: загрузка данных и прогноз
echo ========================================
echo.

cd /d "%~dp0"

echo [1/4] Установка зависимостей...
py -3.13 -m pip install -q pandas numpy pyarrow scipy lightgbm chronos-forecasting torch 2>nul
echo.

echo [2/4] Сборка датасета и загрузка оперативных данных...
echo   Загрузка OMNI2 (архив 2014-2026)...
py -3.13 scripts\download.py --products omni --start 2014-01-01 --end 2026-12-31 --skip-existing 2>&1
echo.

echo   Обновление live-данных (NOAA RTSW)...
py -3.13 scripts\collect_live.py
echo.

echo [3/4] Загрузка модели Chronos-2 (первый запуск ~1 мин)...
echo.

echo [4/4] Запуск прогноза Kp на 3/6/10/24 часов...
py -3.13 scripts\forecast_now.py --json data\plots\forecast_output.json 2>&1

echo.
echo ========================================
echo  Готово! Результат: data\plots\forecast_output.json
echo ========================================
echo.
pause
