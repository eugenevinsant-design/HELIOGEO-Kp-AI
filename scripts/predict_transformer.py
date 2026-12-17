"""Скрипт для прогнозирования StormTransformer."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from swx_transformer.predict import main

if __name__ == "__main__":
    main()
