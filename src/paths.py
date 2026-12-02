"""Filesystem locations shared by the project scripts."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
AIR_QUALITY_RAW_DIR = RAW_DATA_DIR / "air_quality"
WEATHER_RAW_DIR = RAW_DATA_DIR / "weather"

RESULTS_DIR = PROJECT_ROOT / "results"
DATA_AUDIT_RESULTS_DIR = RESULTS_DIR / "data_audit"
