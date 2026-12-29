import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=ROOT / ".env", override=False)
except ImportError:
    pass

PROJECT_ID = os.getenv("PROJECT_ID")
RISK_DATASET = "risk_assessment"
REGIONS_DATASET = "google_earth"
REGIONS_TABLE = "regions_info"
INGESTION_DATASET = "daily_ingestion"

HAZARDS = ("flood", "fire", "drought", "landslide")

CACHE_TTL_SEC = int(os.getenv("RISK_MONITOR_CACHE_TTL", "300"))

# One hue per hazard, checked for colour-blind separation; severity is size, meter length or opacity
HAZARD_HEX = {
    "flood": "#257de0",
    "fire": "#ec4647",
    "drought": "#f2a600",
    "landslide": "#4a3aa7",
}
CALM_HEX = "#9aa1ab"

RISK_LABELS = {0: "None", 1: "Low", 2: "Medium", 3: "High"}
ELEVATED = 2

COUNTRY_LABELS = {"USA": "United States", "Moçambique": "Mozambique"}

LOCAL_TEXTS_DIR = ROOT / "risk_monitor" / "data"
VALIDATION_RESULTS = ROOT / "models" / "validation_results_v1_3.json"
REPO_URL = "https://github.com/piotr-malek/disaster-predictor"
