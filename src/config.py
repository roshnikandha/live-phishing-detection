from pathlib import Path

# ==========================================
# PROJECT ROOT
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ==========================================
# DATA DIRECTORIES
# ==========================================

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
MASTER_DATA_DIR = DATA_DIR / "master"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"


# ==========================================
# PHISHTANK CONFIGURATION
# ==========================================

PHISHTANK_FEED_URL = (
    "https://raw.githubusercontent.com/"
    "ProKn1fe/phishtank-database/master/online-valid.json"
)

PHISHTANK_RAW_DIR = RAW_DATA_DIR / "phishtank"

PHISHTANK_MASTER_FILE = (
    MASTER_DATA_DIR / "phishtank_master.json"
)

INGESTION_METADATA_FILE = (
    METADATA_DIR / "ingestion_state.json"
)
# ==========================================
# OPENPHISH CONFIGURATION
# ==========================================

OPENPHISH_FEED_URL = (
    "https://raw.githubusercontent.com/"
    "openphish/public_feed/refs/heads/main/feed.txt"
)

OPENPHISH_RAW_DIR = RAW_DATA_DIR / "openphish"

# ==========================================
# TRANCO CONFIGURATION
# ==========================================

TRANCO_LATEST_API_URL = (
    "https://tranco-list.eu/api/lists/date/latest"
)

TRANCO_RAW_DIR = RAW_DATA_DIR / "tranco"

# ==========================================
# CONSOLIDATION CONFIGURATION
# ==========================================

CONSOLIDATED_DATA_FILE = (
    PROCESSED_DATA_DIR / "consolidated_urls.csv"
)

# ==========================================
# HTTP CONFIGURATION
# ==========================================



USER_AGENT = "LivePhishingDetection/1.0"

REQUEST_TIMEOUT = 30