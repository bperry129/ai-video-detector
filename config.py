import os

# Directory Confiurations
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DOWNLOAD_DIR = os.path.join(BASE_DIR, "downloads")
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_REAL_DIR = os.path.join(DATA_DIR, "real")
DATA_AI_DIR = os.path.join(DATA_DIR, "ai")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# App Config
CACHE_FILENAME = "features_cache.npz"
CURRENT_MODEL_CONFIG_FILE = os.path.join(MODELS_DIR, "current.json")
DB_PATH = os.path.join(BASE_DIR, "analyses.db")

# Feature Extraction Config
DINO_MODEL_NAME = 'dinov2_vits14'
RESIZE_DIM = (196, 196) # Required for 196 patches
FRAME_SAMPLE_COUNT = 24
SAMPLE_DURATION_SEC = 2.0

# Training Config
TRAIN_TEST_SPLIT = 0.2
RANDOM_STATE = 42

# Create directories if they don't exist
for directory in [DOWNLOAD_DIR, DATA_REAL_DIR, DATA_AI_DIR, MODELS_DIR]:
    os.makedirs(directory, exist_ok=True)
