from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# Cattura schermo
CS2_WINDOW_TITLE = "Counter-Strike 2"
MONITOR_INDEX = 1  # 1 = primo monitor, 2 = secondo monitor (mss.monitors)
FALLBACK_WIDTH = 800
FALLBACK_HEIGHT = 600

# Computer Vision (YOLOv8n + Intel OpenVINO)
YOLO_WEIGHTS_NAME = "yolov8n.pt"
OPENVINO_MODEL_DIR = MODELS_DIR / "yolov8n_openvino_model"
IMG_SIZE = 640
CONF_THRESHOLD = 0.35
TARGET_CLASS_ID = 0  # COCO class 0 = person
INFERENCE_DEVICE = "cpu"  # "cpu" (stabile) oppure "intel:gpu" per Iris Xe

# Adversarial Anti-Cheat (Step 2.5: Stealth PGD + MTD + Honeypot)
MTD_POOL_PATH = MODELS_DIR / "mtd_pool.npy"
HONEYPOT_STEALTH_PATH = MODELS_DIR / "honeypot_stealth.npy"
PGD_IMG_SIZE = 416
PGD_STEPS = 12
MTD_POOL_SIZE = 4
DEFAULT_EPSILON = 0.02
EPSILON_STEP = 0.004
EPSILON_MIN = 0.004
EPSILON_MAX = 0.08
HONEYPOT_SIZE = 96
HONEYPOT_ALPHA = 0.30
HONEYPOT_ALPHA_STEP = 0.05
HONEYPOT_ALPHA_MIN = 0.10
HONEYPOT_ALPHA_MAX = 0.80

# Interfaccia OpenCV
DISPLAY_WINDOW_NAME = "CS2 AI Vision (OpenVINO) - Premi 'q' per uscire"
QUIT_KEY = "q"
