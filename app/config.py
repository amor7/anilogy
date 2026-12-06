import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_env_file():
    env = BASE_DIR / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file()

MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "models"))
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
APPROVED_DIR = DATA_DIR / "approved"
DB_PATH = DATA_DIR / "histoscope.db"

ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "change-me")
SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-me")
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "15"))
TOP_K = int(os.getenv("TOP_K", "5"))
SITE_TITLE = os.getenv("SITE_TITLE", "هیستواسکوپ")

for d in (MODEL_DIR, UPLOAD_DIR, APPROVED_DIR):
    d.mkdir(parents=True, exist_ok=True)
