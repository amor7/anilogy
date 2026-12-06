import hashlib
import hmac
import io
import json
import re
import shutil
import time
import uuid
import zipfile
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from . import db
from .classifier import classifier
from .config import (ADMIN_PASSWORD, APPROVED_DIR, MAX_UPLOAD_MB, SECRET_KEY,
                     SITE_TITLE, TOP_K, UPLOAD_DIR)
from .labels import display_name

STATIC_DIR = Path(__file__).resolve().parent / "static"
TOKEN_TTL = 7 * 24 * 3600
LABEL_RE = re.compile(r"^[\w\-]{1,64}$")

app = FastAPI(title="Histoscope", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
db.init()


# ---------- helpers ----------

def _sign(ts):
    return hmac.new(SECRET_KEY.encode(), str(ts).encode(), hashlib.sha256).hexdigest()


def make_token():
    ts = int(time.time())
    return f"{ts}.{_sign(ts)}"


def check_token(token):
    try:
        ts, sig = token.split(".", 1)
        ts = int(ts)
    except (ValueError, AttributeError):
        return False
    return hmac.compare_digest(sig, _sign(ts)) and time.time() - ts < TOKEN_TTL


def require_admin(authorization: str = Header(default="")):
    token = authorization.removeprefix("Bearer ").strip()
    if not check_token(token):
        raise HTTPException(401, "ورود لازم است")
    return True


async def save_image(upload: UploadFile):
    data = await upload.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"حجم فایل بیشتر از {MAX_UPLOAD_MB:g} مگابایت است")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "فایل ارسالی تصویر معتبر نیست")
    name = f"{uuid.uuid4().hex}.png"
    img.convert("RGB").save(UPLOAD_DIR / name, "PNG", optimize=True)
    return name, img


def clean_label(label):
    label = label.strip()
    if not LABEL_RE.match(label):
        raise HTTPException(400, "برچسب فقط می‌تواند شامل حروف انگلیسی، عدد، _ و - باشد")
    return label


# ---------- pages ----------

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/admin", include_in_schema=False)
def admin_page():
    return FileResponse(STATIC_DIR / "admin.html")


# ---------- public api ----------

@app.get("/api/status")
def status():
    labels = [{"label": l, "name": display_name(l)} for l in classifier.labels]
    return {
        "title": SITE_TITLE,
        "model_ready": classifier.ready,
        "error": classifier.error,
        "labels": labels,
        "accuracy": (classifier.meta or {}).get("val_accuracy"),
        "max_upload_mb": MAX_UPLOAD_MB,
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not classifier.ready:
        raise HTTPException(503, "مدل هنوز روی سرور قرار نگرفته است")
    name, img = await save_image(file)
    results = classifier.predict(img, TOP_K)
    with db.connect() as c:
        cur = c.execute(
            "INSERT INTO predictions (file_name, top_label, top_prob, results) VALUES (?,?,?,?)",
            (name, results[0]["label"], results[0]["probability"],
             json.dumps(results, ensure_ascii=False)))
        pid = cur.lastrowid
    return {"id": pid, "results": results}


@app.post("/api/feedback")
def feedback(prediction_id: int = Form(...), label: str = Form(...),
             submitted_by: str = Form(""), note: str = Form("")):
    label = clean_label(label)
    with db.connect() as c:
        row = c.execute("SELECT file_name FROM predictions WHERE id=?",
                        (prediction_id,)).fetchone()
        if not row:
            raise HTTPException(404, "تشخیص مورد نظر پیدا نشد")
        c.execute(
            "INSERT INTO samples (prediction_id, file_name, label, submitted_by, note) "
            "VALUES (?,?,?,?,?)",
            (prediction_id, row["file_name"], label, submitted_by[:100], note[:500]))
    return {"ok": True}


@app.post("/api/contribute")
async def contribute(file: UploadFile = File(...), label: str = Form(...),
                     submitted_by: str = Form(""), note: str = Form("")):
    label = clean_label(label)
    name, _ = await save_image(file)
    with db.connect() as c:
        c.execute(
            "INSERT INTO samples (file_name, label, submitted_by, note) VALUES (?,?,?,?)",
            (name, label, submitted_by[:100], note[:500]))
    return {"ok": True}


# ---------- admin api ----------

@app.post("/api/admin/login")
def login(password: str = Form(...)):
    if not hmac.compare_digest(password, ADMIN_PASSWORD):
        time.sleep(1)
        raise HTTPException(401, "رمز عبور اشتباه است")
    return {"token": make_token()}


@app.get("/api/admin/stats", dependencies=[Depends(require_admin)])
def stats():
    with db.connect() as c:
        total = c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        by_status = {r["status"]: r["n"] for r in c.execute(
            "SELECT status, COUNT(*) n FROM samples GROUP BY status")}
        top = [dict(r) for r in c.execute(
            "SELECT top_label label, COUNT(*) n FROM predictions "
            "GROUP BY top_label ORDER BY n DESC LIMIT 10")]
    for t in top:
        t["name"] = display_name(t["label"] or "")
    approved = {d.name: len(list(d.glob("*.png")))
                for d in APPROVED_DIR.iterdir() if d.is_dir()}
    return {"predictions": total, "samples": by_status, "top": top,
            "approved_per_label": approved, "model_ready": classifier.ready}


@app.get("/api/admin/samples", dependencies=[Depends(require_admin)])
def list_samples(status: str = "pending", limit: int = 100):
    with db.connect() as c:
        rows = [dict(r) for r in c.execute(
            "SELECT s.*, p.top_label, p.top_prob FROM samples s "
            "LEFT JOIN predictions p ON p.id = s.prediction_id "
            "WHERE s.status=? ORDER BY s.id DESC LIMIT ?", (status, limit))]
    for r in rows:
        r["label_name"] = display_name(r["label"])
        r["top_name"] = display_name(r["top_label"]) if r["top_label"] else None
    return rows


@app.post("/api/admin/samples/{sample_id}/{action}", dependencies=[Depends(require_admin)])
def review_sample(sample_id: int, action: str, label: str = Form("")):
    if action not in ("approve", "reject"):
        raise HTTPException(404)
    with db.connect() as c:
        row = c.execute("SELECT * FROM samples WHERE id=?", (sample_id,)).fetchone()
        if not row:
            raise HTTPException(404, "نمونه پیدا نشد")
        final_label = clean_label(label) if label else row["label"]
        if action == "approve":
            dest = APPROVED_DIR / final_label
            dest.mkdir(parents=True, exist_ok=True)
            src = UPLOAD_DIR / row["file_name"]
            if src.exists():
                shutil.copy2(src, dest / f"s{sample_id}_{row['file_name']}")
        c.execute("UPDATE samples SET status=?, label=?, reviewed_at=CURRENT_TIMESTAMP "
                  "WHERE id=?", ("approved" if action == "approve" else "rejected",
                                 final_label, sample_id))
    return {"ok": True}


@app.post("/api/admin/reload-model", dependencies=[Depends(require_admin)])
def reload_model():
    classifier.load()
    return {"model_ready": classifier.ready, "error": classifier.error}


@app.get("/api/admin/export", dependencies=[Depends(require_admin)])
def export_approved():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in APPROVED_DIR.rglob("*.png"):
            z.write(f, f.relative_to(APPROVED_DIR))
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip", headers={
        "Content-Disposition": "attachment; filename=approved_images.zip"})


@app.get("/api/admin/image/{name}")
def admin_image(name: str, token: str = Query("")):
    if not check_token(token):
        raise HTTPException(401)
    path = (UPLOAD_DIR / Path(name).name)
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path)
