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
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from . import catalog, db
from .classifier import classifier
from .encoder import hibou
from .foundation import foundation
from .config import (ADMIN_PASSWORD, APPROVED_DIR, MAX_UPLOAD_MB, SECRET_KEY,
                     SITE_TITLE, TOP_K, UPLOAD_DIR)
from .labels import display_name

STATIC_DIR = Path(__file__).resolve().parent / "static"
TOKEN_TTL = 7 * 24 * 3600
LABEL_RE = re.compile(r"^[\w\-]{1,64}$")
IMAGE_EXT = {".png", ".jpg", ".jpeg"}

app = FastAPI(title="Histoscope", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
db.init()


def _asset_version():
    """Changes whenever a static file changes, so browsers fetch new copies."""
    mtimes = [f.stat().st_mtime_ns for f in STATIC_DIR.iterdir() if f.is_file()]
    return hashlib.md5(str(max(mtimes, default=0)).encode()).hexdigest()[:10]


def render_page(name):
    html = (STATIC_DIR / name).read_text(encoding="utf-8")
    v = _asset_version()
    html = html.replace('/static/app.js"', f'/static/app.js?v={v}"')
    html = html.replace('/static/style.css"', f'/static/style.css?v={v}"')
    return HTMLResponse(html, headers={"Cache-Control": "no-cache"})


@app.middleware("http")
async def revalidate_static(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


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
    return render_page("index.html")


@app.get("/admin", include_in_schema=False)
def admin_page():
    return render_page("admin.html")


# ---------- public api ----------

def active_engine():
    if foundation.ready:
        return "foundation"
    if classifier.ready:
        return "classifier"
    return None


def label_groups():
    """Labels the active engine can output, grouped for the UI."""
    if foundation.ready:
        entries = catalog.load()
        return [{"key": g, "title": t,
                 "labels": [{"label": e["key"], "name": e["fa"]}
                            for e in entries if e["group"] == g]}
                for g, t in catalog.GROUPS.items()]
    if classifier.ready:
        return [{"key": "tissue", "title": "نوع بافت (روده بزرگ)",
                 "labels": [{"label": l, "name": display_name(l)} for l in classifier.labels]}]
    return []


def classifier_result(img):
    results = classifier.predict(img, TOP_K)
    return {
        "engine": "classifier",
        "not_histology": False,
        "uncertain": results[0]["probability"] < 0.5,
        "groups": [{"key": "tissue", "title": "نوع بافت (روده بزرگ)",
                    "results": results, "bank_examples": 0}],
    }


def label_name(label):
    entry = catalog.by_key().get(label)
    return entry["fa"] if entry else display_name(label)


@app.get("/api/status")
def status():
    engine = active_engine()
    return {
        "title": SITE_TITLE,
        "model_ready": engine is not None,
        "engine": engine,
        "error": None if engine else (foundation.error or classifier.error),
        "groups": label_groups(),
        "accuracy": (classifier.meta or {}).get("val_accuracy") if engine == "classifier" else None,
        "bank_size": len(foundation.bank_meta) if foundation.ready else 0,
        "max_upload_mb": MAX_UPLOAD_MB,
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    engine = active_engine()
    if engine is None:
        raise HTTPException(503, "مدل هنوز روی سرور قرار نگرفته است")
    name, img = await save_image(file)
    result = foundation.predict(img, TOP_K) if engine == "foundation" else classifier_result(img)
    top = result["groups"][0]["results"][0]
    with db.connect() as c:
        cur = c.execute(
            "INSERT INTO predictions (file_name, top_label, top_prob, results) VALUES (?,?,?,?)",
            (name, top["label"], top["probability"], json.dumps(result, ensure_ascii=False)))
        result["id"] = cur.lastrowid
    return result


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
        t["name"] = label_name(t["label"] or "")
    approved = {d.name: sum(1 for f in d.iterdir() if f.suffix.lower() in IMAGE_EXT)
                for d in APPROVED_DIR.iterdir() if d.is_dir()}
    return {"predictions": total, "samples": by_status, "top": top,
            "approved_per_label": approved, "model_ready": active_engine() is not None,
            "engine": active_engine(), "foundation_error": foundation.error,
            "bank_per_label": foundation.bank_counts() if foundation.ready else {},
            "accuracy_report": foundation.probe_report if foundation.ready else {},
            "bank_encoder": foundation.bank_encoder if foundation.ready else None,
            "bank_warning": foundation.bank_stale}


@app.get("/api/admin/samples", dependencies=[Depends(require_admin)])
def list_samples(status: str = "pending", limit: int = 100):
    with db.connect() as c:
        rows = [dict(r) for r in c.execute(
            "SELECT s.*, p.top_label, p.top_prob FROM samples s "
            "LEFT JOIN predictions p ON p.id = s.prediction_id "
            "WHERE s.status=? ORDER BY s.id DESC LIMIT ?", (status, limit))]
    for r in rows:
        r["label_name"] = label_name(r["label"])
        r["top_name"] = label_name(r["top_label"]) if r["top_label"] else None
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
                target = dest / f"s{sample_id}_{row['file_name']}"
                shutil.copy2(src, target)
                if foundation.ready:
                    with Image.open(target) as img:
                        foundation.bank_add(img, final_label, target.name)
        c.execute("UPDATE samples SET status=?, label=?, reviewed_at=CURRENT_TIMESTAMP "
                  "WHERE id=?", ("approved" if action == "approve" else "rejected",
                                 final_label, sample_id))
    return {"ok": True}


@app.post("/api/admin/reload-model", dependencies=[Depends(require_admin)])
def reload_model():
    classifier.load()
    hibou.load()
    foundation.load()
    engine = active_engine()
    return {"model_ready": engine is not None, "engine": engine,
            "error": None if engine else (foundation.error or classifier.error)}


@app.post("/api/admin/bank/rebuild", dependencies=[Depends(require_admin)])
def rebuild_bank():
    if not foundation.ready:
        raise HTTPException(503, "مدل پایه بارگذاری نشده است")
    return {"count": foundation.bank_rebuild(APPROVED_DIR)}


@app.get("/api/admin/catalog", dependencies=[Depends(require_admin)])
def get_catalog():
    return {"groups": catalog.GROUPS, "entries": catalog.load()}


@app.post("/api/admin/catalog", dependencies=[Depends(require_admin)])
def add_catalog_entry(key: str = Form(...), fa: str = Form(...), en: str = Form(...),
                      group: str = Form(...)):
    try:
        catalog.add(key, fa, en, group)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


@app.delete("/api/admin/catalog/{key}", dependencies=[Depends(require_admin)])
def delete_catalog_entry(key: str):
    try:
        catalog.remove(key)
    except KeyError:
        raise HTTPException(404, "پیدا نشد")
    return {"ok": True}


@app.post("/api/admin/catalog/reset", dependencies=[Depends(require_admin)])
def reset_catalog():
    catalog.reset()
    return {"ok": True}


@app.get("/api/admin/export", dependencies=[Depends(require_admin)])
def export_approved():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in APPROVED_DIR.rglob("*"):
            if f.suffix.lower() in IMAGE_EXT:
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
