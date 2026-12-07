import hashlib
import hmac
import io
import json
import os
import tempfile
import threading
import re
import shutil
import time
import uuid
import zipfile
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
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
SEEDED_PREFIXES = ("gtex_", "tcga_", "adp_", "nuinsseg_")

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


def classifier_result(img, top_k=TOP_K):
    results = classifier.predict(img, top_k or len(classifier.labels))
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


MAX_FILES = 12


def combine(results, top_k=TOP_K):
    """Merge per-image results of one slide. Images with a clear answer count
    more than ambiguous ones, so a single tile with telling structures (villi,
    glomeruli...) can settle what blurry or generic tiles cannot."""
    merged, titles = {}, {}
    names = {}
    for r in results:
        trust = 0.2 if r.get("not_histology") else 1.0
        for g in r["groups"]:
            titles[g["key"]] = g["title"]
            probs = {x["label"]: x["probability"] for x in g["results"]}
            for x in g["results"]:
                names[x["label"]] = x["name"]
            weight = trust * max(probs.values())
            acc = merged.setdefault(g["key"], {})
            for label, p in probs.items():
                acc[label] = acc.get(label, 0.0) + weight * p
    groups = []
    for key, acc in merged.items():
        total = sum(acc.values()) or 1.0
        ranked = sorted(acc.items(), key=lambda kv: -kv[1])[:top_k]
        groups.append({"key": key, "title": titles[key], "bank_examples": 0,
                       "results": [{"label": l, "name": names[l],
                                    "probability": round(v / total, 4)} for l, v in ranked]})
    first = groups[0]["results"][0]["probability"] if groups else 0
    out = {
        "engine": results[0]["engine"],
        "not_histology": all(r.get("not_histology") for r in results),
        "uncertain": first < 0.30,
        "groups": groups,
    }
    if "organ" in merged:
        total = sum(merged["organ"].values()) or 1.0
        catalog.attach_systems(out, {k: v / total for k, v in merged["organ"].items()})
    return out


def trim(result, top_k=TOP_K):
    out = dict(result)
    out["groups"] = [dict(g, results=g["results"][:top_k]) for g in result["groups"]]
    return out


@app.post("/api/predict-multi")
async def predict_multi(files: list[UploadFile] = File(...)):
    engine = active_engine()
    if engine is None:
        raise HTTPException(503, "مدل هنوز روی سرور قرار نگرفته است")
    if not files:
        raise HTTPException(400, "هیچ تصویری ارسال نشد")
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"حداکثر {MAX_FILES} تصویر در هر بار")
    images, full = [], []
    for f in files:
        name, img = await save_image(f)
        result = (foundation.predict(img, top_k=None) if engine == "foundation"
                  else classifier_result(img, top_k=None))
        top = result["groups"][0]["results"][0]
        with db.connect() as c:
            cur = c.execute(
                "INSERT INTO predictions (file_name, top_label, top_prob, results) "
                "VALUES (?,?,?,?)",
                (name, top["label"], top["probability"],
                 json.dumps(trim(result), ensure_ascii=False)))
            pid = cur.lastrowid
        full.append(result)
        images.append({"id": pid, "name": (f.filename or "")[:120], "result": trim(result, 3)})
    return {"ids": [i["id"] for i in images], "combined": combine(full), "images": images}


@app.post("/api/feedback")
def feedback(label: str = Form(...), prediction_id: int = Form(0),
             prediction_ids: str = Form(""), submitted_by: str = Form(""),
             note: str = Form("")):
    label = clean_label(label)
    ids = [int(x) for x in prediction_ids.split(",") if x.strip().isdigit()][:MAX_FILES]
    if prediction_id:
        ids.append(prediction_id)
    if not ids:
        raise HTTPException(400, "شناسه تشخیص لازم است")
    with db.connect() as c:
        rows = c.execute(
            f"SELECT id, file_name FROM predictions WHERE id IN ({','.join('?' * len(ids))})",
            ids).fetchall()
        if not rows:
            raise HTTPException(404, "تشخیص مورد نظر پیدا نشد")
        for row in rows:
            c.execute(
                "INSERT INTO samples (prediction_id, file_name, label, submitted_by, note) "
                "VALUES (?,?,?,?,?)",
                (row["id"], row["file_name"], label, submitted_by[:100], note[:500]))
    return {"ok": True, "count": len(rows)}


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
    # bytes, not str: compare_digest rejects non-ASCII strings
    if not hmac.compare_digest(password.encode("utf-8"), ADMIN_PASSWORD.encode("utf-8")):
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


_bank_job = {"running": False, "added": None, "removed": None, "error": None}


def _run_bank_update():
    try:
        added, removed = foundation.bank_update(APPROVED_DIR)
        _bank_job.update(added=added, removed=removed, error=None)
    except Exception as e:  # reported to the admin panel
        _bank_job["error"] = str(e)
    finally:
        _bank_job["running"] = False


@app.post("/api/admin/bank/rebuild", dependencies=[Depends(require_admin)])
def update_bank():
    """Adds images that are on disk but not in the bank yet, in the background.
    A full rebuild of a large bank takes hours, so it is only offered on the
    server: sudo histoscope rebuild-bank"""
    if not foundation.ready:
        raise HTTPException(503, "مدل پایه بارگذاری نشده است")
    if _bank_job["running"]:
        return {"started": False, "running": True}
    _bank_job.update(running=True, added=None, removed=None, error=None)
    threading.Thread(target=_run_bank_update, daemon=True).start()
    return {"started": True, "running": True}


@app.get("/api/admin/bank/status", dependencies=[Depends(require_admin)])
def bank_status():
    return dict(_bank_job, total=len(foundation.bank_meta))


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
    """Images approved through the site only. Reference images from public
    datasets (gtex_, tcga_, adp_, nuinsseg_) can be fetched again any time and
    would make the archive hundreds of megabytes."""
    files = [f for f in APPROVED_DIR.rglob("*")
             if f.suffix.lower() in IMAGE_EXT and not f.name.startswith(SEEDED_PREFIXES)]
    if not files:
        raise HTTPException(404, "هنوز تصویری از طریق سایت تأیید نشده است")
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for f in files:
            z.write(f, f.relative_to(APPROVED_DIR))
    tmp.close()
    return FileResponse(tmp.name, media_type="application/zip", filename="approved_images.zip",
                        background=BackgroundTask(os.unlink, tmp.name))


class _ZipPipe(io.RawIOBase):
    """Write-only sink that hands zip bytes to a streaming response."""

    def __init__(self):
        self.chunks = []
        self.size = 0

    def writable(self):
        return True

    def write(self, b):
        self.chunks.append(bytes(b))
        self.size += len(b)
        return len(b)

    def tell(self):
        return self.size

    def take(self):
        out, self.chunks = b"".join(self.chunks), []
        return out


@app.get("/api/admin/export-bank", dependencies=[Depends(require_admin)])
def export_bank():
    """Every reference image, streamed as a zip built on the fly (no copy on
    disk). Used by the fine-tuning notebook."""
    files = sorted(f for f in APPROVED_DIR.rglob("*") if f.suffix.lower() in IMAGE_EXT)

    def generate():
        pipe = _ZipPipe()
        with zipfile.ZipFile(pipe, "w", zipfile.ZIP_STORED) as z:
            for f in files:
                z.write(f, f.relative_to(APPROVED_DIR))
                yield pipe.take()
        yield pipe.take()

    return StreamingResponse(generate(), media_type="application/zip", headers={
        "Content-Disposition": "attachment; filename=bank.zip",
        "X-Accel-Buffering": "no"})


@app.get("/api/admin/image/{name}")
def admin_image(name: str, token: str = Query("")):
    if not check_token(token):
        raise HTTPException(401)
    path = (UPLOAD_DIR / Path(name).name)
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path)
