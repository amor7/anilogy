"""
Pathology foundation model (QuiltNet, a CLIP model trained on histopathology).

Prediction combines two signals:
  * zero-shot: similarity between the image and text descriptions of every
    catalog entry, so new organs / tissues work without training;
  * image bank: similarity to images approved by the admin. The more approved
    examples a group has, the more weight the bank gets.
"""
import hashlib
import json
import os
import threading

import numpy as np
from PIL import Image, ImageOps

from . import catalog
from .config import DATA_DIR, MODEL_DIR

WEIGHTS = os.getenv("FOUNDATION_WEIGHTS",
                    str(MODEL_DIR / "quiltnet" / "open_clip_pytorch_model.bin"))
ARCH = os.getenv("FOUNDATION_ARCH", "ViT-B-32")
THREADS = int(os.getenv("TORCH_THREADS", "2"))
BANK_DIR = DATA_DIR / "bank"
UNCERTAIN_BELOW = float(os.getenv("UNCERTAIN_BELOW", "0.30"))
NOT_HISTOLOGY_ABOVE = float(os.getenv("NOT_HISTOLOGY_ABOVE", "0.60"))
KNN_K = 15
KNN_TEMPERATURE = 0.05
BANK_FULL_WEIGHT_AT = 150  # examples in a group before the bank reaches max weight
BANK_MAX_WEIGHT = 0.7


def _softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


class FoundationModel:
    def __init__(self):
        self._lock = threading.Lock()
        self.model = None
        self.error = None
        self._text_cache_key = None
        self._text = {}
        self._hist = None
        self.bank_vectors = np.zeros((0, 512), dtype=np.float32)
        self.bank_meta = []
        self.load()

    # ---------- loading ----------

    def load(self):
        if not os.path.exists(WEIGHTS):
            self.model = None
            self.error = f"foundation weights not found: {WEIGHTS}"
            return
        try:
            import open_clip
            import torch
        except ImportError:
            self.model = None
            self.error = "torch / open_clip_torch are not installed"
            return
        torch.set_num_threads(THREADS)
        with self._lock:
            model, _, preprocess = open_clip.create_model_and_transforms(ARCH, pretrained=WEIGHTS)
            model.eval()
            self.torch = torch
            self.model = model
            self.preprocess = preprocess
            self.tokenizer = open_clip.get_tokenizer(ARCH)
            self.scale = float(model.logit_scale.exp().item())
            self._text_cache_key = None
            self._ensure_text()  # prompt embeddings are slow the first time
            self.error = None
        self._load_bank()

    @property
    def ready(self):
        return self.model is not None

    # ---------- embeddings ----------

    def _encode_texts(self, prompts):
        with self.torch.no_grad():
            tokens = self.tokenizer(prompts)
            feats = self.model.encode_text(tokens).float().numpy()
        feats /= np.linalg.norm(feats, axis=1, keepdims=True)
        return feats

    def _class_vector(self, prompts):
        v = self._encode_texts(prompts).mean(axis=0)
        return v / np.linalg.norm(v)

    def _ensure_text(self):
        entries = catalog.load()
        key = hashlib.md5(json.dumps(entries, sort_keys=True).encode()).hexdigest()
        if key == self._text_cache_key:
            return
        text = {}
        for group in catalog.GROUPS:
            items = [e for e in entries if e["group"] == group]
            if not items:
                continue
            vecs = np.stack([
                self._class_vector([t.format(e["en"]) for t in catalog.PROMPT_TEMPLATES])
                for e in items])
            text[group] = (items, vecs)
        hist = np.stack([self._class_vector(catalog.HISTOLOGY_PROMPTS),
                         self._class_vector(catalog.NON_HISTOLOGY_PROMPTS)])
        self._text, self._hist, self._text_cache_key = text, hist, key

    @staticmethod
    def _views(img):
        views = [img, ImageOps.mirror(img)]
        w, h = img.size
        side = min(w, h)
        if side >= 400:
            crop = side // 2
            for cx in (0.25, 0.75):
                for cy in (0.25, 0.75):
                    left, top = int(cx * w - crop / 2), int(cy * h - crop / 2)
                    views.append(img.crop((left, top, left + crop, top + crop)))
        return views

    def encode_image(self, img):
        img = ImageOps.exif_transpose(img).convert("RGB")
        batch = self.torch.stack([self.preprocess(v) for v in self._views(img)])
        with self.torch.no_grad():
            feats = self.model.encode_image(batch).float().numpy()
        feats /= np.linalg.norm(feats, axis=1, keepdims=True)
        v = feats.mean(axis=0)
        return v / np.linalg.norm(v)

    # ---------- image bank ----------

    def _load_bank(self):
        vec_path, meta_path = BANK_DIR / "vectors.npy", BANK_DIR / "meta.json"
        if vec_path.exists() and meta_path.exists():
            self.bank_vectors = np.load(vec_path).astype(np.float32)
            self.bank_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            self.bank_vectors = np.zeros((0, 512), dtype=np.float32)
            self.bank_meta = []

    def _save_bank(self):
        BANK_DIR.mkdir(parents=True, exist_ok=True)
        np.save(BANK_DIR / "vectors.npy", self.bank_vectors.astype(np.float16))
        (BANK_DIR / "meta.json").write_text(
            json.dumps(self.bank_meta, ensure_ascii=False), encoding="utf-8")

    def bank_add(self, img, label, source):
        if not self.ready:
            return False
        vec = self.encode_image(img)
        with self._lock:
            self.bank_vectors = np.vstack([self.bank_vectors, vec[None, :]])
            self.bank_meta.append({"label": label, "file": source})
            self._save_bank()
        return True

    def bank_rebuild(self, approved_dir):
        if not self.ready:
            return 0
        vectors, meta = [], []
        for label_dir in sorted(d for d in approved_dir.iterdir() if d.is_dir()):
            for f in sorted(label_dir.iterdir()):
                try:
                    with Image.open(f) as img:
                        vectors.append(self.encode_image(img))
                    meta.append({"label": label_dir.name, "file": f.name})
                except OSError:
                    continue
        with self._lock:
            self.bank_vectors = (np.stack(vectors) if vectors
                                 else np.zeros((0, 512), dtype=np.float32))
            self.bank_meta = meta
            self._save_bank()
        return len(meta)

    def bank_counts(self):
        counts = {}
        for m in self.bank_meta:
            counts[m["label"]] = counts.get(m["label"], 0) + 1
        return counts

    def _knn(self, emb, keys):
        """Probability over `keys` from the nearest approved images."""
        if not len(self.bank_meta):
            return None, 0
        index = {k: i for i, k in enumerate(keys)}
        rows = [i for i, m in enumerate(self.bank_meta) if m["label"] in index]
        if not rows:
            return None, 0
        sims = self.bank_vectors[rows] @ emb
        order = np.argsort(-sims)[:KNN_K]
        weights = np.exp((sims[order] - sims[order[0]]) / KNN_TEMPERATURE)
        probs = np.zeros(len(keys))
        for w, r in zip(weights, order):
            probs[index[self.bank_meta[rows[r]]["label"]]] += w
        return probs / probs.sum(), len(rows)

    # ---------- prediction ----------

    def predict(self, img, top_k=5):
        if not self.ready:
            raise RuntimeError(self.error or "foundation model is not loaded")
        with self._lock:
            self._ensure_text()
            emb = self.encode_image(img)
            p_hist = _softmax(self.scale * (self._hist @ emb))[0]

            groups = []
            for group, title in catalog.GROUPS.items():
                if group not in self._text:
                    continue
                items, vecs = self._text[group]
                probs = _softmax(self.scale * (vecs @ emb))
                knn, n_bank = self._knn(emb, [e["key"] for e in items])
                if knn is not None:
                    w = min(BANK_MAX_WEIGHT, n_bank / BANK_FULL_WEIGHT_AT)
                    probs = (1 - w) * probs + w * knn
                order = np.argsort(-probs)[:top_k]
                groups.append({
                    "key": group,
                    "title": title,
                    "results": [{"label": items[i]["key"], "name": items[i]["fa"],
                                 "probability": round(float(probs[i]), 4)} for i in order],
                    "bank_examples": n_bank,
                })

        first = groups[0]["results"][0]["probability"] if groups else 0
        return {
            "engine": "foundation",
            "histology_probability": round(float(p_hist), 4),
            "not_histology": bool(1 - p_hist > NOT_HISTOLOGY_ABOVE),
            "uncertain": bool(first < UNCERTAIN_BELOW),
            "groups": groups,
        }


foundation = FoundationModel()
