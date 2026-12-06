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
from .encoder import hibou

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
BANK_MAX_WEIGHT = float(os.getenv("BANK_MAX_WEIGHT", "0.8"))
PROBE_MIN_PER_LABEL = 5


def _softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def _softmax_rows(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def _slide_id(file_name):
    """Patches cut from one slide share the series id in their name."""
    if file_name.startswith(("gtex_", "tcga_")):
        return file_name.split("_")[1]
    if file_name.startswith("adp_"):
        return file_name.split("_")[1]  # ADPv2 patch id; slide unknown
    return file_name


class LinearProbe:
    """Multinomial logistic regression on image embeddings (class-balanced)."""

    SCALE = 10.0

    def __init__(self, labels):
        self.labels = labels
        self.W = None
        self.b = None

    def fit(self, X, y, iters=400, lr=1.0, l2=1e-4):
        n, d = X.shape
        c = len(self.labels)
        X = X * self.SCALE
        Y = np.eye(c)[y]
        counts = np.bincount(y, minlength=c).astype(float)
        sample_w = (n / (c * np.maximum(counts, 1)))[y][:, None]
        W, b = np.zeros((d, c)), np.zeros(c)
        for _ in range(iters):
            G = (_softmax_rows(X @ W + b) - Y) * sample_w / n
            W -= lr * (X.T @ G + l2 * W)
            b -= lr * G.sum(axis=0)
        self.W, self.b = W, b
        return self

    def predict_proba(self, X):
        return _softmax_rows((np.atleast_2d(X) * self.SCALE) @ self.W + self.b)


class FoundationModel:
    def __init__(self):
        self._lock = threading.Lock()
        self.model = None
        self.error = None
        self._text_cache_key = None
        self._text = {}
        self._hist = None
        self.bank_vectors = np.zeros((0, 0), dtype=np.float32)
        self.bank_meta = []
        self.bank_stale = None
        self.probes = {}
        self.probe_report = {}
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

    def encode_many(self, images, batch_size=16):
        """Embeddings for reference images: the image and its mirror only,
        processed in small batches to keep memory use flat."""
        out = []
        for start in range(0, len(images), batch_size):
            chunk = [ImageOps.exif_transpose(im).convert("RGB") for im in images[start:start + batch_size]]
            tensors = [self.preprocess(v) for im in chunk for v in (im, ImageOps.mirror(im))]
            with self.torch.no_grad():
                feats = self.model.encode_image(self.torch.stack(tensors)).float().numpy()
            feats /= np.linalg.norm(feats, axis=1, keepdims=True)
            pairs = feats.reshape(len(chunk), 2, -1).mean(axis=1)
            out.append(pairs / np.linalg.norm(pairs, axis=1, keepdims=True))
        return np.concatenate(out) if out else np.zeros((0, 512), dtype=np.float32)

    # ---------- bank encoder (Hibou-B when installed, otherwise QuiltNet) ----------

    @property
    def bank_encoder(self):
        return hibou.name if hibou.ready else "quiltnet"

    def _bank_encode_many(self, images):
        return hibou.encode_many(images) if hibou.ready else self.encode_many(images)

    def _bank_encode_query(self, img):
        if not hibou.ready:
            return None  # use the QuiltNet embedding computed for zero-shot
        img = ImageOps.exif_transpose(img).convert("RGB")
        return hibou.encode_views(self._views(img))

    # ---------- image bank ----------

    def _empty_bank(self):
        self.bank_vectors = np.zeros((0, 0), dtype=np.float32)
        self.bank_meta = []

    def _load_bank(self):
        vec_path, meta_path = BANK_DIR / "vectors.npy", BANK_DIR / "meta.json"
        info_path = BANK_DIR / "info.json"
        self.bank_stale = None
        if vec_path.exists() and meta_path.exists():
            info = json.loads(info_path.read_text()) if info_path.exists() else {}
            built_with = info.get("encoder", "quiltnet")
            if built_with != self.bank_encoder:
                # vectors from another encoder are not comparable
                self._empty_bank()
                self.bank_stale = (f"bank was built with {built_with}, current encoder is "
                                   f"{self.bank_encoder}; run: sudo histoscope rebuild-bank")
            else:
                self.bank_vectors = np.load(vec_path).astype(np.float32)
                self.bank_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            self._empty_bank()
        self._train_probes()

    def _train_probes(self):
        """One classifier per catalog group, trained on the bank. A random 20%
        of each label is held out first to report an honest accuracy figure."""
        groups = {e["key"]: e["group"] for e in catalog.load()}
        probes, report = {}, {}
        rng = np.random.default_rng(0)
        for group in catalog.GROUPS:
            rows = [i for i, m in enumerate(self.bank_meta) if groups.get(m["label"]) == group]
            by_label = {}
            for i in rows:
                by_label.setdefault(self.bank_meta[i]["label"], []).append(i)
            by_label = {k: v for k, v in by_label.items() if len(v) >= PROBE_MIN_PER_LABEL}
            if len(by_label) < 2:
                continue
            labels = sorted(by_label)
            idx = {k: n for n, k in enumerate(labels)}
            train, test = [], []
            for k, items in by_label.items():
                # hold out whole slides: patches of one slide never sit on
                # both sides of the split, so the figure is not inflated
                slides = {}
                for i in items:
                    slides.setdefault(_slide_id(self.bank_meta[i]["file"]), []).append(i)
                groups_ = list(slides.values())
                rng.shuffle(groups_)
                target = max(1, len(items) // 5)
                held = 0
                for g in groups_:
                    if held < target and len(groups_) > 1:
                        test += g
                        held += len(g)
                    else:
                        train += g
            X = self.bank_vectors.astype(np.float64)
            y = np.array([idx[self.bank_meta[i]["label"]] for i in range(len(self.bank_meta))
                          if self.bank_meta[i]["label"] in idx])
            label_of = lambda ids: np.array([idx[self.bank_meta[i]["label"]] for i in ids])
            check = LinearProbe(labels).fit(X[train], label_of(train))
            acc = float((check.predict_proba(X[test]).argmax(1) == label_of(test)).mean())
            all_rows = train + test
            probes[group] = LinearProbe(labels).fit(X[all_rows], label_of(all_rows))
            report[group] = {"labels": len(labels), "images": len(all_rows),
                             "encoder": self.bank_encoder,
                             "heldout_accuracy": round(acc, 4), "heldout_images": len(test)}
        self.probes, self.probe_report = probes, report

    def _save_bank(self):
        BANK_DIR.mkdir(parents=True, exist_ok=True)
        (BANK_DIR / "info.json").write_text(json.dumps({"encoder": self.bank_encoder}))
        np.save(BANK_DIR / "vectors.npy", self.bank_vectors.astype(np.float16))
        (BANK_DIR / "meta.json").write_text(
            json.dumps(self.bank_meta, ensure_ascii=False), encoding="utf-8")

    def bank_add(self, img, label, source):
        if not self.ready:
            return False
        vec = self._bank_encode_many([img])[0]
        with self._lock:
            if self.bank_vectors.size == 0:
                self.bank_vectors = vec[None, :].astype(np.float32)
            else:
                self.bank_vectors = np.vstack([self.bank_vectors, vec[None, :]])
            self.bank_meta.append({"label": label, "file": source})
            self._save_bank()
        self._train_probes()
        return True

    def bank_rebuild(self, approved_dir, progress=None):
        if not self.ready:
            return 0
        files = [(d.name, f) for d in sorted(x for x in approved_dir.iterdir() if x.is_dir())
                 for f in sorted(d.iterdir()) if f.suffix.lower() in (".png", ".jpg", ".jpeg")]
        vectors, meta = [], []
        step = 64
        for start in range(0, len(files), step):
            images, part = [], []
            for label, f in files[start:start + step]:
                try:
                    with Image.open(f) as img:
                        images.append(img.convert("RGB"))
                    part.append({"label": label, "file": f.name})
                except OSError:
                    continue
            if images:
                vectors.append(self._bank_encode_many(images))
                meta += part
            if progress:
                progress(min(start + step, len(files)), len(files))
        with self._lock:
            self.bank_vectors = (np.concatenate(vectors).astype(np.float32) if vectors
                                 else np.zeros((0, 0), dtype=np.float32))
            self.bank_meta = meta
            self.bank_stale = None
            self._save_bank()
        self._train_probes()
        return len(meta)

    def bank_update(self, approved_dir, progress=None):
        """Embed only images that are not in the bank yet and drop entries
        whose files are gone. Much faster than a full rebuild."""
        if not self.ready:
            return 0, 0
        present = {(d.name, f.name): f for d in approved_dir.iterdir() if d.is_dir()
                   for f in d.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg")}
        keep = [i for i, m in enumerate(self.bank_meta) if (m["label"], m["file"]) in present]
        known = {(self.bank_meta[i]["label"], self.bank_meta[i]["file"]) for i in keep}
        new = [(k, f) for k, f in sorted(present.items()) if k not in known]
        vectors = [self.bank_vectors[keep]] if keep else []
        meta = [self.bank_meta[i] for i in keep]
        step = 64
        for start in range(0, len(new), step):
            images, part = [], []
            for (label, name), f in new[start:start + step]:
                try:
                    with Image.open(f) as img:
                        images.append(img.convert("RGB"))
                    part.append({"label": label, "file": name})
                except OSError:
                    continue
            if images:
                vectors.append(self._bank_encode_many(images))
                meta += part
            if progress:
                progress(min(start + step, len(new)), len(new))
        removed = len(self.bank_meta) - len(keep)
        with self._lock:
            self.bank_vectors = (np.concatenate(vectors).astype(np.float32) if vectors
                                 else np.zeros((0, 0), dtype=np.float32))
            self.bank_meta = meta
            self.bank_stale = None
            self._save_bank()
        self._train_probes()
        return len(new), removed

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
            query = self._bank_encode_query(img)
            if query is None:
                query = emb

            groups = []
            for group, title in catalog.GROUPS.items():
                if group not in self._text:
                    continue
                items, vecs = self._text[group]
                keys = [e["key"] for e in items]
                probs = _softmax(self.scale * (vecs @ emb))
                knn, n_bank = self._knn(query, keys)
                if knn is not None:
                    data = knn
                    probe = self.probes.get(group)
                    if probe is not None:
                        p = probe.predict_proba(query)[0]
                        probe_full = np.zeros(len(keys))
                        for lbl, val in zip(probe.labels, p):
                            if lbl in keys:
                                probe_full[keys.index(lbl)] = val
                        data = 0.35 * knn + 0.65 * probe_full
                    # the bank can only vote for labels it has images of, so its
                    # weight shrinks with the share of the group it covers
                    counts = self.bank_counts()
                    covered = sum(1 for k in keys if counts.get(k, 0) >= PROBE_MIN_PER_LABEL)
                    coverage = covered / len(keys)
                    w = min(BANK_MAX_WEIGHT, n_bank / BANK_FULL_WEIGHT_AT) * coverage
                    probs = (1 - w) * probs + w * data
                order = np.argsort(-probs)[:top_k] if top_k else np.argsort(-probs)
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
