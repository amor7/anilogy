import json
import threading

import numpy as np
from PIL import Image, ImageOps

from .config import MODEL_DIR
from .labels import display_name


class Classifier:
    def __init__(self):
        self._lock = threading.Lock()
        self.session = None
        self.meta = None
        self.error = None
        self.load()

    def load(self):
        model_path = MODEL_DIR / "model.onnx"
        meta_path = MODEL_DIR / "meta.json"
        if not model_path.exists() or not meta_path.exists():
            self.session, self.meta = None, None
            self.error = "model files not found in models/ (model.onnx, meta.json)"
            return
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        with self._lock:
            self.session = ort.InferenceSession(
                str(model_path), opts, providers=["CPUExecutionProvider"])
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.error = None

    @property
    def ready(self):
        return self.session is not None

    @property
    def labels(self):
        return self.meta["labels"] if self.meta else []

    def _normalize(self, img):
        size = self.meta["input_size"]
        img = img.resize((size, size), Image.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - np.array(self.meta["mean"], dtype=np.float32)) / np.array(
            self.meta["std"], dtype=np.float32)
        return arr.transpose(2, 0, 1)

    def _views(self, img):
        """Whole image plus a grid of crops, so both patches and full
        microscope photos are handled reasonably."""
        views = [img]
        w, h = img.size
        side = min(w, h)
        if side >= self.meta["input_size"] * 1.5:
            crop = side // 2
            for cx in (0.25, 0.75):
                for cy in (0.25, 0.75):
                    left = int(cx * w - crop / 2)
                    top = int(cy * h - crop / 2)
                    views.append(img.crop((left, top, left + crop, top + crop)))
            views.append(ImageOps.fit(img, (side, side)))
        views.append(ImageOps.mirror(img))
        return views

    def predict(self, img, top_k=5):
        if not self.ready:
            raise RuntimeError(self.error or "model is not loaded")
        img = ImageOps.exif_transpose(img).convert("RGB")
        batch = np.stack([self._normalize(v) for v in self._views(img)])
        with self._lock:
            logits = self.session.run(None, {self.session.get_inputs()[0].name: batch})[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        mean = probs.mean(axis=0)
        order = np.argsort(-mean)[:top_k]
        return [
            {"label": self.labels[i], "name": display_name(self.labels[i]),
             "probability": round(float(mean[i]), 4)}
            for i in order
        ]


classifier = Classifier()
