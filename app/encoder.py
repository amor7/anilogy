"""
Image encoder used for the reference bank and the classifier.

Hibou-B (HistAI, Apache 2.0) is a DINOv2 ViT-B/14 trained on more than a
million slides, including non-H&E stains and cytology, so its image features
separate organs much better than a CLIP image tower. It is optional: when its
files are missing the bank falls back to the QuiltNet image features.
"""
import os
import threading

import numpy as np
from PIL import ImageOps

from .config import MODEL_DIR

_FINETUNED = MODEL_DIR / "hibou-b-ft"
HIBOU_DIR = os.getenv("HIBOU_DIR") or str(
    _FINETUNED if (_FINETUNED / "config.json").exists() else MODEL_DIR / "hibou-b")


def _provide_legacy_onnx_module():
    """Hibou-B's bundled config imports transformers.onnx, which transformers 5
    removed. The class is only used for ONNX export, so a stand-in is enough."""
    import importlib
    import sys
    import types

    try:
        importlib.import_module("transformers.onnx")
    except ImportError:
        module = types.ModuleType("transformers.onnx")

        class OnnxConfig:
            def __init__(self, *args, **kwargs):
                pass

        module.OnnxConfig = OnnxConfig
        sys.modules["transformers.onnx"] = module


class HibouEncoder:

    def __init__(self):
        self._lock = threading.Lock()
        # the bank remembers which weights made its vectors; fine-tuned and
        # original Hibou-B vectors are not comparable
        self.name = os.path.basename(os.path.normpath(HIBOU_DIR))
        self.model = None
        self.error = None
        self.dim = None
        self.load()

    def load(self):
        if not os.path.exists(os.path.join(HIBOU_DIR, "config.json")):
            self.model, self.error = None, f"Hibou-B not found in {HIBOU_DIR}"
            return
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
            _provide_legacy_onnx_module()
        except ImportError:
            self.model, self.error = None, "transformers is not installed"
            return
        try:
            processor = AutoImageProcessor.from_pretrained(HIBOU_DIR, trust_remote_code=True)
            model = AutoModel.from_pretrained(HIBOU_DIR, trust_remote_code=True).eval()
        except Exception as e:  # corrupt or partial download
            self.model, self.error = None, f"could not load Hibou-B: {e}"
            return
        with self._lock:
            self.torch, self.processor, self.model = torch, processor, model
            self.dim = None
            self.error = None

    @property
    def ready(self):
        return self.model is not None

    def _features(self, images):
        inputs = self.processor(images=images, return_tensors="pt")
        with self.torch.no_grad():
            out = self.model(**inputs)
        feats = getattr(out, "pooler_output", None)
        if feats is None:
            feats = out.last_hidden_state[:, 0]
        feats = feats.float().numpy()
        return feats / np.linalg.norm(feats, axis=1, keepdims=True)

    def encode_views(self, views):
        """Average embedding of several views of one image."""
        with self._lock:
            feats = self._features([v.convert("RGB") for v in views])
        v = feats.mean(axis=0)
        return v / np.linalg.norm(v)

    def encode_many(self, images, batch_size=16):
        """One embedding per image (image + mirror), in small batches."""
        out = []
        for start in range(0, len(images), batch_size):
            chunk = [ImageOps.exif_transpose(im).convert("RGB")
                     for im in images[start:start + batch_size]]
            views = [v for im in chunk for v in (im, ImageOps.mirror(im))]
            with self._lock:
                feats = self._features(views)
            pairs = feats.reshape(len(chunk), 2, -1).mean(axis=1)
            out.append(pairs / np.linalg.norm(pairs, axis=1, keepdims=True))
        return np.concatenate(out) if out else np.zeros((0, 768), dtype=np.float32)


hibou = HibouEncoder()
