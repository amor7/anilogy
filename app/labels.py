import json

from .config import MODEL_DIR

# Persian names for common class codes. Unknown labels fall back to the
# entries in models/labels_fa.json, then to the raw folder name.
DEFAULT_NAMES = {
    # NCT-CRC-HE-100K
    "ADI": "بافت چربی",
    "BACK": "پس‌زمینه (بدون بافت)",
    "DEB": "بقایای سلولی / نکروز",
    "LYM": "لنفوسیت‌ها",
    "MUC": "موکوس",
    "MUS": "عضله صاف",
    "NORM": "مخاط طبیعی روده بزرگ",
    "STR": "استرومای مرتبط با تومور",
    "TUM": "اپی‌تلیوم آدنوکارسینوم روده بزرگ",
    # organs (UCF-MultiOrgan-Path and similar)
    "lung": "ریه",
    "kidney": "کلیه",
    "liver": "کبد",
    "pancreas": "پانکراس (لوزالمعده)",
    "spleen": "طحال",
    "heart": "قلب",
    "stomach": "معده",
    "colon": "روده بزرگ",
    "small_intestine": "روده باریک",
    "esophagus": "مری",
    "thyroid": "تیروئید",
    "adrenal": "غده فوق کلیوی",
    "brain": "مغز",
    "skin": "پوست",
    "bone": "استخوان",
    "skeletal_muscle": "عضله اسکلتی",
    "lymph_node": "گره لنفاوی",
    "testis": "بیضه",
    "ovary": "تخمدان",
    "uterus": "رحم",
    "prostate": "پروستات",
    "bladder": "مثانه",
    "breast": "پستان",
    "trachea": "نای",
    "tongue": "زبان",
    "salivary_gland": "غده بزاقی",
    "gallbladder": "کیسه صفرا",
    "aorta": "آئورت",
    "cerebellum": "مخچه",
    "spinal_cord": "نخاع",
}


def _custom_names():
    path = MODEL_DIR / "labels_fa.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def display_name(label):
    custom = _custom_names()
    if label in custom:
        return custom[label]
    return DEFAULT_NAMES.get(label) or DEFAULT_NAMES.get(label.lower()) or label
