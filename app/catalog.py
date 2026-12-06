"""
Catalog of everything the foundation model can recognise.

Each entry has a stable key, a Persian display name, the English phrase used to
build text prompts, and a group:
  organ   - which organ / site the section comes from
  tissue  - basic tissue type visible in the image

The catalog is stored in models/catalog.json so the admin panel can add new
entries; adding an entry makes it recognisable immediately, no training needed.
"""
import json
import re
import threading

from .config import MODEL_DIR

CATALOG_PATH = MODEL_DIR / "catalog.json"
KEY_RE = re.compile(r"^[a-z0-9_]{2,48}$")
GROUPS = {"organ": "اندام", "tissue": "نوع بافت"}

DEFAULT_CATALOG = [
    # ---- organs ----
    ("liver", "کبد", "liver", "organ"),
    ("kidney", "کلیه", "kidney", "organ"),
    ("lung", "ریه", "lung", "organ"),
    ("heart", "قلب", "heart myocardium", "organ"),
    ("stomach", "معده", "stomach", "organ"),
    ("small_intestine", "روده باریک", "small intestine", "organ"),
    ("colon", "روده بزرگ", "colon", "organ"),
    ("appendix", "آپاندیس", "appendix", "organ"),
    ("esophagus", "مری", "esophagus", "organ"),
    ("pancreas", "پانکراس (لوزالمعده)", "pancreas", "organ"),
    ("gallbladder", "کیسه صفرا", "gallbladder", "organ"),
    ("salivary_gland", "غده بزاقی", "salivary gland", "organ"),
    ("tongue", "زبان", "tongue", "organ"),
    ("spleen", "طحال", "spleen", "organ"),
    ("lymph_node", "گره لنفاوی", "lymph node", "organ"),
    ("thymus", "تیموس", "thymus", "organ"),
    ("tonsil", "لوزه", "tonsil", "organ"),
    ("bone_marrow", "مغز استخوان", "bone marrow", "organ"),
    ("thyroid", "تیروئید", "thyroid gland", "organ"),
    ("parathyroid", "پاراتیروئید", "parathyroid gland", "organ"),
    ("adrenal", "غده فوق کلیوی", "adrenal gland", "organ"),
    ("pituitary", "هیپوفیز", "pituitary gland", "organ"),
    ("cerebrum", "مغز (قشر مخ)", "cerebral cortex of the brain", "organ"),
    ("cerebellum", "مخچه", "cerebellum", "organ"),
    ("spinal_cord", "نخاع", "spinal cord", "organ"),
    ("peripheral_nerve", "عصب محیطی", "peripheral nerve", "organ"),
    ("skin", "پوست", "skin", "organ"),
    ("breast", "پستان", "breast", "organ"),
    ("trachea", "نای", "trachea", "organ"),
    ("bladder", "مثانه", "urinary bladder", "organ"),
    ("ureter", "میزنای", "ureter", "organ"),
    ("prostate", "پروستات", "prostate", "organ"),
    ("testis", "بیضه", "testis", "organ"),
    ("epididymis", "اپیدیدیم", "epididymis", "organ"),
    ("ovary", "تخمدان", "ovary", "organ"),
    ("uterus", "رحم", "uterus endometrium", "organ"),
    ("fallopian_tube", "لوله رحمی", "fallopian tube", "organ"),
    ("placenta", "جفت", "placenta", "organ"),
    ("artery", "شریان", "artery wall", "organ"),
    ("vein", "ورید", "vein wall", "organ"),
    ("eye", "چشم (شبکیه)", "retina of the eye", "organ"),
    ("bone", "استخوان", "bone", "organ"),
    # ---- basic tissue types ----
    ("simple_squamous_epithelium", "اپی‌تلیوم سنگفرشی ساده", "simple squamous epithelium", "tissue"),
    ("simple_cuboidal_epithelium", "اپی‌تلیوم مکعبی ساده", "simple cuboidal epithelium", "tissue"),
    ("simple_columnar_epithelium", "اپی‌تلیوم استوانه‌ای ساده", "simple columnar epithelium", "tissue"),
    ("pseudostratified_epithelium", "اپی‌تلیوم مطبق کاذب", "pseudostratified ciliated columnar epithelium", "tissue"),
    ("stratified_squamous_epithelium", "اپی‌تلیوم سنگفرشی مطبق", "stratified squamous epithelium", "tissue"),
    ("transitional_epithelium", "اپی‌تلیوم انتقالی", "transitional epithelium urothelium", "tissue"),
    ("glandular_tissue", "بافت غده‌ای", "glandular epithelium with acini", "tissue"),
    ("loose_connective_tissue", "بافت همبند سست", "loose areolar connective tissue", "tissue"),
    ("dense_connective_tissue", "بافت همبند متراکم", "dense regular connective tissue tendon", "tissue"),
    ("adipose_tissue", "بافت چربی", "adipose tissue", "tissue"),
    ("hyaline_cartilage", "غضروف شفاف", "hyaline cartilage", "tissue"),
    ("elastic_cartilage", "غضروف الاستیک", "elastic cartilage", "tissue"),
    ("fibrocartilage", "غضروف فیبری", "fibrocartilage", "tissue"),
    ("compact_bone", "استخوان متراکم", "compact bone with osteons", "tissue"),
    ("spongy_bone", "استخوان اسفنجی", "spongy cancellous bone", "tissue"),
    ("blood", "خون (گسترش خونی)", "blood smear with red blood cells", "tissue"),
    ("lymphoid_tissue", "بافت لنفاوی", "lymphoid tissue with lymphocytes", "tissue"),
    ("smooth_muscle", "عضله صاف", "smooth muscle", "tissue"),
    ("skeletal_muscle", "عضله اسکلتی", "skeletal muscle", "tissue"),
    ("cardiac_muscle", "عضله قلبی", "cardiac muscle", "tissue"),
    ("nervous_tissue", "بافت عصبی", "nervous tissue with neurons", "tissue"),
]

PROMPT_TEMPLATES = [
    "an H&E image of {}.",
    "a histology image of {}.",
    "a micrograph of {} tissue.",
    "histopathology of {}.",
    "{} under the microscope.",
]

# used to tell whether the upload is a microscope section at all
HISTOLOGY_PROMPTS = [
    "an H&E stained histology image.",
    "a microscopic image of a tissue section.",
    "a histopathology slide.",
    "a stained tissue section under a microscope.",
]
NON_HISTOLOGY_PROMPTS = [
    "a photo of a person.",
    "a photo of an animal.",
    "a photo of a landscape.",
    "a photo of an everyday object.",
    "a screenshot of text.",
    "a drawing or cartoon.",
    "a photo of food.",
]

_lock = threading.Lock()


def _defaults():
    return [{"key": k, "fa": fa, "en": en, "group": g} for k, fa, en, g in DEFAULT_CATALOG]


def load():
    if CATALOG_PATH.exists():
        try:
            data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except json.JSONDecodeError:
            pass
    return _defaults()


def save(entries):
    with _lock:
        tmp = CATALOG_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(CATALOG_PATH)


def by_key():
    return {e["key"]: e for e in load()}


def add(key, fa, en, group):
    key = key.strip().lower()
    if not KEY_RE.match(key):
        raise ValueError("کلید باید فقط حروف کوچک انگلیسی، عدد و _ باشد")
    if group not in GROUPS:
        raise ValueError("گروه نامعتبر است")
    if not fa.strip() or not en.strip():
        raise ValueError("نام فارسی و توضیح انگلیسی لازم است")
    entries = [e for e in load() if e["key"] != key]
    entries.append({"key": key, "fa": fa.strip(), "en": en.strip(), "group": group})
    save(entries)


def remove(key):
    entries = load()
    kept = [e for e in entries if e["key"] != key]
    if len(kept) == len(entries):
        raise KeyError(key)
    save(kept)


def reset():
    save(_defaults())
