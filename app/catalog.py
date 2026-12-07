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
    # ---- organs: English text describes what the section looks like ----
    ("liver", "کبد", "liver with plates of polygonal hepatocytes, sinusoids, central veins and portal triads", "organ"),
    ("kidney", "کلیه", "kidney cortex with round glomeruli surrounded by proximal and distal convoluted tubules", "organ"),
    ("lung", "ریه", "lung with thin-walled alveoli, alveolar septa and bronchioles", "organ"),
    ("heart", "قلب", "heart myocardium with branching striated cardiac muscle fibers and intercalated discs", "organ"),
    ("stomach", "معده", "stomach mucosa with gastric pits and gastric glands containing parietal and chief cells", "organ"),
    ("small_intestine", "روده باریک", "small intestine with finger-like villi, crypts, enterocytes and goblet cells", "organ"),
    ("colon", "روده بزرگ", "colon mucosa with straight tubular crypts full of goblet cells and no villi", "organ"),
    ("appendix", "آپاندیس", "appendix with colonic crypts and abundant lymphoid follicles in the submucosa", "organ"),
    ("esophagus", "مری", "esophagus with thick non-keratinized stratified squamous epithelium and submucosal glands", "organ"),
    ("pancreas", "پانکراس (لوزالمعده)", "pancreas with basophilic serous acini and pale islets of Langerhans", "organ"),
    ("gallbladder", "کیسه صفرا", "gallbladder with folded mucosa lined by simple columnar epithelium and no glands", "organ"),
    ("salivary_gland", "غده بزاقی", "salivary gland with serous and mucous acini and striated ducts", "organ"),
    ("tongue", "زبان", "tongue with papillae on stratified squamous epithelium over interlacing skeletal muscle", "organ"),
    ("spleen", "طحال", "spleen with red pulp sinusoids and white pulp lymphoid nodules around central arterioles", "organ"),
    ("lymph_node", "گره لنفاوی", "lymph node with capsule, subcapsular sinus, cortical lymphoid follicles and medullary cords", "organ"),
    ("thymus", "تیموس", "thymus lobules with dark cortex, pale medulla and Hassall corpuscles", "organ"),
    ("tonsil", "لوزه", "palatine tonsil with crypts lined by stratified squamous epithelium and lymphoid follicles", "organ"),
    ("bone_marrow", "مغز استخوان", "bone marrow with hematopoietic cells, megakaryocytes and fat cells between bone trabeculae", "organ"),
    ("thyroid", "تیروئید", "thyroid gland with round follicles lined by cuboidal cells and filled with pink colloid", "organ"),
    ("parathyroid", "پاراتیروئید", "parathyroid gland with sheets of chief cells and oxyphil cells", "organ"),
    ("adrenal", "غده فوق کلیوی", "adrenal gland with layered cortex zones and central medulla", "organ"),
    ("pituitary", "هیپوفیز", "pituitary gland with acidophils, basophils and chromophobes in the anterior lobe", "organ"),
    ("cerebrum", "مغز (قشر مخ)", "cerebral cortex grey matter with pyramidal neurons and glial cells in neuropil", "organ"),
    ("cerebellum", "مخچه", "cerebellum with molecular layer, Purkinje cell layer and dense granular layer", "organ"),
    ("spinal_cord", "نخاع", "spinal cord cross section with butterfly-shaped grey matter, motor neurons and white matter", "organ"),
    ("peripheral_nerve", "عصب محیطی", "peripheral nerve with wavy axons, Schwann cells, perineurium and epineurium", "organ"),
    ("skin", "پوست", "skin with keratinized stratified squamous epidermis, dermis, hair follicles and sweat glands", "organ"),
    ("breast", "پستان", "breast with terminal duct lobular units, ducts and fibrous and fatty stroma", "organ"),
    ("trachea", "نای", "trachea with pseudostratified ciliated epithelium, seromucous glands and hyaline cartilage ring", "organ"),
    ("bladder", "مثانه", "urinary bladder with transitional epithelium urothelium and thick smooth muscle wall", "organ"),
    ("ureter", "میزنای", "ureter with star-shaped lumen lined by urothelium and smooth muscle layers", "organ"),
    ("prostate", "پروستات", "prostate with irregular glands, corpora amylacea and fibromuscular stroma", "organ"),
    ("testis", "بیضه", "testis with seminiferous tubules containing spermatogonia, spermatocytes, spermatids and Leydig cells", "organ"),
    ("epididymis", "اپیدیدیم", "epididymis with tubules lined by pseudostratified columnar epithelium with stereocilia and sperm", "organ"),
    ("ovary", "تخمدان", "ovary with cellular stroma, primordial follicles, developing follicles and corpus luteum", "organ"),
    ("uterus", "رحم", "uterus with endometrial glands in stroma over thick myometrium smooth muscle", "organ"),
    ("fallopian_tube", "لوله رحمی", "fallopian tube with highly branched mucosal folds lined by ciliated columnar epithelium", "organ"),
    ("placenta", "جفت", "placenta with chorionic villi covered by syncytiotrophoblast and fetal blood vessels", "organ"),
    ("artery", "شریان", "muscular artery wall with tunica intima, internal elastic lamina, thick media and adventitia", "organ"),
    ("vein", "ورید", "vein with thin wall, wide irregular lumen and thick adventitia", "organ"),
    ("eye", "چشم (شبکیه)", "retina with layered photoreceptors, nuclear layers and ganglion cell layer", "organ"),
    ("bone", "استخوان", "bone with osteons, Haversian canals, lamellae and osteocytes in lacunae", "organ"),
    ("epiglottis", "اپی‌گلوت", "epiglottis with an elastic cartilage core covered by stratified squamous epithelium", "organ"),
    ("peritoneum", "صفاق", "peritoneum with flat mesothelium over loose connective tissue and fat", "organ"),
    ("umbilical_cord", "بند ناف", "umbilical cord with gelatinous Wharton jelly and thick-walled umbilical vessels", "organ"),
    ("vagina", "واژن", "vagina with non-keratinized stratified squamous epithelium over dense lamina propria", "organ"),
    ("cervix", "دهانه رحم", "uterine cervix with mucinous endocervical glands and squamous ectocervix", "organ"),
    # ---- basic tissue types ----
    ("simple_squamous_epithelium", "اپی‌تلیوم سنگفرشی ساده", "simple squamous epithelium with a single layer of flat cells", "tissue"),
    ("simple_cuboidal_epithelium", "اپی‌تلیوم مکعبی ساده", "simple cuboidal epithelium with one layer of cube-shaped cells", "tissue"),
    ("simple_columnar_epithelium", "اپی‌تلیوم استوانه‌ای ساده", "simple columnar epithelium with one layer of tall cells and basal nuclei", "tissue"),
    ("pseudostratified_epithelium", "اپی‌تلیوم مطبق کاذب", "pseudostratified ciliated columnar epithelium with nuclei at different heights", "tissue"),
    ("stratified_squamous_epithelium", "اپی‌تلیوم سنگفرشی مطبق", "stratified squamous epithelium with many layers flattening toward the surface", "tissue"),
    ("transitional_epithelium", "اپی‌تلیوم انتقالی", "transitional epithelium urothelium with dome-shaped umbrella cells", "tissue"),
    ("glandular_tissue", "بافت غده‌ای", "glandular tissue with secretory acini and ducts", "tissue"),
    ("loose_connective_tissue", "بافت همبند سست", "loose areolar connective tissue with scattered fibers, fibroblasts and ground substance", "tissue"),
    ("dense_connective_tissue", "بافت همبند متراکم", "dense regular connective tissue with parallel collagen fibers and fibroblasts like tendon", "tissue"),
    ("adipose_tissue", "بافت چربی", "adipose tissue with large empty fat cells and thin rims of cytoplasm", "tissue"),
    ("hyaline_cartilage", "غضروف شفاف", "hyaline cartilage with chondrocytes in lacunae within glassy matrix", "tissue"),
    ("elastic_cartilage", "غضروف الاستیک", "elastic cartilage with chondrocytes and dark elastic fibers in the matrix", "tissue"),
    ("fibrocartilage", "غضروف فیبری", "fibrocartilage with rows of chondrocytes between dense collagen bundles", "tissue"),
    ("compact_bone", "استخوان متراکم", "compact bone with osteons, Haversian canals and concentric lamellae", "tissue"),
    ("spongy_bone", "استخوان اسفنجی", "spongy cancellous bone with thin trabeculae and marrow spaces", "tissue"),
    ("blood", "خون", "red blood cells, packed in a vessel lumen or spread in a blood smear", "tissue"),
    ("blood_vessel", "رگ خونی", "blood vessel with a thin endothelial lining and red blood cells in the lumen", "tissue"),
    ("lymphoid_tissue", "بافت لنفاوی", "lymphoid tissue densely packed with small round lymphocytes", "tissue"),
    ("smooth_muscle", "عضله صاف", "smooth muscle with spindle-shaped cells and central cigar-shaped nuclei", "tissue"),
    ("skeletal_muscle", "عضله اسکلتی", "skeletal muscle with long striated fibers and peripheral nuclei", "tissue"),
    ("cardiac_muscle", "عضله قلبی", "cardiac muscle with branching striated fibers, central nuclei and intercalated discs", "tissue"),
    ("nervous_tissue", "بافت عصبی", "nervous tissue with neurons, axons and glial cells", "tissue"),
]

PROMPT_TEMPLATES = [
    "an H&E image of {}.",
    "a histology image of {}.",
    "a light micrograph showing {}.",
    "{}.",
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


def _read_overrides():
    """Saved file holds only the admin's changes: added/edited entries and
    removed default keys. Built-in entries therefore pick up improvements
    shipped in later versions."""
    if not CATALOG_PATH.exists():
        return {"custom": [], "removed": []}
    try:
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"custom": [], "removed": []}
    if isinstance(data, list):  # older format: full list of entries
        defaults = {e["key"]: e for e in _defaults()}
        keys = {e["key"] for e in data}
        return {
            "custom": [e for e in data if e["key"] not in defaults],
            "removed": [k for k in defaults if k not in keys],
        }
    return {"custom": data.get("custom", []), "removed": data.get("removed", [])}


def _write_overrides(overrides):
    with _lock:
        tmp = CATALOG_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(overrides, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(CATALOG_PATH)


def load():
    ov = _read_overrides()
    custom = {e["key"]: e for e in ov["custom"]}
    removed = set(ov["removed"])
    entries = [custom.pop(e["key"], e) for e in _defaults() if e["key"] not in removed]
    return entries + list(custom.values())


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
    ov = _read_overrides()
    ov["custom"] = [e for e in ov["custom"] if e["key"] != key]
    ov["custom"].append({"key": key, "fa": fa.strip(), "en": en.strip(), "group": group})
    ov["removed"] = [k for k in ov["removed"] if k != key]
    _write_overrides(ov)


def remove(key):
    if key not in by_key():
        raise KeyError(key)
    ov = _read_overrides()
    ov["custom"] = [e for e in ov["custom"] if e["key"] != key]
    if key in {e["key"] for e in _defaults()} and key not in ov["removed"]:
        ov["removed"].append(key)
    _write_overrides(ov)


def reset():
    if CATALOG_PATH.exists():
        CATALOG_PATH.unlink()


# ---------- body systems ----------
# Organs that look alike under the microscope mostly belong to the same body
# system, so when the exact organ is uncertain the system is still a useful,
# reliable answer.

SYSTEMS = {
    "digestive": "دستگاه گوارش",
    "female_reproductive": "دستگاه تناسلی زنانه",
    "male_reproductive": "دستگاه تناسلی مردانه",
    "urinary": "دستگاه ادراری",
    "respiratory": "دستگاه تنفس",
    "cardiovascular": "دستگاه قلب و عروق",
    "lymphoid": "دستگاه لنفاوی و ایمنی",
    "endocrine": "غدد درون‌ریز",
    "nervous": "دستگاه عصبی و حواس",
    "integumentary": "پوست و ضمائم",
    "musculoskeletal": "دستگاه اسکلتی",
}

ORGAN_SYSTEM = {
    "esophagus": "digestive", "stomach": "digestive", "small_intestine": "digestive",
    "colon": "digestive", "appendix": "digestive", "liver": "digestive",
    "pancreas": "digestive", "gallbladder": "digestive", "salivary_gland": "digestive",
    "tongue": "digestive", "peritoneum": "digestive",
    "ovary": "female_reproductive", "uterus": "female_reproductive",
    "fallopian_tube": "female_reproductive", "cervix": "female_reproductive",
    "vagina": "female_reproductive", "placenta": "female_reproductive",
    "umbilical_cord": "female_reproductive",
    "testis": "male_reproductive", "epididymis": "male_reproductive",
    "prostate": "male_reproductive",
    "kidney": "urinary", "ureter": "urinary", "bladder": "urinary",
    "lung": "respiratory", "trachea": "respiratory", "epiglottis": "respiratory",
    "heart": "cardiovascular", "artery": "cardiovascular", "vein": "cardiovascular",
    "spleen": "lymphoid", "lymph_node": "lymphoid", "thymus": "lymphoid",
    "tonsil": "lymphoid", "bone_marrow": "lymphoid",
    "thyroid": "endocrine", "parathyroid": "endocrine", "adrenal": "endocrine",
    "pituitary": "endocrine",
    "cerebrum": "nervous", "cerebellum": "nervous", "spinal_cord": "nervous",
    "peripheral_nerve": "nervous", "eye": "nervous",
    "skin": "integumentary", "breast": "integumentary",
    "bone": "musculoskeletal",
}

SYSTEM_CONFIDENT = 0.6


def system_of(organ_key):
    entry = by_key().get(organ_key, {})
    return entry.get("system") or ORGAN_SYSTEM.get(organ_key)


def summarize_systems(organ_probs):
    """organ key -> probability (all organs) => ranked body systems."""
    totals = {}
    for key, p in organ_probs.items():
        system = system_of(key)
        if system:
            totals[system] = totals.get(system, 0.0) + p
    ranked = sorted(totals.items(), key=lambda kv: -kv[1])
    return [{"key": k, "name": SYSTEMS.get(k, k), "probability": round(v, 4)} for k, v in ranked]


def attach_systems(result, organ_probs):
    """Adds the body-system answer and softens 'uncertain' when the system is
    clear even though the exact organ is not."""
    systems = summarize_systems(organ_probs)
    if not systems:
        return result
    result["systems"] = systems[:3]
    top = systems[0]
    result["system_confident"] = top["probability"] >= SYSTEM_CONFIDENT
    if result.get("uncertain") and result["system_confident"]:
        result["uncertain"] = False
        result["organ_uncertain"] = True
    return result
