# هیستواسکوپ — سامانه تشخیص هوشمند بافت میکروسکوپی

کاربر تصویر میکروسکوپی برش بافت را آپلود می‌کند و سامانه محتمل‌ترین انواع بافت را با درصد احتمال نشان می‌دهد. اساتید و دانشجوها می‌توانند تشخیص‌های اشتباه را اصلاح کنند یا تصاویر برچسب‌دار جدید بفرستند. مدیر این نمونه‌ها را تأیید می‌کند و از آن‌ها در آموزش دوره بعدی مدل استفاده می‌شود.

## ساختار پروژه

```
histoscope/
├── app/                  سرور وب (FastAPI) + رابط کاربری
│   ├── main.py           مسیرها و API
│   ├── classifier.py     اجرای مدل با ONNX Runtime (بدون نیاز به GPU)
│   ├── labels.py         نام فارسی کلاس‌ها
│   ├── db.py             پایگاه داده SQLite
│   └── static/           صفحه اصلی و پنل مدیریت
├── models/               محل قرار دادن model.onnx و meta.json
├── training/             آماده‌سازی داده و آموزش مدل
├── deploy/               تنظیمات nginx و systemd
├── passenger_wsgi.py     ورودی برای هاست cPanel/DirectAdmin
├── Dockerfile, docker-compose.yml
└── .env.example
```

---

## موتورهای تشخیص

سامانه دو موتور دارد و به‌طور خودکار بهترینِ موجود را استفاده می‌کند:

1. **مدل پایه پاتولوژی (QuiltNet) — موتور اصلی.** مدلی که روی میلیون‌ها تصویر پاتولوژی آموزش دیده و بدون آموزش اضافه، بیش از ۴۰ اندام و ۲۰ نوع بافت پایه را تشخیص می‌دهد. نتیجه در دو بخش «اندام» و «نوع بافت» نمایش داده می‌شود. اگر تصویر اصلاً تصویر بافت نباشد یا مدل مطمئن نباشد، به کاربر هشدار می‌دهد.
   - **افزودن اندام یا بافت جدید:** از پنل مدیریت، بخش «فهرست اندام‌ها و بافت‌ها». مورد جدید بلافاصله قابل تشخیص است.
   - **بانک تصاویر:** هر تصویری که مدیر تأیید کند به بانک اضافه می‌شود و در تشخیص‌های بعدی اثر می‌گذارد. هرچه تصاویر تأییدشده بیشتر شود، دقت بالاتر می‌رود.
   - نیاز: حداقل ۳ گیگابایت رم.
2. **مدل تخصصی روده بزرگ (۹ کلاس) — پشتیبان.** اگر مدل پایه نصب نباشد، از این مدل استفاده می‌شود (بخش «آموزش مدل» در پایین).

### پر کردن بانک با تصاویر مرجع (افزایش دقت تشخیص اندام)

این دستور دیتاست عمومی NuInsSeg (۶۶۵ تصویر از ۳۱ اندام انسان و موش، مجوز CC BY 4.0، حدود ۱٫۶ گیگابایت) را دانلود می‌کند، تصاویر بافت را برای هر اندام به بانک اضافه می‌کند و سرویس را ری‌استارت می‌کند:

```bash
sudo histoscope seed-bank
```

اگر سرور نتوانست فایل را دانلود کند، `NuInsSeg.zip` را از https://zenodo.org/records/10518968 با مرورگر دانلود کنید، با WinSCP در پوشه `/tmp` سرور قرار دهید و:

```bash
sudo histoscope seed-bank --zip /tmp/NuInsSeg.zip
```

### تصاویر مرجع بافت سالم از GTEx (۴۰ ناحیه بدن)

این دستور از پروژه GTEx (بیش از ۲۵ هزار اسلاید بافت سالم انسان، مجوز CC BY) برای حدود ۳۰ اندام و بافت، از هر کدام ۱۲ اسلاید از اهداکنندگان مختلف انتخاب می‌کند و از هر اسلاید چند تکه تصویر در دو بزرگ‌نمایی (حدود ۱۰x و ۲۰x) برمی‌دارد. اسلایدها دانلود کامل نمی‌شوند؛ فقط بخش‌های لازم از شبکه خوانده می‌شود.

اول یک تست کوچک (یک اسلاید از تیروئید و پروستات):

```bash
sudo histoscope seed-gtex --test
```

اگر تست موفق بود، اجرای کامل (حدود ۳۰ تا ۶۰ دقیقه):

```bash
sudo histoscope seed-gtex
```

در پایان، دقت اندازه‌گیری‌شده روی تصاویری که کنار گذاشته شده‌اند نمایش داده می‌شود. همین عدد در پنل مدیریت هم دیده می‌شود.

برای افزودن تصاویر با بزرگ‌نمایی حدود ۴۰x (از اسلایدهای جدید، بدون تکرار اسلایدهای قبلی):

```bash
sudo histoscope seed-gtex --scales 0.25 --patches 4
```

پس از هر بار افزودن تصویر، فقط تصاویر جدید به بانک اضافه می‌شوند. برای ساخت کامل بانک از اول:

```bash
sudo histoscope rebuild-bank
```

### دیتاست تکمیلی (همه منابع با یک دستور)

```bash
sudo histoscope seed-all
```

این دستور به ترتیب اجرا می‌کند و در پایان فقط یک بار بانک را به‌روز می‌کند:

1. GTEx: ۱۸ اسلاید جدید برای هر اندام، در پنج بزرگ‌نمایی ۲٫۵x تا ۴۰x
2. TCGA: بافت سالم کنار تومور از ده‌ها بیمارستان (۱۸ اندام، بیشتر برش منجمد)؛ اسلایدهای توموری هرگز استفاده نمی‌شوند
3. ADPv2: انواع بافت (اپی‌تلیوم، غدد، بافت لنفاوی، عضله صاف، عصب، همبند، خون، رگ، چربی) — مجوز CC BY-NC 4.0، فقط استفاده غیرتجاری
4. عضله قلبی و بافت عصبی از تصاویر قلب و عصب

پیش از هر مرحله فضای دیسک بررسی می‌شود. کل اجرا چند ساعت طول می‌کشد و سایت فقط در مرحله آخر (به‌روزرسانی بانک) متوقف است؛ بهتر است شب اجرا شود.

هر منبع جداگانه هم قابل اجراست: `seed-gtex`، `seed-tcga`، `seed-adp`. برای بررسی ساختار برچسب‌های ADPv2 پیش از وارد کردن:

```bash
sudo histoscope seed-adp --inspect
```

### تشخیص با چند تصویر از یک اسلاید

در صفحه اصلی می‌توان تا ۱۲ تصویر را با هم انتخاب کرد. سامانه برای هر تصویر جداگانه تشخیص می‌دهد و نتیجه‌ها را ترکیب می‌کند؛ تصاویری که ساختار مشخص‌تری دارند وزن بیشتری می‌گیرند. این کار برای تصاویر با بزرگ‌نمایی بالا که هر کدام بخش کوچکی از بافت را نشان می‌دهند، دقت تشخیص اندام را به‌طور محسوسی بالا می‌برد. اصلاح تشخیص هم برای همه تصاویر آن اسلاید ثبت می‌شود.

### موتور تصویر Hibou-B (بیشترین دقت)

Hibou-B (شرکت HistAI، مجوز Apache 2.0) یک مدل تخصصی پاتولوژی است که روی بیش از یک میلیون اسلاید (شامل رنگ‌آمیزی‌های غیر از H&E و سیتولوژی) آموزش دیده. اگر نصب باشد، بانک تصاویر و طبقه‌بند از ویژگی‌های آن استفاده می‌کنند و دقت تشخیص اندام بالاتر می‌رود.

دانلود آن به یک حساب رایگان Hugging Face نیاز دارد:

1. در https://huggingface.co ثبت‌نام و وارد شوید.
2. صفحه https://huggingface.co/histai/hibou-b را باز کنید و شرایط را بپذیرید.
3. در https://huggingface.co/settings/tokens یک توکن از نوع **Read** بسازید و کپی کنید.

سپس روی سرور (توکن را می‌پرسد و بانک را هم دوباره می‌سازد):

```bash
sudo histoscope fetch-hibou
```

### آموزش تطبیقی Hibou-B (Colab)

نوت‌بوک `training/finetune_hibou.ipynb` بانک تصاویر را از سرور می‌گیرد، چند لایه آخر Hibou-B را با شبیه‌سازی تغییر رنگ‌آمیزی، تاری و بزرگ‌نمایی آموزش می‌دهد و دقت قبل و بعد را روی همان اسلایدهای آزمونِ سرور مقایسه می‌کند. اگر بهتر بود، بسته را دانلود کنید، با WinSCP در `/tmp` سرور بگذارید و:

```bash
sudo histoscope install-finetuned /tmp/histoscope_finetuned.zip
```

بانک قبلی نگه داشته می‌شود. برای برگشت:

```bash
sudo histoscope use-original-encoder
```

### نصب مدل پایه روی سروری که قبلاً نصب شده

```bash
sudo histoscope update
```

```bash
sudo histoscope install-ai
```

```bash
sudo histoscope fetch-model
```

اگر سرور نتوانست مدل را دانلود کند (مثلاً به خاطر محدودیت دسترسی به Hugging Face)، فایل را با مرورگر (و در صورت نیاز با VPN) دانلود کنید:

```
https://huggingface.co/wisdomik/QuiltNet-B-32/resolve/main/open_clip_pytorch_model.bin
```

و با WinSCP در این مسیر قرار دهید:

```
/opt/histoscope/models/quiltnet/open_clip_pytorch_model.bin
```

سپس:

```bash
sudo chown -R histoscope:histoscope /opt/histoscope/models
```

```bash
sudo histoscope restart
```

---

## افزودن تصاویر خودتان

برای هر برچسب یک پوشه بسازید و تصاویر را داخلش بگذارید. اسم پوشه می‌تواند کلید انگلیسی برچسب باشد (`liver`) یا اسم فارسی آن (`کبد`). عکس گوشی از چشمی میکروسکوپ و تصویر اسکن‌شده هر دو قابل استفاده‌اند.

```
my_images/
    کبد/
    کلیه/
    smooth_muscle/
```

کل پوشه را zip کنید، فایل را به `/tmp` سرور بفرستید و این دستور را اجرا کنید:

```
sudo histoscope import /tmp/my_images.zip
```

تصاویر تکراری خودبه‌خود کنار گذاشته می‌شوند و بانک تصاویر به‌روز می‌شود. برای دیدن اسم همهٔ برچسب‌ها:

```
sudo histoscope import --list
```

## مرحله ۱: آموزش مدل (یک بار، روی Google Colab)

آموزش مدل به GPU نیاز دارد و Colab آن را رایگان در اختیارتان می‌گذارد.

1. فایل `training/histoscope_training.ipynb` را در [colab.research.google.com](https://colab.research.google.com) باز کنید (File → Upload notebook).
2. از منوی Runtime → Change runtime type گزینه **T4 GPU** را انتخاب کنید.
3. پوشه `training` را فشرده کنید و وقتی نوت‌بوک خواست، آپلودش کنید. بعد همه سلول‌ها را به ترتیب اجرا کنید.
4. در پایان فایل `histoscope_model.zip` دانلود می‌شود که `model.onnx` و `meta.json` داخلش هست.
5. این دو فایل را در پوشه `models/` پروژه بگذارید.

به‌طور پیش‌فرض داده‌ها از دیتاست عمومی **NCT-CRC-HE-100K** دانلود می‌شوند (۹ کلاس بافتی، مجوز CC BY 4.0). با پیش‌فرض ۳۰۰۰ تصویر برای هر کلاس، آموزش روی Colab حدود ۲۰ تا ۴۰ دقیقه طول می‌کشد.

### استفاده از دیتاست‌های دیگر (مثلاً ۱۵ اندام UCF-MultiOrgan-Path)

هر دیتاستی که به شکل «یک پوشه برای هر کلاس» باشد قابل استفاده است:

```
my_dataset/
├── liver/    *.png
├── kidney/   *.png
└── lung/     *.png
```

```bash
python prepare_data.py --source folder --root my_dataset --per-class 3000
```

نام فارسی کلاس‌های جدید را می‌توانید در فایل `models/labels_fa.json` تعریف کنید:

```json
{"liver": "کبد", "kidney": "کلیه"}
```

### آموزش مجدد با تصاویر تأییدشده کاربران

از پنل مدیریت روی «دانلود تصاویر تأییدشده» بزنید، فایل zip را در Colab باز کنید و هنگام آماده‌سازی داده `--extra approved` را اضافه کنید. بعد از آموزش، فایل‌های جدید مدل را در `models/` جایگزین کنید و در پنل مدیریت روی «بارگذاری مجدد مدل» بزنید.

---

## مرحله ۲-الف: راه‌اندازی روی سرور مجازی (VPS) — روش توصیه‌شده

راهنمای زیر برای Ubuntu 22.04 یا 24.04 (یا Debian 11 به بعد) است.

### نصب خودکار با یک دستور (توصیه‌شده)

اول در پنل دامنه یک رکورد **A** برای دامنه و `www` بسازید که به IP سرور اشاره کند. بعد روی سرور:

```bash
git clone https://github.com/amor7/anilogy.git /opt/histoscope
```

```bash
sudo bash /opt/histoscope/install.sh --domain yourdomain.com --email you@example.com
```

اسکریپت رمز پنل مدیریت را از شما می‌پرسد و بقیه کارها را خودش انجام می‌دهد: نصب پیش‌نیازها، ساخت محیط پایتون، ساخت سرویس systemd (که بعد از ریستارت سرور خودکار بالا می‌آید)، تنظیم nginx، گرفتن گواهی SSL رایگان و باز کردن پورت‌ها در فایروال.

بدون دامنه (روی IP سرور):

```bash
sudo bash /opt/histoscope/install.sh
```

بعد از نصب، فایل‌های مدل را در `/opt/histoscope/models/` قرار دهید و سرویس را ری‌استارت کنید:

```bash
sudo histoscope restart
```

### دستورهای مدیریت

| دستور | کار |
|---|---|
| `sudo histoscope status` | وضعیت سرویس |
| `sudo histoscope restart` | ری‌استارت |
| `sudo histoscope logs` | مشاهده لاگ‌ها |
| `sudo histoscope update` | دریافت آخرین نسخه از گیت‌هاب و ری‌استارت |
| `sudo histoscope backup` | پشتیبان از داده‌ها، مدل و تنظیمات |
| `sudo histoscope restore FILE` | بازگردانی از فایل پشتیبان |
| `sudo histoscope password` | تغییر رمز پنل مدیریت |
| `sudo histoscope uninstall` | حذف برنامه |

### حذف کامل

```bash
sudo bash /opt/histoscope/uninstall.sh
```

می‌پرسد که داده‌ها هم پاک شوند یا نه. اگر نگه دارید، از آن‌ها پشتیبان در `/root` ساخته می‌شود. برای حذف همه‌چیز بدون سؤال:

```bash
sudo bash /opt/histoscope/uninstall.sh --purge
```

---

### روش جایگزین ۱: با Docker

نصب Docker:

```bash
curl -fsSL https://get.docker.com | sudo sh
```

پروژه را در `/var/www/histoscope` قرار دهید (با scp، git یا SFTP). بعد:

```bash
cd /var/www/histoscope
```

```bash
cp .env.example .env
```

```bash
nano .env
```

(رمز مدیر و SECRET_KEY را عوض کنید.)

```bash
sudo docker compose up -d --build
```

### روش جایگزین ۲: نصب دستی

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip nginx
```

```bash
cd /var/www/histoscope
```

```bash
python3 -m venv venv
```

```bash
venv/bin/pip install -r requirements.txt
```

```bash
cp .env.example .env && nano .env
```

```bash
sudo chown -R www-data:www-data /var/www/histoscope
```

```bash
sudo cp deploy/histoscope.service /etc/systemd/system/
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now histoscope
```

### اتصال دامنه با nginx و فعال‌سازی HTTPS

اول در پنل دامنه، یک رکورد **A** برای دامنه و `www` بسازید که به IP سرور اشاره کند.

```bash
sudo apt install -y nginx certbot python3-certbot-nginx
```

```bash
sudo cp /var/www/histoscope/deploy/nginx.conf /etc/nginx/sites-available/histoscope
```

```bash
sudo nano /etc/nginx/sites-available/histoscope
```

(به جای `example.com` دامنه خودتان را بنویسید.)

```bash
sudo ln -s /etc/nginx/sites-available/histoscope /etc/nginx/sites-enabled/
```

```bash
sudo nginx -t && sudo systemctl reload nginx
```

```bash
sudo certbot --nginx -d yourdomain.com -d www.yourdomain.com
```

حالا سایت روی `https://yourdomain.com` بالاست و پنل مدیریت روی `https://yourdomain.com/admin`.

---

## مرحله ۲-ب: راه‌اندازی روی هاست اشتراکی (cPanel / DirectAdmin)

هاست شما باید قابلیت **Setup Python App** (پایتون ۳.۹ یا بالاتر) داشته باشد. قبل از خرید، از پشتیبانی هاست بپرسید.

1. فایل‌های پروژه را (به جز پوشه `training`) در پوشه‌ای مثل `~/histoscope` آپلود کنید.
2. در cPanel وارد **Setup Python App** شوید و روی **Create Application** بزنید:
   - Python version: جدیدترین نسخه موجود
   - Application root: `histoscope`
   - Application URL: دامنه شما
   - Application startup file: `passenger_wsgi.py`
   - Application Entry point: `application`
3. روی Create بزنید. دستور فعال‌سازی محیط مجازی بالای صفحه نمایش داده می‌شود. آن را کپی کنید و در **Terminal** خود cPanel اجرا کنید. بعد:

```bash
cd ~/histoscope
```

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env
```

4. فایل `.env` را با File Manager ویرایش کنید و رمز مدیر را عوض کنید.
5. در صفحه Setup Python App روی **Restart** بزنید.

**نکته‌های هاست اشتراکی:**
- اجرای مدل روی هاست اشتراکی کندتر است (هر تشخیص چند ثانیه) و بعضی هاست‌ها به خاطر محدودیت رم، نصب `onnxruntime` را اجازه نمی‌دهند. اگر نصب با خطا مواجه شد یا سایت کند بود، سرور مجازی را انتخاب کنید.
- حداقل رم پیشنهادی: ۱ گیگابایت.

---

## اجرا روی کامپیوتر خودتان (برای تست)

```bash
pip install -r requirements.txt
```

```bash
uvicorn app.main:app --reload
```

بعد آدرس `http://127.0.0.1:8000` را در مرورگر باز کنید.

---

## امنیت

- حتماً `ADMIN_PASSWORD` و `SECRET_KEY` را در فایل `.env` عوض کنید.
- برای ساخت SECRET_KEY تصادفی:

```bash
python3 -c "import secrets; print(secrets.token_hex(32))"
```

- از پوشه `data/` (پایگاه داده و تصاویر آپلودی) به‌طور منظم نسخه پشتیبان بگیرید.

## منابع داده

- Kather, J. N., Halama, N., & Marx, A. (2018). *100,000 histological images of human colorectal cancer and healthy tissue*. Zenodo. https://doi.org/10.5281/zenodo.1214456 (CC BY 4.0)
- UCF-MultiOrgan-Path — دیتاست ۱۵ اندام برای تشخیص اندام (medRxiv 2024)
- ADPv2 — اطلس پاتولوژی دیجیتال، Zenodo
- Yang et al. (2025). *ADPv2*. https://zenodo.org/records/15307021 (CC BY-NC 4.0)
- The Cancer Genome Atlas (TCGA), نمونه‌های بافت سالم، از طریق NCI Imaging Data Commons
- GTEx Consortium (2020). Science 369. تصاویر از NCI Imaging Data Commons (مجوز CC BY)
- Mahbod et al. (2024). *NuInsSeg*. Scientific Data 11, 295. https://doi.org/10.1038/s41597-024-03117-2 (CC BY 4.0)
- Nechaev et al. (2024). *Hibou: A Family of Foundational Vision Transformers for Pathology*. مدل Hibou-B، مجوز Apache 2.0
- Ikezogwo et al. (2023). *Quilt-1M: One Million Image-Text Pairs for Histopathology*. مدل QuiltNet-B-32، مجوز MIT

> این سامانه یک ابزار آموزشی است و جایگزین تشخیص پاتولوژیست نیست.
