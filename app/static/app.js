const $ = (s) => document.querySelector(s);
const fa = (n) => n.toLocaleString("fa-IR");
const pct = (p) => fa(Math.round(p * 1000) / 10) + "٪";

const MAX_FILES = 12;
let currentFiles = [];
let predictionIds = [];
let groups = [];

function toast(msg) {
  const t = document.createElement("div");
  t.className = "toast";
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 3500);
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  let body = null;
  try { body = await res.json(); } catch (_) {}
  if (!res.ok) throw new Error((body && body.detail) || "خطا در ارتباط با سرور");
  return body;
}

function fillLabelSelect(select) {
  select.innerHTML = groups
    .map((g) => `<optgroup label="${g.title}">` +
      g.labels.map((l) => `<option value="${l.label}">${l.name}</option>`).join("") +
      "</optgroup>")
    .join("");
}

async function loadStatus() {
  try {
    const s = await api("/api/status");
    groups = s.groups;
    $("#siteTitle").textContent = s.title;
    $("#maxMb").textContent = fa(s.max_upload_mb);
    if (!s.model_ready) {
      $("#modelWarn").textContent =
        "مدل تشخیص هنوز روی سرور قرار نگرفته است. مدیر سایت باید فایل‌های model.onnx و meta.json را در پوشه models قرار دهد.";
      $("#modelWarn").classList.remove("hidden");
    }
    if (s.engine === "foundation") {
      $("#engineInfo").textContent =
        `مدل پایه پاتولوژی فعال است. تعداد تصاویر تأییدشده در بانک: ${fa(s.bank_size)}`;
    } else if (s.engine === "classifier") {
      $("#engineInfo").textContent =
        "مدل تخصصی بافت روده بزرگ فعال است" + (s.accuracy ? ` (دقت ${pct(s.accuracy)})` : "");
    }
    $("#labelChips").innerHTML = groups
      .map((g) => `<p><strong>${g.title} (${fa(g.labels.length)} مورد):</strong></p>
        <div class="chips">${g.labels.map((l) => `<span class="chip">${l.name}</span>`).join("")}</div>`)
      .join("");
    fillLabelSelect($("#feedbackLabel"));
    fillLabelSelect($("#contributeLabel"));
  } catch (e) {
    toast(e.message);
  }
}

// tabs
document.querySelectorAll("[data-tab]").forEach((a) =>
  a.addEventListener("click", (e) => {
    e.preventDefault();
    document.querySelectorAll("main > section").forEach((s) => s.classList.add("hidden"));
    $("#tab-" + a.dataset.tab).classList.remove("hidden");
  })
);

// upload
const dz = $("#dropzone");
dz.addEventListener("click", () => $("#fileInput").click());
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
dz.addEventListener("drop", (e) => {
  e.preventDefault();
  dz.classList.remove("drag");
  pickFiles([...e.dataTransfer.files]);
});
$("#fileInput").addEventListener("change", (e) => pickFiles([...e.target.files]));
document.addEventListener("paste", (e) => {
  const items = [...(e.clipboardData?.items || [])].filter((i) => i.type.startsWith("image/"));
  if (items.length) pickFiles(items.map((i) => i.getAsFile()));
});

function isImage(f) {
  return f && (f.type.startsWith("image/") || /\.(tif|tiff)$/i.test(f.name));
}

function pickFiles(files) {
  files = files.filter(isImage);
  if (!files.length) { toast("لطفاً فایل تصویری انتخاب کنید"); return; }
  if (files.length > MAX_FILES) {
    toast(`حداکثر ${fa(MAX_FILES)} تصویر؛ فقط ${fa(MAX_FILES)} تصویر اول استفاده می‌شود`);
    files = files.slice(0, MAX_FILES);
  }
  currentFiles = files;
  const single = files.length === 1;
  $("#previewImg").classList.toggle("hidden", !single);
  $("#previewGrid").classList.toggle("hidden", single);
  $("#previewTitle").textContent = single ? "تصویر ارسالی" : `${fa(files.length)} تصویر از یک اسلاید`;
  if (single) {
    $("#previewImg").src = URL.createObjectURL(files[0]);
  } else {
    $("#previewGrid").innerHTML = files
      .map((f) => `<img src="${URL.createObjectURL(f)}" alt="">`).join("");
  }
  $("#workArea").classList.remove("hidden");
  $("#result").classList.add("hidden");
  $("#resultEmpty").classList.remove("hidden");
  dz.parentElement.classList.add("hidden");
}

$("#resetBtn").addEventListener("click", () => {
  currentFiles = [];
  predictionIds = [];
  $("#fileInput").value = "";
  $("#workArea").classList.add("hidden");
  dz.parentElement.classList.remove("hidden");
});

$("#analyzeBtn").addEventListener("click", async () => {
  if (!currentFiles.length) return;
  const multi = currentFiles.length > 1;
  const fd = new FormData();
  currentFiles.forEach((f) => fd.append(multi ? "files" : "file", f));
  $("#analyzeBtn").disabled = true;
  $("#resultEmpty").classList.add("hidden");
  $("#result").classList.add("hidden");
  $("#loading").classList.remove("hidden");
  try {
    if (multi) {
      const r = await api("/api/predict-multi", { method: "POST", body: fd });
      predictionIds = r.ids;
      renderResult(r.combined);
      renderPerImage(r.images);
    } else {
      const r = await api("/api/predict", { method: "POST", body: fd });
      predictionIds = [r.id];
      renderResult(r);
      $("#perImage").classList.add("hidden");
      $("#multiNote").classList.add("hidden");
    }
  } catch (e) {
    toast(e.message);
    $("#resultEmpty").classList.remove("hidden");
  } finally {
    $("#loading").classList.add("hidden");
    $("#analyzeBtn").disabled = false;
  }
});

function renderResult(r) {
  const alert = $("#resultAlert");
  alert.classList.add("hidden");
  if (r.not_histology) {
    alert.textContent =
      "به نظر می‌رسد این تصویر، تصویر میکروسکوپی بافت نیست. نتایج زیر احتمالاً معتبر نیستند.";
    alert.classList.remove("hidden");
  } else if (r.uncertain) {
    alert.textContent =
      "مطمئن نیستم. این بافت شبیه هیچ‌کدام از موارد شناخته‌شده نیست یا کیفیت تصویر کافی نیست. گزینه‌های زیر را فقط به‌عنوان حدس در نظر بگیرید.";
    alert.classList.remove("hidden");
  }
  const sys = (r.systems || [])[0];
  const systemFirst = sys && r.organ_uncertain;

  $("#groups").innerHTML = r.groups
    .map((g) => {
      const top = g.results[0];
      let head;
      if (g.key === "organ" && systemFirst) {
        // the exact organ is unclear but the body system is not
        head = `
        <div class="muted" style="font-size:.85rem">دستگاه بدن</div>
        <div class="name">${sys.name}</div>
        <div class="prob">احتمال: ${pct(sys.probability)} — اندام دقیق قطعی نیست؛ محتمل‌ترین: ${top.name} (${pct(top.probability)})</div>`;
      } else {
        head = `
        <div class="muted" style="font-size:.85rem">${g.title}</div>
        <div class="name">${top.name}</div>
        <div class="prob">احتمال: ${pct(top.probability)}</div>
        ${g.key === "organ" && sys ? `<div class="prob" style="font-size:.85rem">${sys.name}: ${pct(sys.probability)}</div>` : ""}`;
      }
      return `
      <div class="result-top">${head}
      </div>
      ${g.results.slice(1).map((x) => `
        <div class="bar-row">
          <div class="lbl"><span>${x.name}</span><b>${pct(x.probability)}</b></div>
          <div class="bar"><span style="width:0" data-w="${x.probability * 100}"></span></div>
        </div>`).join("")}
      <div style="height:14px"></div>`;
    })
    .join("");
  requestAnimationFrame(() =>
    document.querySelectorAll("#groups .bar span").forEach((s) => (s.style.width = s.dataset.w + "%"))
  );

  const p = r.groups[0].results[0].probability;
  let note;
  if (systemFirst) note = "اندام‌های این دستگاه زیر میکروسکوپ شبیه هم‌اند؛ برای تشخیص دقیق‌تر، تصویر با بزرگ‌نمایی کمتر یا چند تصویر از همین اسلاید بفرستید.";
  else if (p >= 0.7) note = "مدل با اطمینان بالا این تشخیص را داده است.";
  else if (p >= 0.4) note = "اطمینان مدل متوسط است؛ گزینه‌های بعدی را هم در نظر بگیرید.";
  else note = "اطمینان مدل پایین است.";
  $("#confNote").textContent =
    note + " اگر تشخیص درست نیست، با فرم زیر اصلاحش کنید تا سیستم یاد بگیرد. این نتیجه جنبه آموزشی دارد.";
  $("#feedbackLabel").value = r.groups[0].results[0].label;
  $("#result").classList.remove("hidden");
}

function renderPerImage(images) {
  $("#multiNote").textContent =
    `نتیجه ترکیبی ${fa(images.length)} تصویر. تصاویری که ساختار مشخص‌تری دارند، وزن بیشتری در نتیجه دارند.`;
  $("#multiNote").classList.remove("hidden");
  $("#perImageList").innerHTML = images
    .map((im, i) => {
      const g = im.result.groups;
      const sysTop = (im.result.systems || [])[0];
      const line = g.map((x) => x.key === "organ" && im.result.organ_uncertain && sysTop
        ? `دستگاه: <b>${sysTop.name}</b> ${pct(sysTop.probability)}`
        : `${x.title}: <b>${x.results[0].name}</b> ${pct(x.results[0].probability)}`).join(" — ");
      const src = currentFiles[i] ? URL.createObjectURL(currentFiles[i]) : "";
      return `<div class="per-row"><img src="${src}" alt=""><div>${line}</div></div>`;
    })
    .join("");
  $("#perImage").classList.remove("hidden");
}

$("#feedbackForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!predictionIds.length) return;
  const fd = new FormData(e.target);
  fd.append("prediction_ids", predictionIds.join(","));
  try {
    await api("/api/feedback", { method: "POST", body: fd });
    toast("ممنون! اصلاح شما برای بررسی ارسال شد");
    e.target.closest("details").open = false;
  } catch (err) { toast(err.message); }
});

$("#contributeForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const nl = $("#newLabel").value.trim();
  if (nl) fd.set("label", nl);
  if (!fd.get("label")) { toast("برچسب را مشخص کنید"); return; }
  try {
    await api("/api/contribute", { method: "POST", body: fd });
    toast("تصویر ارسال شد و پس از تأیید به بانک تصاویر اضافه می‌شود");
    e.target.reset();
  } catch (err) { toast(err.message); }
});

loadStatus();
