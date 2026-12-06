const $ = (s) => document.querySelector(s);
const fa = (n) => n.toLocaleString("fa-IR");
const pct = (p) => fa(Math.round(p * 1000) / 10) + "٪";

let currentFile = null;
let predictionId = null;
let labels = [];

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
  select.innerHTML = labels
    .map((l) => `<option value="${l.label}">${l.name} (${l.label})</option>`)
    .join("");
}

async function loadStatus() {
  try {
    const s = await api("/api/status");
    labels = s.labels;
    $("#siteTitle").textContent = s.title;
    $("#maxMb").textContent = fa(s.max_upload_mb);
    if (!s.model_ready) {
      $("#modelWarn").textContent =
        "مدل تشخیص هنوز روی سرور قرار نگرفته است. مدیر سایت باید فایل‌های model.onnx و meta.json را در پوشه models قرار دهد.";
      $("#modelWarn").classList.remove("hidden");
    }
    $("#accuracy").textContent = s.accuracy ? pct(s.accuracy) : "—";
    $("#labelChips").innerHTML = labels
      .map((l) => `<span class="chip">${l.name}</span>`).join("") || "<span class='muted'>—</span>";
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
  if (e.dataTransfer.files[0]) pickFile(e.dataTransfer.files[0]);
});
$("#fileInput").addEventListener("change", (e) => e.target.files[0] && pickFile(e.target.files[0]));
document.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) pickFile(item.getAsFile());
});

function pickFile(file) {
  if (!file.type.startsWith("image/") && !/\.(tif|tiff)$/i.test(file.name)) {
    toast("لطفاً یک فایل تصویری انتخاب کنید");
    return;
  }
  currentFile = file;
  $("#previewImg").src = URL.createObjectURL(file);
  $("#workArea").classList.remove("hidden");
  $("#result").classList.add("hidden");
  $("#resultEmpty").classList.remove("hidden");
  dz.parentElement.classList.add("hidden");
}

$("#resetBtn").addEventListener("click", () => {
  currentFile = null;
  predictionId = null;
  $("#fileInput").value = "";
  $("#workArea").classList.add("hidden");
  dz.parentElement.classList.remove("hidden");
});

$("#analyzeBtn").addEventListener("click", async () => {
  if (!currentFile) return;
  const fd = new FormData();
  fd.append("file", currentFile);
  $("#analyzeBtn").disabled = true;
  $("#resultEmpty").classList.add("hidden");
  $("#result").classList.add("hidden");
  $("#loading").classList.remove("hidden");
  try {
    const r = await api("/api/predict", { method: "POST", body: fd });
    predictionId = r.id;
    renderResult(r.results);
  } catch (e) {
    toast(e.message);
    $("#resultEmpty").classList.remove("hidden");
  } finally {
    $("#loading").classList.add("hidden");
    $("#analyzeBtn").disabled = false;
  }
});

function renderResult(results) {
  const top = results[0];
  $("#topName").textContent = top.name;
  $("#topProb").textContent = "احتمال: " + pct(top.probability);
  $("#bars").innerHTML = results
    .map((r) => `
      <div class="bar-row">
        <div class="lbl"><span>${r.name} <code>${r.label}</code></span><b>${pct(r.probability)}</b></div>
        <div class="bar"><span style="width:0" data-w="${r.probability * 100}"></span></div>
      </div>`)
    .join("");
  requestAnimationFrame(() =>
    document.querySelectorAll(".bar span").forEach((s) => (s.style.width = s.dataset.w + "%"))
  );

  let note;
  if (top.probability >= 0.8) note = "مدل با اطمینان بالا این تشخیص را داده است.";
  else if (top.probability >= 0.5) note = "اطمینان مدل متوسط است؛ گزینه‌های بعدی را هم در نظر بگیرید.";
  else note = "اطمینان مدل پایین است. ممکن است این بافت در کلاس‌های آموزش‌دیده مدل نباشد یا کیفیت تصویر کافی نباشد.";
  $("#confNote").textContent = note + " این نتیجه جنبه آموزشی دارد.";
  $("#feedbackLabel").value = top.label;
  $("#result").classList.remove("hidden");
}

$("#feedbackForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!predictionId) return;
  const fd = new FormData(e.target);
  fd.append("prediction_id", predictionId);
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
