/* Экран подготовки движка: этапы с галочками и полоса прогресса по байтам.
 *
 * Этапы объявлены заранее (id), состояние приходит сообщениями от страницы (api.js) и рабочего процесса
 * (worker.js): {type:"stage", id, state:"run"|"done"|"error", bytes, total}. Полоса считается по байтам тех
 * этапов, у которых известен размер (модель карт, снимок, код); у Pyodide и пакетов размера нет — «идёт».
 */
(() => {
  const EN = window.DAMP_LANG !== "ru";
  const LABELS = {
    ui: ["Interface", "Интерфейс"],
    model: ["Map model", "Модель карт"],
    engine: ["Python in the browser", "Python в браузере"],
    packages: ["Packages: numpy, scipy, pillow", "Пакеты: numpy, scipy, pillow"],
    code: ["DAMP code", "Код DAMP"],
    kernel: ["Similarity kernel (WebAssembly)", "Ядро сходства (WebAssembly)"],
    snapshot: ["Trained cycle snapshot", "Снимок обученного цикла"],
    cycle: ["Loading the trained cycle", "Загрузка обученного цикла"],
  };
  const ORDER = ["ui", "model", "engine", "packages", "code", "kernel", "snapshot", "cycle"];
  const state = new Map(ORDER.map(id => [id, {state: "pending", bytes: 0, total: 0}]));

  const root = document.getElementById("boot");
  const list = document.getElementById("bootList");
  const fill = document.getElementById("bootBar");
  const bar = fill ? fill.parentElement : null;
  const foot = document.getElementById("bootFoot");
  const errorBox = document.getElementById("bootError");
  const retry = document.getElementById("bootRetry");
  const started = performance.now();

  function label(id) {
    const pair = LABELS[id] || [id, id];
    return EN ? pair[0] : pair[1];
  }

  function sizeText(bytes, total) {
    const mb = value => (value / 1e6).toFixed(value < 10e6 ? 1 : 0);
    if (!total) return bytes ? `${mb(bytes)} MB` : "";
    return `${mb(bytes)} / ${mb(total)} MB`;
  }

  function render() {
    if (!list) return;
    list.innerHTML = "";
    for (const id of ORDER) {
      const item = state.get(id);
      const row = document.createElement("li");
      if (item.state !== "pending") row.className = item.state;
      const mark = item.state === "done" ? "✓" : item.state === "run" ? "●" : item.state === "error" ? "✕" : "";
      row.innerHTML = `<span class="mark">${mark}</span><span>${label(id)}</span>`
        + `<span class="size">${item.total ? sizeText(item.bytes, item.total) : ""}</span>`;
      list.appendChild(row);
    }
    let bytes = 0, total = 0;
    for (const item of state.values()) {
      if (item.total) { bytes += Math.min(item.bytes, item.total); total += item.total; }
    }
    const known = total > 0;
    if (bar) {
      bar.classList.toggle("indeterminate", !known);
      if (known) fill.style.width = `${Math.max(2, Math.round((100 * bytes) / total))}%`;
    }
    if (foot) {
      const seconds = Math.round((performance.now() - started) / 1000);
      foot.innerHTML = known
        ? `<span>${Math.round((100 * bytes) / total)} % · ${sizeText(bytes, total)}</span><span>${seconds} s</span>`
        : `<span>${EN ? "starting…" : "запуск…"}</span><span>${seconds} s</span>`;
    }
  }

  function set(id, next, bytes, total) {
    const item = state.get(id);
    if (!item) return;
    item.state = next;
    if (Number.isFinite(bytes)) item.bytes = bytes;
    if (Number.isFinite(total) && total > 0) item.total = total;
    render();
  }

  function fail(message) {
    const text = String(message || "").slice(0, 800);
    if (errorBox) {
      errorBox.classList.remove("hidden");
      errorBox.textContent = `${EN ? "Engine failed: " : "Движок не поднялся: "}${text}`;
    }
    if (retry) retry.classList.remove("hidden");
    const running = ORDER.find(id => state.get(id).state === "run");
    if (running) set(running, "error");
  }

  function done() {
    if (!root) return;
    set("cycle", "done");
    setTimeout(() => {
      root.classList.add("hidden");
      setTimeout(() => root.remove(), 400);
    }, 250);
  }

  if (retry) retry.addEventListener("click", () => location.reload());
  window.DampBoot = {set, fail, done, get stage() { return set; }};
  set("ui", "done");  // разметка и скрипты страницы уже загружены
  render();
})();
