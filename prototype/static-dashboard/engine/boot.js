/* Экран подготовки движка: этапы с галочками и полоса прогресса.
 *
 * Где прогресс измерим (модель карт, снимок) — считаем байты. Где нет (Pyodide, пакеты, код, ядро, загрузка
 * цикла) — идёт «примерный» прогресс по пессимистичной оценке времени: полоса движется, но до конца этапа не
 * доходит (95 %). Общий процент — по бюджету времени: у измеримых этапов доля байтов, у остальных — доля оценки.
 *
 * Сообщения: {type:"stage", id, state:"run"|"done"|"error", bytes, total} от api.js и worker.js.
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
  // Пессимистичная оценка этапа (мс): по ней идёт примерный прогресс, пока точного нет.
  const ESTIMATE = {ui: 100, engine: 15000, packages: 20000, code: 5000, kernel: 1500, cycle: 15000};
  // Скорость сети для перевода байтов в бюджет времени (МБ/с) — только для веса этапа в общей полосе.
  const RATE = 5;

  const state = new Map(ORDER.map(id => [id, {id, state: "pending", bytes: 0, total: 0, started: 0, finished: 0}]));
  const root = document.getElementById("boot");
  const list = document.getElementById("bootList");
  const fill = document.getElementById("bootBar");
  const bar = fill ? fill.parentElement : null;
  const foot = document.getElementById("bootFoot");
  const errorBox = document.getElementById("bootError");
  const retry = document.getElementById("bootRetry");
  const started = performance.now();
  let shown = 0;

  function label(id) {
    const pair = LABELS[id] || [id, id];
    return EN ? pair[0] : pair[1];
  }

  function sizeText(bytes, total) {
    const mb = value => (value / 1e6).toFixed(value < 10e6 ? 1 : 0);
    return `${mb(bytes)} / ${mb(total)} MB`;
  }

  function timeText(item) {
    const el = item.started ? ((item.finished || performance.now()) - item.started) / 1000 : 0;
    const est = (ESTIMATE[item.id] || 0) / 1000;
    return el ? `${el.toFixed(el < 10 && est < 10 ? 1 : 0)} / ~${est.toFixed(0)} s` : "";
  }

  function fraction(id, item, now) {
    if (item.state === "done") return 1;
    if (item.state !== "run") return 0;
    if (item.total > 0) return Math.min(1, item.bytes / item.total);
    const estimate = ESTIMATE[id] || 0;
    if (!estimate) return 0;
    return Math.min(0.95, (now - item.started) / estimate);
  }

  function budget(id, item) {
    if (item.total > 0) return (item.total / 1e6 / RATE) * 1000;  // миллисекунды, если бы качали с RATE
    return ESTIMATE[id] || 0;
  }

  function percent(now) {
    let work = 0, total = 0;
    for (const id of ORDER) {
      const item = state.get(id);
      const weight = budget(id, item);
      if (!weight) continue;
      work += weight * fraction(id, item, now);
      total += weight;
    }
    return total > 0 ? Math.round((100 * work) / total) : 0;
  }

  function render() {
    if (!list) return;
    const now = performance.now();
    list.innerHTML = "";
    for (const id of ORDER) {
      const item = state.get(id);
      const row = document.createElement("li");
      if (item.state !== "pending") row.className = item.state;
      const mark = item.state === "done" ? "✓" : item.state === "run" ? "●" : item.state === "error" ? "✕" : "";
      const right = item.total > 0 && item.bytes > 0 ? sizeText(item.bytes, item.total) : item.state === "run" ? timeText(item) : "";
      row.innerHTML = `<span class="mark">${mark}</span><span>${label(id)}</span><span class="size">${right}</span>`;
      list.appendChild(row);
    }
    const value = percent(now);
    shown = Math.max(shown, value);  // полоса не идёт назад
    if (bar) {
      bar.classList.remove("indeterminate");
      fill.style.width = `${Math.max(2, Math.min(100, shown))}%`;
    }
    if (foot) {
      const seconds = Math.round((now - started) / 1000);
      const known = ORDER.some(id => state.get(id).total > 0);
      const sizes = known ? (() => {
        let bytes = 0, total = 0;
        for (const item of state.values()) if (item.total) { bytes += Math.min(item.bytes, item.total); total += item.total; }
        return ` · ${sizeText(bytes, total)}`;
      })() : "";
      foot.innerHTML = `<span>${shown} %${sizes}</span><span>${seconds} s</span>`;
    }
  }

  function set(id, next, bytes, total) {
    const item = state.get(id);
    if (!item) return;
    const now = performance.now();
    if (next === "run" && item.state !== "run") {
      item.started = now;
      item.finished = 0;
    }
    if (next === "done") item.finished = now;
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
  window.DampBoot = {set, fail, done};
  set("ui", "done");  // разметка и скрипты страницы уже загружены
  setInterval(render, 120);  // «примерный» прогресс движется, пока этап идёт
})();
