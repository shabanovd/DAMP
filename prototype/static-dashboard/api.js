/* Статичная копия дашборда: путь рисунка считает настоящий код DAMP в браузере (Pyodide, worker.js).

 * Страница зовёт /api/model, /api/example, /api/see, /api/point, /api/status. Здесь:
 *   модель и картинки примеров — файлы из data/ (сняты export.py);
 *   путь рисунка и кусочки точки — рабочий процесс (worker.js): Python-код DAMP + снимок обученного цикла;
 *   заготовленные ответы (data/sights) — быстрый путь для кнопки «пример», ответы те же, что посчитает движок.
 *
 * Пока движок поднимается (Pyodide + снимок), в шапке видно, на каком он шаге.
 */
(() => {
  const EN = window.DAMP_LANG === "en";
  const L = (ru, en) => (EN ? en : ru);
  const original = window.fetch.bind(window);
  const DATA = new URL("data/", location.href);
  const SITE = new URL("./", location.href);
  const cache = new Map();

  function bytes(text) {
    const binary = atob(text), out = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) out[i] = binary.charCodeAt(i);
    return out;
  }

  function b64(chunk) {
    let text = "";
    for (let i = 0; i < chunk.length; i += 0x8000) text += String.fromCharCode.apply(null, chunk.subarray(i, i + 0x8000));
    return btoa(text);
  }

  const boot = window.DampBoot || null;  // экран подготовки (boot.js): этапы и полоса прогресса
  let modelReady = false, engineReady = false;
  const maybeDone = () => { if (modelReady && engineReady && boot) boot.done(); };

  /** Имена частей модели: хеш содержимого лежит в build.json (его читаем без кеша, части — из кеша). */
  async function modelNames() {
    try {
      const response = await original(new URL("build.json", DATA), {cache: "no-store"});
      if (response.ok) {
        const listed = (await response.json()).model;
        return Array.isArray(listed) ? listed : listed ? [listed] : ["model.json"];
      }
    } catch (error) { /* старая сборка без build.json */ }
    return ["model.json"];
  }

  /** Модель карт — кусками ≤16 МБ (большие файлы браузер в кеш не кладёт), потоком, с прогрессом. */
  async function loadModel() {
    const names = await modelNames();
    const decoder = new TextDecoder("utf-8");
    let text = "", bytes = 0, total = 0, measured = false;
    if (boot) boot.set("model", "run", 0, 0);
    for (const name of names) {
      const response = await original(new URL(name, DATA), {cache: "force-cache"});
      if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
      total += Number(response.headers.get("Content-Length") || 0);
      const reader = response.body.getReader();
      for (;;) {
        const {done, value} = await reader.read();
        if (done) break;
        bytes += value.length;
        text += decoder.decode(value, {stream: true});
        if (boot) boot.set("model", "run", bytes, total);
      }
      measured = true;
    }
    text += decoder.decode();
    if (boot) boot.set("model", "done", bytes, total);
    modelReady = true;
    maybeDone();
    return JSON.parse(text);
  }

  async function json(name) {
    if (!cache.has(name)) {
      if (name === "model.json") {
        cache.set(name, loadModel());
        return cache.get(name);
      }
      const response = await original(new URL(name, DATA));
      if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
      cache.set(name, response.json());
    }
    return cache.get(name);
  }

  const reply = payload => new Response(JSON.stringify(payload), {
    status: 200, headers: {"Content-Type": "application/json; charset=utf-8"},
  });

  // ---------------------------------------------------------------- рабочий процесс: путь рисунка
  const build = window.DAMP_BUILD ? `?v=${window.DAMP_BUILD}` : "";
  const worker = new Worker(`worker.js${build}`);
  const waiting = new Map();
  let ready = false, failed = "", note = null, sequence = 0;
  const progress = text => { if (note) note.textContent = L(`статичная копия: ${text}`, `static copy: ${text}`); };
  // Сообщения об ошибках — в карточку ответа (шапки со строкой состояния в статичной копии нет).
  function showError(text) {
    const target = document.getElementById("answerNote");
    if (target) target.textContent = text;
    console.error("damp:", text);
  }

  worker.onmessage = event => {
    const message = event.data;
    if (window.DAMP_DEBUG) console.log("worker:", JSON.stringify(message).slice(0, 4000));
    if (message.type === "progress") { progress(message.text); return; }
    if (message.type === "stage") { if (boot) boot.set(message.id, message.state, message.bytes, message.total); return; }
    if (message.type === "ready") {
      ready = true;
      engineReady = true;
      maybeDone();
      progress(L("считает в браузере", "computed in the browser"));
      return;
    }
    if (message.type === "failed") {
      failed = message.error;
      if (boot) boot.fail(message.error);
      showError(L(`движок не поднялся: ${message.error}`, `engine failed: ${message.error}`));
      return;
    }
    const pending = waiting.get(message.id);
    if (!pending) return;
    waiting.delete(message.id);
    if (message.ok) pending.resolve(message.payload);
    else pending.reject(new Error(message.error));
  };
  worker.postMessage({type: "boot", site: SITE.href, lang: window.DAMP_LANG || "en"});

  function ask(message) {
    if (failed) return Promise.reject(new Error(failed));
    message.id = ++sequence;
    return new Promise((resolve, reject) => {
      waiting.set(message.id, {resolve, reject});
      worker.postMessage(message);
    });
  }

  // Заготовленный путь для тех же байтов рисунка (кнопка «пример») — быстрый путь; ответ тот же, что у движка.
  async function baked(image) {
    const manifest = await json("manifest.json");
    const found = manifest.items.find(item => item.image === image);
    return found ? json(found.file) : null;
  }

  // Сильнейшие точки кусочков выбранной точки карты — из заготовленного пути (сервер отдаёт их все).
  function pointPieces(sight, level, index) {
    const V = sight && sight.levels && sight.levels[level];
    if (!V) return {keyholes: "", values: ""};
    const point = new Uint32Array(bytes(V.litPoint).buffer);
    const keyhole = new Uint16Array(bytes(V.litKeyhole).buffer);
    const value = new Float32Array(bytes(V.litValue).buffer);
    const found = [];
    for (let i = 0; i < point.length; i++) if (point[i] === index) found.push(i);
    found.sort((a, b) => value[b] - value[a]);
    const keys = Uint16Array.from(found.map(i => keyhole[i]));
    const values = Float32Array.from(found.map(i => value[i]));
    return {keyholes: b64(new Uint8Array(keys.buffer)), values: b64(new Uint8Array(values.buffer))};
  }

  // Последний посчитанный путь: промежуточные кадры кисти не считаем — в браузере один рисунок идёт секунды,
  // а кадров за штрих десятки. Кадр получает прошлый ответ, счёт — по окончании штриха (final).
  let last = null, lastImage = null, empty = null;  // прошлый ответ помнится вместе со своим рисунком

  async function blankAnswer() {
    if (!empty) empty = JSON.parse(await ask({type: "see", image: btoa("\u0000".repeat(784)), point: null}));
    return empty;
  }

  async function see(body) {
    const bakedAnswer = await baked(body.image);
    if (bakedAnswer) {
      last = bakedAnswer;
      lastImage = body.image;
      return body.point ? {...bakedAnswer, point: pointPieces(bakedAnswer, body.point[0], body.point[1])} : bakedAnswer;
    }
    if (!body.final) {
      // Тот же рисунок — прошлый ответ (кадры одного штриха). Другой рисунок — пусто, а не чужой счёт.
      if (last && body.image === lastImage) return last;
      return await blankAnswer();
    }
    if (!ready) throw new Error(L("движок ещё поднимается", "the engine is still starting"));
    const payload = await ask({type: "see", image: body.image, point: body.point || null});
    last = JSON.parse(payload);
    lastImage = body.image;
    return last;
  }

  window.fetch = async (input, options) => {
    const url = typeof input === "string" ? input : input.url;
    const path = url.startsWith("http") ? new URL(url).pathname : url;
    if (!path.startsWith("/api/")) return original(input, options);

    if (path === "/api/model") return reply(await json("model.json"));
    if (path === "/api/status") return reply({ok: true, ready: 0, workers: 0, failed: ""});
    if (path === "/api/example") {
      const manifest = await json("manifest.json");
      const item = manifest.items[Math.floor(Math.random() * manifest.items.length)];
      return reply({ok: true, image: item.image, digit: item.digit, mnist: item.mnist});
    }
    const body = options && options.body ? JSON.parse(options.body) : {};
    try {
      if (path === "/api/see") return reply({ok: true, ...(await see(body))});
      if (path === "/api/point") {
        const bakedAnswer = await baked(body.image);
        if (bakedAnswer) return reply({ok: true, ...pointPieces(bakedAnswer, body.level, body.index)});
        const payload = await ask({type: "point", image: body.image, level: body.level, index: body.index});
        return reply({ok: true, ...JSON.parse(payload)});
      }
    } catch (error) {
      showError(L(`ошибка: ${String(error.message || error).slice(0, 300)}`, `error: ${String(error.message || error).slice(0, 300)}`));
      return reply({ok: false, error: String(error.message || error)});
    }
    return reply({ok: false, error: `нет ответа на ${path}`});
  };


})();
