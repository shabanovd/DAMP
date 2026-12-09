/* Рабочий процесс статичной копии: Pyodide + настоящий код DAMP (активация на numpy).

 * Страница зовёт /api/see и /api/point; здесь они считаются в браузере тем же Python-кодом, что у сервера.
 * Сообщения:
 *   {type:"boot"}                       — поднять Pyodide, загрузить пакеты, код DAMP и снимок;
 *   {type:"see", id, image, point}      — путь рисунка (как POST /api/see);
 *   {type:"point", id, image, level, index} — кусочки точки карты (как POST /api/point).
 * Ответ: {id, ok, payload} либо {id, ok:false, error}; ход загрузки — {type:"progress", text}.
 *
 * Код DAMP берётся из py/ (копия system/damp и client/damp_api — export.py), снимок — по адресу из snapshot.txt.
 */
const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v0.28.0/full/";
importScripts(PYODIDE_URL + "pyodide.js");
importScripts("kernel/kernel.js");

let pyodide = null;
let engine = null;
let booting = null;
let LANG = "en";
const L = (ru, en) => (LANG === "ru" ? ru : en);

function progress(text) {
  postMessage({type: "progress", text});
}

function write(path, data) {
  const parts = path.split("/");
  parts.pop();
  let folder = "";
  for (const part of parts) {
    if (!part) continue;
    folder += "/" + part;
    try { pyodide.FS.mkdir(folder); } catch (error) { /* уже есть */ }
  }
  pyodide.FS.writeFile(path, data);
}

async function fetchBytes(url, what) {
  const response = await fetch(url, {cache: "no-store"});
  if (!response.ok) throw new Error(`${what}: HTTP ${response.status} (${url})`);
  return new Uint8Array(await response.arrayBuffer());
}

async function boot(site) {
  progress("Pyodide…");
  pyodide = await loadPyodide({indexURL: PYODIDE_URL});
  progress(L("пакеты numpy, scipy, pillow…", "packages numpy, scipy, pillow…"));
  await pyodide.loadPackage(["numpy", "scipy", "pillow"]);

  const files = await (await fetch(site + "py/files.json", {cache: "no-store"})).json();
  for (const name of files) {
    write("/w/py/" + name, await fetchBytes(site + "py/" + name, name));
  }
  progress(L(`код DAMP: ${files.length} файлов`, `DAMP code: ${files.length} files`));
  const snapshot = (await (await fetch(site + "snapshot.txt", {cache: "no-store"})).text()).trim();
  const snapshotUrl = new URL(snapshot, new URL(site, location.href)).href;
  const snapshotFiles = ["snapshot.json", "graph.json"];
  // Массивы — частями (arrays.json), иначе одним arrays.npz.
  const listed = await fetch(snapshotUrl + "arrays.json", {cache: "no-store"});
  if (listed.ok) snapshotFiles.push("arrays.json", ...(await listed.json()).parts);
  else snapshotFiles.push("arrays.npz");
  for (const name of snapshotFiles) {
    progress(L(`снимок: ${name}…`, `snapshot: ${name}…`));
    write("/w/data/snapshot/" + name, await fetchBytes(snapshotUrl + name, name));
  }
  const kernel = await DampKernel.init(site);
  progress(L(`ядро сходства: ${kernel.simd ? "SIMD" : "скалярное"} (${Math.round(kernel.bytes / 65536)} страниц памяти)`,
            `similarity kernel: ${kernel.simd ? "SIMD" : "scalar"} (${Math.round(kernel.bytes / 65536)} pages of memory)`));
  progress(L("обученный цикл загружается…", "loading the trained cycle…"));
  pyodide.runPython(`
import os, sys
os.environ["RERUN"] = "off"
sys.path[:0] = ["/w/py/system", "/w/py/client", "/w/py"]
from browser_engine import Engine
engine = Engine("/w/data/snapshot")
`);
  engine = pyodide.globals.get("engine");
  progress(L("готово", "ready"));
}

async function answer(request) {
  if (!engine) throw new Error("движок ещё не готов");
  if (request.type === "see") {
    const point = request.point ? pyodide.toPy(request.point) : null;
    try {
      return engine.see_base64(request.image, point);
    } finally {
      if (point) point.destroy();
    }
  }
  if (request.type === "profile") return engine.profile_base64(request.image);
  return engine.point_base64(request.image, request.level, request.index);
}

self.onmessage = async event => {
  const request = event.data;
  try {
    if (request.type === "boot") {
      LANG = request.lang === "ru" ? "ru" : "en";
      booting = booting || boot(request.site);
      await booting;
      postMessage({type: "ready"});
      return;
    }
    const id = request.id;
    try {
      postMessage({type: "progress", text: request.type === "see"
        ? L("считаю путь рисунка…", "computing the drawing path…")
        : L("ищу кусочки точки…", "looking up the point pieces…")});
      const payload = await answer(request);
      postMessage({id, ok: true, payload});
    } catch (error) {
      postMessage({id, ok: false, error: String(error && error.message || error)});
    }
  } catch (error) {
    postMessage({type: "failed", error: String(error && error.stack || error)});
  }
};
