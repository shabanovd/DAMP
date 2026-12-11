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
const BUILD = new URL(self.location.href).searchParams.get("v") || "0";
importScripts(`kernel/kernel.js?v=${BUILD}`);

let pyodide = null;
let engine = null;
let booting = null;
let LANG = "en";
const L = (ru, en) => (LANG === "ru" ? ru : en);

function progress(text) {
  postMessage({type: "progress", text});
}

function stage(id, state, bytes, total) {
  postMessage({type: "stage", id, state, bytes, total});
}

function ensureDir(path) {
  const parts = path.split("/");
  parts.pop();
  let folder = "";
  for (const part of parts) {
    if (!part) continue;
    folder += "/" + part;
    try { pyodide.FS.mkdir(folder); } catch (error) { /* уже есть */ }
  }
}

function write(path, data) {
  ensureDir(path);
  pyodide.FS.writeFile(path, data);
}

async function fetchBytes(url, what) {
  const response = await fetch(url, {cache: "no-store"});
  if (!response.ok) throw new Error(`${what}: HTTP ${response.status} (${url})`);
  return new Uint8Array(await response.arrayBuffer());
}

/** Скачать файл в файловую систему Python потоком: байты идут в FS кусками, без целой копии в памяти JS. */
async function fetchToFs(url, path, what, onBytes, cache = "no-store") {
  const response = await fetch(url, {cache});
  if (!response.ok) throw new Error(`${what}: HTTP ${response.status} (${url})`);
  const length = Number(response.headers.get("Content-Length") || 0);
  ensureDir(path);
  const fd = pyodide.FS.open(path, "w");
  let offset = 0;
  try {
    if (response.body && response.body.getReader) {
      const reader = response.body.getReader();
      for (;;) {
        const {done, value} = await reader.read();
        if (done) break;
        pyodide.FS.write(fd, value, 0, value.length, offset);
        offset += value.length;
        if (onBytes) onBytes(offset, length);
      }
    } else {
      const data = new Uint8Array(await response.arrayBuffer());
      pyodide.FS.write(fd, data, 0, data.length, 0);
      offset = data.length;
      if (onBytes) onBytes(offset, length);
    }
  } finally {
    pyodide.FS.close(fd);
  }
  return offset;
}

async function headSize(url) {
  try {
    const response = await fetch(url, {method: "HEAD", cache: "no-store"});
    return Number(response.headers.get("Content-Length") || 0);
  } catch (error) {
    return 0;
  }
}

async function boot(site) {
  stage("engine", "run");
  progress("Pyodide…");
  pyodide = await loadPyodide({indexURL: PYODIDE_URL});
  stage("engine", "done");

  stage("packages", "run");
  progress(L("пакеты numpy, scipy, pillow…", "packages numpy, scipy, pillow…"));
  await pyodide.loadPackage(["numpy", "scipy", "pillow"]);
  stage("packages", "done");

  stage("code", "run");
  // Код — одним архивом, если он есть: один запрос вместо девяноста (на публичном хосте это секунды задержек).
  const archive = await fetch(`${site}py/py.zip?v=${BUILD}`, {cache: "default"});
  if (archive.ok) {
    const total = Number(archive.headers.get("Content-Length") || 0);
    const data = new Uint8Array(await archive.arrayBuffer());
    write("/w/py.zip", data);
    stage("code", "run", data.length, total || data.length);
    progress(L("код DAMP: архив", "DAMP code: archive"));
  } else {
    const files = await (await fetch(site + "py/files.json", {cache: "no-store"})).json();
    for (const name of files) write("/w/py/" + name, await fetchBytes(site + "py/" + name, name));
    progress(L(`код DAMP: ${files.length} файлов`, `DAMP code: ${files.length} files`));
  }
  stage("code", "done");

  const snapshot = (await (await fetch(site + "snapshot.txt", {cache: "no-store"})).text()).trim();
  const snapshotUrl = new URL(snapshot, new URL(site, location.href)).href;
  const snapshotFiles = ["snapshot.json", "graph.json"];
  // Массивы — частями (arrays.json), иначе одним arrays.npz.
  const listed = await fetch(snapshotUrl + "arrays.json", {cache: "no-store"});
  const snapshotList = listed.ok ? await listed.json() : null;
  if (snapshotList) {
    snapshotFiles.push("arrays.json");
    for (const part of snapshotList.parts ?? []) snapshotFiles.push(typeof part === "string" ? part : part.name);
  } else {
    snapshotFiles.push("arrays.npz");
  }
  // Полоса прогресса снимка: размеры частей уже известны из arrays.json (без HEAD-запросов, которые сбрасывают кеш).
  stage("snapshot", "run", 0, 0);
  const sizes = new Map();
  for (const name of snapshotFiles) sizes.set(name, 0);
  for (const part of (snapshotList?.parts ?? [])) {
    sizes.set(typeof part === "string" ? part : part.name, Number(part.bytes) || 0);
  }
  for (const [name, bytes] of Object.entries(snapshotList?.extra ?? {})) sizes.set(name, Number(bytes) || 0);
  if (![...sizes.values()].some(Boolean)) {
    for (const name of snapshotFiles) sizes.set(name, await headSize(snapshotUrl + name));
  }
  const total = [...sizes.values()].reduce((sum, value) => sum + value, 0);
  let done = 0;
  for (const name of snapshotFiles) {
    progress(L(`снимок: ${name}…`, `snapshot: ${name}…`));
    // Части снимка названы хешем содержимого — их можно брать из кеша браузера, не перепроверяя.
    // Части снимка названы хешем содержимого — берём из кеша; служебные json перепроверяются, но не качаются заново, если не менялись.
    const cached = name.startsWith("arrays-") ? "force-cache" : name === "arrays.json" ? "no-store" : "default";
    const bytes = await fetchToFs(snapshotUrl + name, "/w/data/snapshot/" + name, name,
      offset => stage("snapshot", "run", done + offset, total), cached);
    done += bytes;
    stage("snapshot", "run", done, total);
  }
  stage("snapshot", "done", done, total);

  stage("kernel", "run");
  const kernel = await DampKernel.init(site);
  stage("kernel", "done");
  progress(L(`ядро сходства: ${kernel.simd ? "SIMD" : "скалярное"} (${Math.round(kernel.bytes / 65536)} страниц памяти)`,
            `similarity kernel: ${kernel.simd ? "SIMD" : "scalar"} (${Math.round(kernel.bytes / 65536)} pages of memory)`));

  stage("cycle", "run");
  progress(L("обученный цикл загружается…", "loading the trained cycle…"));
  pyodide.runPython(`
import os, sys, zipfile
os.environ["RERUN"] = "off"
zipfile.ZipFile("/w/py.zip").extractall("/w")  # код одним архивом — распаковка на месте
sys.path[:0] = ["/w/py/system", "/w/py/client", "/w/py"]
from browser_engine import Engine
engine = Engine("/w/data/snapshot")
`);
  engine = pyodide.globals.get("engine");
  stage("cycle", "done");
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
