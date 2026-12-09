/* Ядро сходства кодов в браузере (WebAssembly SIMD) — обёртка для страницы и для Python (Pyodide).

 * Коды точек уровня лежат в памяти ядра (загружаются один раз при подъёме движка). На запрос Python передаёт коды
 * окон (строки × слова), ядро возвращает число общих бит «запрос × точка» (u32, как у numpy-матрицы сходства).
 *
 * Быстрая сборка — с SIMD (`kernel-simd.wasm`), запасная — скалярная (`kernel.wasm`). Что доступно, решает
 * `WebAssembly.validate`: старые Safari SIMD не умеют.
 *
 * Данные из Python приходят копией (`to_js`), результат — байтами (`Uint8Array`), Python читает его `np.frombuffer`.
 */
globalThis.DampKernel = (() => {
  let memory = null;
  let exports = null;
  let heap = 0;            // конец занятой памяти (байты)
  let simd = false;
  const levels = new Map(); // имя уровня → { ptr, points, words }
  const scratch = {query: {ptr: 0, bytes: 0}, out: {ptr: 0, bytes: 0}};

  function ensure(bytes) {
    const need = heap + bytes;
    if (need > memory.buffer.byteLength) {
      memory.grow(Math.ceil((need - memory.buffer.byteLength) / 65536));
    }
  }

  function allocate(bytes) {
    ensure(bytes);
    const at = heap;
    heap += bytes;
    return at;
  }

  function area(name, bytes) {
    const found = scratch[name];
    if (bytes > found.bytes) {
      found.ptr = allocate(bytes); // старый кусок остаётся неиспользованным: области немного
      found.bytes = bytes;
    }
    return found.ptr;
  }

  async function init(base) {
    const fast = await (await fetch(base + "kernel/kernel-simd.wasm")).arrayBuffer();
    simd = WebAssembly.validate(fast);
    let bytes = fast;
    if (!simd) bytes = await (await fetch(base + "kernel/kernel.wasm")).arrayBuffer();
    let instance;
    try {
      instance = await WebAssembly.instantiate(bytes, {});
    } catch (error) {
      simd = false;
      instance = await WebAssembly.instantiate(await (await fetch(base + "kernel/kernel.wasm")).arrayBuffer(), {});
    }
    memory = instance.instance.exports.memory;
    exports = instance.instance.exports;
    heap = memory.buffer.byteLength; // своя куча — сразу за данными модуля
    return {simd, bytes: memory.buffer.byteLength};
  }

  /** Коды точек уровня: packed — байты (points × words × 4), слова uint32. */
  function setPoints(name, packed, points, words) {
    if (!memory) throw new Error("ядро не поднято");
    const total = packed.length;
    if (total !== points * words * 4) throw new Error(`коды уровня ${name}: ${total} байт вместо ${points * words * 4}`);
    const ptr = allocate(total);
    new Uint8Array(memory.buffer, ptr, total).set(packed);
    levels.set(name, {ptr, points, words});
    return {ptr, points, words};
  }

  /** Общие биты: queries — байты (rows × words × 4); результат — байты rows × points × 4. */
  function similarity(name, queries, rows) {
    const found = levels.get(name);
    if (!found) throw new Error(`нет кодов уровня ${name}`);
    const queryBytes = rows * found.words * 4;
    const queryPtr = area("query", queryBytes);
    new Uint8Array(memory.buffer, queryPtr, queryBytes).set(queries);
    const outBytes = rows * found.points * 4;
    const outPtr = area("out", outBytes);
    exports.similarities(queryPtr, rows, found.ptr, found.points, found.words, outPtr);
    return new Uint8Array(memory.buffer, outPtr, outBytes);
  }

  return {init, setPoints, similarity, get simd() { return simd; }};
})();
