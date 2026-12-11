"""Снимок обученного цикла для браузера: без torch и без массивов, которые проходу не нужны (прототип).

Что делается:
  * из графа убираются ссылки на torch (модуль, устройство, тензоры в кодерах окон) — в браузере torch нет,
    кодеры окон идут путём numpy;
  * выбрасываются части, которые `TrainedLadder.see` не читает: `groups` (картинки 20 000×28×28 и штрихи обучения,
    ~105 МБ) и словари кодов `dictionary` (это те же коды, что `Layout._table._packed`, только в другом порядке, —
    они нужны лишь при построении детекторов, а детекторы в снимке уже есть);
  * в `arrays.npz` остаются только массивы, на которые ссылается граф после чистки.

    python prototype/static-dashboard/engine/prepare_snapshot.py [--compressed]
    # → prototype/static-dashboard/site/snapshot/{graph.json, snapshot.json, arrays.npz}
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data" / "dashboard" / "trained-1553"
TARGET = Path(__file__).resolve().parents[1] / "site" / "snapshot"


def clean(value, used: set[str], dropped: list[str]) -> object:
    """Граф без torch и без того, что проходу не нужно; собирает имена нужных массивов."""
    if isinstance(value, dict):
        if value.get("$module") == "torch" or "$device" in value or "$tensor" in value:
            dropped.append("torch")
            return None
        if "$nd" in value:
            used.add(str(value["$nd"]))
            return value
        if "$nums" in value:
            used.add(str(value["$nums"]))
            return value
        if "$bytes" in value and isinstance(value.get("key"), str):
            used.add(value["key"])  # байты, на которые ссылается узел
        if "dictionary" in value and "layout" in value:  # LevelMemory.dictionary и LevelMemory.layout
            dropped.append("dictionary")
            value = {key: item for key, item in value.items() if key != "dictionary"}
        for key, item in list(value.items()):
            value[key] = clean(item, used, dropped)
        return value
    if isinstance(value, list):
        return [clean(item, used, dropped) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовить снимок для браузера (без torch и лишних массивов).")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--target", type=Path, default=TARGET)
    parser.add_argument("--compressed", action="store_true", help="сжать части (дольше грузится, меньше по размеру)")
    parser.add_argument("--part-mb", type=float, default=16.0,
                        help="предел части в МБ: большие файлы Chrome в кеш не кладёт (проверено: 43 МБ не кешируется)")
    parser.add_argument("--keep-all", action="store_true", help="оставить все массивы (только чистка torch)")
    args = parser.parse_args()
    source, target = args.source, args.target
    target.mkdir(parents=True, exist_ok=True)

    graph = json.loads((source / "graph.json").read_text(encoding="utf-8"))
    root = graph["root"]
    dropped: list[str] = []
    used: set[str] = set()

    groups = root.get("dict", {}).get("groups")
    if isinstance(groups, dict) and not args.keep_all:
        root["dict"]["groups"] = None  # картинки и штрихи обучения проходу не нужны
        dropped.append("groups")
    cleaned = {"format": graph.get("format", 1), "root": clean(root, used, dropped)}

    arrays = np.load(source / "arrays.npz")
    names = sorted(arrays.files) if args.keep_all else sorted(used & set(arrays.files))
    values = {name: arrays[name] for name in names}

    # Массивы частями: Pages не отдаёт файлы больше 100 МБ. Крупные — первыми, чтобы частей было меньше.
    for old in list(target.glob("arrays*.npz")):
        old.unlink()
    for old in list(target.glob("arrays-*.npz")):
        old.unlink()
    limit = float(args.part_mb) * 1e6
    order = sorted(values, key=lambda name: -values[name].nbytes)
    parts: list[dict] = []
    for name in order:
        size = values[name].nbytes
        if not parts or parts[-1]["bytes"] + size > limit:
            parts.append({"name": f"arrays.{len(parts):03d}.npz", "bytes": 0, "names": []})
        parts[-1]["bytes"] += size
        parts[-1]["names"].append(name)
    writer = np.savez_compressed if args.compressed else np.savez
    for part in parts:
        writer(target / part["name"], **{name: values[name] for name in part["names"]})
    # Имя части — хеш её содержимого: неизменный файл получает неизменный адрес и кешируется браузером навсегда,
    # а после переобучения имя меняется и файл скачается заново. np.savez детерминирован (фиксированное время в zip),
    # поэтому хеш не меняется от сборки к сборке при тех же данных.
    listed = []
    for part in parts:
        path = target / part["name"]
        digest = hashlib.sha1(path.read_bytes()).hexdigest()[:10]
        name = f"arrays-{digest}.npz"
        path.rename(target / name)
        part["name"] = name  # сводка ниже считает размеры по новым именам
        listed.append({"name": name, "bytes": (target / name).stat().st_size, "sha1": digest})
    (target / "graph.json").write_text(json.dumps(cleaned, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (target / "snapshot.json").write_bytes((source / "snapshot.json").read_bytes())
    # Размеры служебных файлов — в arrays.json: полоса прогресса не делает HEAD-запросов (они сбрасывают кеш).
    extra = {name: (target / name).stat().st_size for name in ("snapshot.json", "graph.json")}
    (target / "arrays.json").write_text(json.dumps({"parts": listed, "extra": extra}), encoding="utf-8")

    before = (source / "arrays.npz").stat().st_size
    after = sum((target / part["name"]).stat().st_size for part in parts)
    print(f"снимок для браузера: {target}")
    print(f"  массивов {len(names)} из {len(arrays.files)}: выброшено {', '.join(sorted(set(dropped)))}")
    print(f"  массивы {before / 1e6:.0f} → {after / 1e6:.0f} МБ в {len(parts)} частях"
          + (" (сжатый)" if args.compressed else "")
          + f", graph.json {bytes_of(target / 'graph.json'):.1f} МБ")


def bytes_of(path: Path) -> float:
    """Размер файла в мегабайтах."""
    return path.stat().st_size / 1e6


if __name__ == "__main__":
    main()
