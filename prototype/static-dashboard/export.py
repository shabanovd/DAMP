"""Выгрузка живого дашборда в статичную папку (прототип, вне пайплайна).

Зачем: проверить, годится ли дашборд как сайт без сервера (GitHub Pages). Страница уже рисует всё по JSON,
поэтому достаточно один раз снять ответы работающего сервера и подменить `fetch` файлами (site/api.js).

    # 1. поднять дашборд (он отдаёт /api/model, /api/example, /api/see)
    python client/run.py dashboard --load data/dashboard/trained-1553
    # 2. снять статичную копию
    python prototype/static-dashboard/export.py --digit 0 --digit 1 ... --digit 9
    # 3. посмотреть
    python -m http.server 8766 --directory prototype/static-dashboard/site

Что кладётся в site/:
  index.html, dashboard.css, dashboard.js — страница как есть (пути к файлам сделаны относительными),
  api.js        — подмена fetch: модель, примеры и ответы на рисунки берутся из data/,
  data/model.json        — ответ /api/model (карты, детекторы, обучающие штрихи),
  data/examples.json     — картинки t10k для кнопки «пример»,
  data/sights/<mnist>.json — ответ /api/see на каждую заготовку (полный путь рисунка),
  data/manifest.json     — что заготовлено: цифра, номер MNIST, картинка, файл ответа.

Ограничение прототипа: путь рисунка страница получает только для заготовок; на произвольный рисунок кисти
api.js отвечает путём ближайшей заготовки (по пикселям). Настоящая кисть — когда проход считается в браузере.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "client" / "dashboard" / "static"
OUT = Path(__file__).resolve().parent / "site"


def api(url: str, payload: dict | None = None) -> dict:
    """Запрос к работающему дашборду: GET без тела, POST с JSON."""
    if payload is None:
        request = urllib.request.Request(url)
    else:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as answer:
        return json.loads(answer.read().decode("utf-8"))


def page(index: Path, api_js: bool) -> str:
    """index.html с относительными путями и подменой fetch перед страницей (api_js)."""
    text = index.read_text(encoding="utf-8")
    text = text.replace('href="/static/dashboard.css"', 'href="dashboard.css"')
    # У статичной копии нет сервера, который отвечает на /favicon.ico пустым ответом: значок — пустой data-URL.
    text = text.replace('<link rel="stylesheet" href="dashboard.css">',
                        '<link rel="icon" href="data:,">\n<link rel="stylesheet" href="dashboard.css">')
    injection = '<script src="api.js"></script>\n<script src="dashboard.js"></script>' if api_js \
        else '<script src="dashboard.js"></script>'
    return text.replace('<script src="/static/dashboard.js"></script>', injection)


def pictures(digits):
    """Картинки MNIST t10k для заготовок: первая встреченная картинка каждой цифры.

    Кнопка «пример» дашборда всегда даёт пятёрку (правило проекта), поэтому цифры берём из t10k сами — те же
    байты 28×28, что страница отправила бы серверу.
    """
    from torchvision.datasets import MNIST

    t10k = MNIST(root=str(ROOT / "data"), train=False, download=True)
    images, labels = np.asarray(t10k.data, dtype=np.uint8), np.asarray(t10k.targets)
    for digit in digits:
        found = np.flatnonzero(labels == int(digit))
        if not found.size:
            raise SystemExit(f"в t10k нет цифры {digit}")
        index = int(found[0])
        yield digit, images[index], index


def main() -> None:
    parser = argparse.ArgumentParser(description="Снять работающий дашборд в статичную папку.")
    parser.add_argument("--server", default="http://127.0.0.1:8765", help="адрес работающего дашборда")
    parser.add_argument("--digit", type=int, action="append", dest="digits",
                        help="какие цифры t10k заготовить (можно повторить); по умолчанию все 0…9")
    parser.add_argument("--out", type=Path, default=OUT, help="куда писать (по умолчанию prototype/static-dashboard/site)")
    parser.add_argument("--reuse-sights", action="store_true",
                        help="не считать заготовки заново: взять из прошлой сборки (быстро)")
    args = parser.parse_args()
    digits = args.digits or list(range(10))
    out: Path = args.out
    data = out / "data"

    reused = None
    if args.reuse_sights and (out / "data" / "manifest.json").is_file():
        reused = Path(tempfile.mkdtemp()) / "data"
        shutil.copytree(out / "data", reused)
    if out.exists():
        shutil.rmtree(out)
    (data / "sights").mkdir(parents=True)
    started = time.perf_counter()

    print("модель…", end="", flush=True)
    model = api(f"{args.server}/api/model")
    for old in list(data.glob("model*.json")):
        old.unlink()  # прежние имена модели (с хешем и без)
    # Модель — с хешем содержимого в имени и кусками ≤16 МБ: большие файлы Chrome в кеш не кладёт.
    model_bytes = json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha1(model_bytes).hexdigest()[:10]
    chunk = 16_000_000
    pieces = [model_bytes[i:i + chunk] for i in range(0, len(model_bytes), chunk)]
    names = []
    for number, piece in enumerate(pieces):
        name = f"model-{digest}-{number:02d}.json"
        (data / name).write_bytes(piece)
        names.append(name)
    (data / "build.json").write_text(json.dumps({"model": names}), encoding="utf-8")
    print(f" {len(model_bytes) / 1e6:.1f} МБ в {len(names)} частях (model-{digest}-…)")

    manifest = []
    if reused is not None:
        # Берём только заготовки: модель и снимок собираются заново и получают имена по своему содержимому.
        shutil.copytree(reused / "sights", data / "sights", dirs_exist_ok=True)
        shutil.copyfile(reused / "manifest.json", data / "manifest.json")
        manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))["items"]
        print(f"  заготовки: взяты из прошлой сборки ({len(manifest)})")
    for digit, picture, mnist in ([] if reused is not None else pictures(digits)):
        key = base64.b64encode(picture.tobytes()).decode("ascii")
        started_at = time.perf_counter()
        sight = api(f"{args.server}/api/see", {"image": key, "final": True, "point": None})
        if not sight.get("ok"):
            raise SystemExit(f"путь рисунка не посчитан: {sight}")
        file = f"sights/{mnist}.json"
        (data / file).write_text(json.dumps(sight, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        manifest.append({"digit": int(digit), "mnist": int(mnist), "image": key, "file": file})
        print(f"  цифра {digit}: t10k № {mnist}, ответ {bytes_of(data / file):.1f} МБ, "
              f"{time.perf_counter() - started_at:.1f} с")

    (data / "manifest.json").write_text(json.dumps({"items": manifest}, ensure_ascii=False, separators=(",", ":")),
                                        encoding="utf-8")

    for name in ("dashboard.css", "dashboard.js"):
        shutil.copyfile(STATIC / name, out / name)
    here = Path(__file__).resolve().parent
    # Страница двуязычная: язык из ?lang= → localStorage → английский (engine/page.html, engine/i18n.js).
    # {{BUILD}} — метка сборки в адресах скриптов и стилей: после перезаливки браузер берёт новые файлы, а не кеш.
    build = time.strftime("%Y%m%d%H%M%S")
    page_text = (here / "engine" / "page.html").read_text(encoding="utf-8").replace("{{BUILD}}", build)
    (out / "index.html").write_text(page_text, encoding="utf-8")
    (out / "i18n.js").write_text((here / "engine" / "i18n.js").read_text(encoding="utf-8"), encoding="utf-8")
    # Экран подготовки движка: разметка в page.html, стили и скрипт — из engine/.
    for name in ("boot.css", "boot.js", "demo.css", "demo.js"):
        shutil.copyfile(here / "engine" / name, out / name)
    # Английская сборка дашборда: те же строки, переведённые по engine/i18n.json (русская остаётся как есть).
    phrases = json.loads((here / "engine" / "i18n.json").read_text(encoding="utf-8"))
    source = (STATIC / "dashboard.js").read_text(encoding="utf-8")
    translated = source
    missing = []
    # Длинные строки — первыми: иначе короткая подстрока съест часть длинной.
    for russian, english in sorted(phrases.items(), key=lambda pair: -len(pair[0])):
        if russian not in translated:
            missing.append(russian)
        translated = translated.replace(russian, english)
    (out / "dashboard.en.js").write_text(translated, encoding="utf-8")
    if missing:
        print(f"  английская сборка: не найдено строк — {len(missing)} (проверь i18n.json)")
    (out / "api.js").write_text((here / "api.js").read_text(encoding="utf-8"), encoding="utf-8")
    (out / "worker.js").write_text((here / "engine" / "worker.js").read_text(encoding="utf-8"), encoding="utf-8")
    # Ядро сходства на WebAssembly (SIMD и запасное скалярное) — рядом со страницей.
    (out / "kernel").mkdir(parents=True, exist_ok=True)
    for name in ("kernel.js", "kernel-simd.wasm", "kernel.wasm"):
        shutil.copyfile(here / "engine" / "kernel" / name, out / "kernel" / name)
    for name in ("profile.html", "parity.html"):
        if (here / "engine" / name).is_file():
            shutil.copyfile(here / "engine" / name, out / name)

    # Код DAMP и движок: страница считает путь рисунка настоящим Python-кодом в Pyodide (py/).
    shipped = []
    for folder in (ROOT / "system" / "damp", ROOT / "client" / "damp_api"):
        for path in sorted(folder.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            shipped.append(path.relative_to(ROOT).as_posix())
    for path in shipped:
        target = out / "py" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    (out / "py" / "client").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "client" / "config.toml", out / "py" / "client" / "config.toml")
    shutil.copyfile(here / "engine" / "browser_engine.py", out / "py" / "browser_engine.py")
    shutil.copyfile(here / "engine" / "rerun_stub.py", out / "py" / "rerun.py")
    # Воркер кладёт в файловую систему Python ровно этот список: код DAMP, свой config.toml и движок.
    names = sorted(shipped + ["client/config.toml", "browser_engine.py", "rerun.py"])
    (out / "py" / "files.json").write_text(json.dumps(names), encoding="utf-8")
    # Код одним архивом: браузер делает один запрос вместо 91 (на публичном хосте это ~9 с задержек).
    import zipfile

    with zipfile.ZipFile(out / "py" / "py.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(out / "py" / name, "py/" + name)
    print(f"  код одним архивом: {(out / 'py' / 'py.zip').stat().st_size / 1e6:.1f} МБ")
    # Снимок для браузера: без ссылок на torch (prepare_snapshot.py), arrays.npz — ссылкой на исходный файл.
    sys.path.insert(0, str(here / "engine"))
    sys.argv = ["prepare_snapshot", "--compressed"]
    from prepare_snapshot import main as prepare_snapshot  # noqa: PLC0415 — рядом с прототипом
    prepare_snapshot()
    (out / "snapshot.txt").write_text("snapshot/", encoding="utf-8")
    print(f"  код DAMP: {len(shipped)} файлов в py/, снимок — {ROOT / 'data' / 'dashboard' / 'trained-1553'}")

    total = sum(bytes_of(path) for path in out.rglob("*") if path.is_file())
    print(f"готово: {out} — {total:.1f} МБ копии (снимок не копируется), заготовок {len(manifest)}, "
          f"{time.perf_counter() - started:.0f} с")
    print(f"посмотреть: python -m http.server 8766 --directory {ROOT}  →  /prototype/static-dashboard/site/")


def bytes_of(path: Path) -> float:
    """Размер файла в мегабайтах."""
    return path.stat().st_size / 1e6


if __name__ == "__main__":
    main()
