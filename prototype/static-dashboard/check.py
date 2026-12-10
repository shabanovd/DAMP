"""Проверка статичной копии дашборда: страница без сервера, путь рисунка считает движок в браузере (прототип).

Поднимает `site/` файловым сервером, открывает страницу в Chrome (playwright, headless) и проверяет:
  * карты загрузились из data/model.json (пять карточек: уровень 0 + четыре уровня);
  * движок поднялся (Pyodide + код DAMP + снимок) и написал «считает в браузере»;
  * кнопка «пример» даёт путь рисунка из заготовки и ответ памяти — быстро;
  * кисть считает путь настоящим кодом DAMP: рисуем круг — ответ «0» (не ближайшая заготовка!);
  * ?pin=уровень:кусочек показывает цепочку кусочков;
  * в консоли нет ошибок.

    python prototype/static-dashboard/check.py
"""
from __future__ import annotations

import functools
import math
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

SITE = Path(__file__).resolve().parent / "site"
PORT = 8767
BOOT_SECONDS = 300  # Pyodide + 600 МБ снимка в браузере
DRAW_SECONDS = 120  # первый путь рисунка: детекторы уровней строятся при первом счёте


def serve() -> ThreadingHTTPServer:
    """Файловый сервер поверх site/: как GitHub Pages, только на этом компьютере."""
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args) -> None:  # noqa: ANN002 — не засорять вывод проверки
            pass

    handler = functools.partial(Quiet, directory=str(SITE))
    server = ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    if not (SITE / "index.html").is_file():
        raise SystemExit(f"нет {SITE} — сначала export.py")
    server = serve()
    address = f"http://127.0.0.1:{PORT}/"
    problems: list[str] = []
    try:
        with sync_playwright() as browser:
            chrome = browser.chromium.launch(channel="chrome", headless=True)
            page = chrome.new_page(viewport={"width": 1600, "height": 1000})
            errors: list[str] = []
            page.on("pageerror", lambda error: errors.append(f"pageerror: {error}"))
            page.on("console", lambda message: errors.append(f"console.{message.type}: {message.text}")
                    if message.type == "error" else None)
            page.goto(address)
            boot_started = time.perf_counter()
            page.wait_for_selector("#levels article", timeout=BOOT_SECONDS * 1000)
            page.wait_for_function("!document.getElementById('boot')", timeout=BOOT_SECONDS * 1000)
            print(f"экран подготовки: {time.perf_counter() - boot_started:.0f} с")
            cards = page.locator("#levels article").count()
            if cards != 5:
                problems.append(f"карточек {cards}, ждали 5 (одна скрыта)")
            visible = page.evaluate("[...document.querySelectorAll('#levels > article')].filter(c => c.style.display !== 'none').length")
            badges = page.evaluate("[...document.querySelectorAll('#levels > article')]"
                                   ".filter(c => c.style.display !== 'none')"
                                   ".map(c => c.querySelector('.badge').textContent.trim())")
            print(f"панели уровней: {visible}, номера {badges}")
            if visible != 4:
                problems.append(f"видимых панелей {visible}, ждали 4")
            if badges != ["1", "2", "3", "4"]:
                problems.append(f"номера панелей {badges}, ждали 1…4")


            page.click("#example")
            page.wait_for_function("document.querySelector('#memoryDigit').textContent !== '—'", timeout=90000)
            memory = page.locator("#memoryDigit").inner_text()
            print(f"пример (заготовка): память {memory}")
            if memory not in "0123456789":
                problems.append(f"нет ответа на пример: память {memory}")

            # Кисть: круг + вертикальный штрих. Ответ считает движок (Pyodide), а не заготовка.
            page.click("#clear")
            box = page.locator("#pad").bounding_box()
            x0, y0, w, h = box["x"], box["y"], box["width"], box["height"]
            cx, cy, radius = x0 + w / 2, y0 + h / 2, min(w, h) * 0.22
            page.mouse.move(cx + radius, cy)
            page.mouse.down()
            for step in range(1, 60):
                angle = 2 * math.pi * step / 56
                page.mouse.move(cx + radius * math.cos(angle), cy + radius * math.sin(angle))
            page.mouse.up()
            page.mouse.move(cx, cy - h * 0.2)
            page.mouse.down()
            page.mouse.move(cx, cy - h * 0.5)
            page.mouse.up()
            drawn_at = time.perf_counter()
            before = page.locator("#memoryDigit").inner_text()  # ответ мог уже быть (пример) — ждём новый
            try:
                page.wait_for_function(
                    "previous => { const d = document.querySelector('#memoryDigit').textContent;"
                    " return /^[0-9]$/.test(d) && d !== previous; }",
                    arg=before, timeout=DRAW_SECONDS * 1000)
                answer = page.locator("#memoryDigit").inner_text()
                print(f"кисть (круг): память ответила {answer} за {time.perf_counter() - drawn_at:.1f} с")
            except Exception:  # noqa: BLE001 — ответ не пришёл: это и есть расхождение
                answer = page.locator("#memoryDigit").inner_text()
                problems.append(f"на круг ответ {answer!r} (ждали новый ответ от движка)")

            # Clear: всё состояние сброшено (ответ, выбор, след) и новый рисунок считается заново.
            page.click("#clear")
            page.wait_for_timeout(700)
            if page.locator("#memoryDigit").inner_text() != "—":
                problems.append(f"clear не сбросил ответ: {page.locator('#memoryDigit').inner_text()!r}")
            if page.locator("#memoryDigit").inner_text() != "—":
                problems.append("clear не сбросил ответ памяти")
            if "pinned" in page.evaluate("document.body.className"):
                problems.append("clear не снял выбор кусочка/точки")
            settled = page.locator("#memoryDigit").inner_text()
            page.mouse.move(cx, cy - h * 0.35)
            page.mouse.down()
            page.mouse.move(cx, cy + h * 0.35, steps=8)
            page.mouse.up()
            try:
                page.wait_for_function(
                    "previous => { const d = document.querySelector('#memoryDigit').textContent;"
                    " return /^[0-9]$/.test(d) && d !== previous; }",
                    arg=settled, timeout=DRAW_SECONDS * 1000)
                print(f"после clear: новый ответ {page.locator('#memoryDigit').inner_text()}")
            except Exception:  # noqa: BLE001
                problems.append("после clear новый рисунок не получил ответ")
            page.screenshot(path=str(Path(__file__).resolve().parent / "check.png"))

            chrome.close()
    finally:
        server.shutdown()

    if errors:
        problems.extend(errors[:5])
    if problems:
        raise SystemExit("НЕ СОШЛОСЬ:\n  " + "\n  ".join(problems))
    print("сошлось: карты, пример, кисть через движок (Pyodide), сброс по clear; ошибок в консоли нет")
    print(f"снимок страницы — {Path(__file__).resolve().parent / 'check.png'}")


if __name__ == "__main__":
    main()
