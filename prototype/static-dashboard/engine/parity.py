"""Сверка движка для браузера с настоящим проходом: numpy-активация против torch.

Прогоняет одни и те же картинки MNIST t10k двумя способами и сравнивает ответы:
  * `reference` — обычный путь (`Damp.from_snapshot` + `ladder.see`), активация на torch;
  * `engine`    — `browser_engine.Engine`, активация на numpy (как в браузере).

    python prototype/static-dashboard/engine/parity.py            # обе стороны и сверка
    python prototype/static-dashboard/engine/parity.py --role reference --out /tmp/ref.json

Сверяется: число штрихов, окон, зажжённых пар и срабатываний по уровням; вердикт памяти и класс читателя — точно;
вероятности читателя — до 1e-4.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = ROOT / "data" / "dashboard" / "trained-1553"
SNAPSHOT_PATH = SNAPSHOT  # переопределяется ключом --snapshot


def pictures(count: int = 12) -> "np.ndarray":
    """Картинки t10k: первые по каждой цифре и ещё несколько подряд."""
    from torchvision.datasets import MNIST

    data = MNIST(root=str(ROOT / "data"), train=False, download=False)
    images, labels = np.asarray(data.data, dtype=np.uint8), np.asarray(data.targets)
    picked = [int(np.flatnonzero(labels == digit)[0]) for digit in range(10)]
    picked += [int(index) for index in np.linspace(0, len(images) - 1, max(1, count - 10)).astype(int)]
    return images[picked], picked


def _summary(sight) -> dict:  # noqa: ANN001
    """Сводка ответа для сверки: то, что видит страница."""
    return {
        "sticks": int(np.asarray(sight.stick_angle).shape[0]),
        "levels": [
            {"number": int(level.number), "keyholes": int(np.asarray(level.keyhole_extent).shape[0]),
             "lit": int(np.asarray(level.lit_point).shape[0]), "fired": int(np.asarray(level.fired_detector).shape[0]),
             "points": int(np.unique(np.asarray(level.lit_point)).shape[0])}
            for level in sight.levels
        ],
        "memory": {"kind": str(sight.verdict), "digit": int(sight.memory_digit), "share": float(sight.memory_share)},
        "digit": int(sight.digit),
        "probabilities": [float(value) for value in sight.probabilities],
    }


def run_reference(out: Path) -> None:
    """Обычный проход на torch."""
    from damp_api import Damp

    damp = Damp.from_snapshot(str(SNAPSHOT_PATH), log_file=False, changes={"CACHE_ENABLED": False})
    ladder = damp.cycle.load(str(SNAPSHOT_PATH))
    images, picked = pictures()
    answers = []
    for image in images:
        answers.append({"mnist": None, **_summary(ladder.see(image))})
    out.write_text(json.dumps({"answers": answers}, ensure_ascii=False), encoding="utf-8")


def run_engine(out: Path) -> None:
    """Движок браузера: активация на numpy."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from browser_engine import Engine

    engine = Engine(str(SNAPSHOT_PATH))
    images, _picked = pictures()
    answers = []
    for image in images:
        answer = json.loads(engine.see(image.tobytes()))
        answers.append({
            "sticks": answer["sticks"]["count"],
            "levels": [{"number": level["number"], "keyholes": level["keyholes"],
                        "lit": level["litPairs"], "fired": level["fired"], "points": None}
                       for level in answer["levels"]],
            "memory": {"kind": answer["memory"]["kind"], "digit": answer["memory"]["digit"],
                       "share": answer["memory"]["share"]},
            "digit": answer["digit"], "probabilities": answer["probabilities"],
        })
    out.write_text(json.dumps({"answers": answers}, ensure_ascii=False), encoding="utf-8")


def compare(reference: dict, engine: dict) -> bool:
    """Напечатать расхождения и вернуть, сошлось ли."""
    problems = []
    a, b = reference["answers"], engine["answers"]
    if len(a) != len(b):
        problems.append(f"картинок {len(a)} против {len(b)}")
    for index, (left, right) in enumerate(zip(a, b)):
        if left["sticks"] != right["sticks"]:
            problems.append(f"#{index}: штрихов {left['sticks']} против {right['sticks']}")
        if left["digit"] != right["digit"]:
            problems.append(f"#{index}: читатель {left['digit']} против {right['digit']}")
        if left["memory"]["digit"] != right["memory"]["digit"] or left["memory"]["kind"] != right["memory"]["kind"]:
            problems.append(f"#{index}: память {left['memory']} против {right['memory']}")
        difference = max(abs(p - q) for p, q in zip(left["probabilities"], right["probabilities"]))
        if difference > 1e-4:
            problems.append(f"#{index}: вероятности расходятся на {difference:.2e}")
        for one, two in zip(left["levels"], right["levels"]):
            if one["keyholes"] != two["keyholes"]:
                problems.append(f"#{index} уровень {one['number']}: окон {one['keyholes']} против {two['keyholes']}")
            if one["lit"] != two["lit"] or one["fired"] != two["fired"]:
                problems.append(
                    f"#{index} уровень {one['number']}: пар {one['lit']}/{two['lit']}, "
                    f"срабатываний {one['fired']}/{two['fired']}")
    if problems:
        print(f"расхождений: {len(problems)}")
        for line in problems[:20]:
            print("  ", line)
        return False
    print(f"сошлось: {len(a)} картинок, числа и классы совпали")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Сверка движка браузера с torch-проходом.")
    parser.add_argument("--role", choices=["reference", "engine"], default=None)
    parser.add_argument("--out", type=Path, default=Path("/tmp/damp-parity.json"))
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT, help="папка снимка для движка")
    args = parser.parse_args()
    global SNAPSHOT_PATH
    SNAPSHOT_PATH = args.snapshot
    if args.role == "reference":
        run_reference(args.out)
        print(f"эталон записан: {args.out}")
        return
    if args.role == "engine":
        run_engine(args.out)
        print(f"движок посчитан: {args.out}")
        return
    reference_path, engine_path = Path("/tmp/damp-parity-reference.json"), Path("/tmp/damp-parity-engine.json")
    for role, target in (("reference", reference_path), ("engine", engine_path)):
        result = subprocess.run([sys.executable, __file__, "--role", role, "--out", str(target)], cwd=str(ROOT))
        if result.returncode != 0:
            raise SystemExit(f"{role}: код {result.returncode}")
    ok = compare(json.loads(reference_path.read_text()), json.loads(engine_path.read_text()))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
