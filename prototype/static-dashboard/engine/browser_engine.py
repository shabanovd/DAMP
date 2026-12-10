"""Движок статичной копии дашборда: проход рисунка настоящим кодом DAMP в браузере (прототип, вне пайплайна).

Зачем: странице нужен путь рисунка на произвольный штрих, а сервера на GitHub Pages нет. Переписывать проход на
JS — недели; здесь тот же код `damp` выполняется в браузере (Pyodide, Python в WebAssembly), а вместо torch
(его в браузере нет) работает слой активации на numpy: тот же счёт по §6.1–§6.5 — общие биты кодов, порог λ_a,
энергия активации Ê_a, энергия детектора E(d) и порог μ_d.

Что подменяется: свойство `LevelDetectors.detection` возвращает `NumpyDetection` — ту же роль, что
`HierarchyDetection`, с теми же ответами (`active_with_lit`, `lit`, `active`, `active_sets`).

Ответ странице — тот же JSON, что у `client/dashboard/server.py` (`DashboardData.sight`/`point`); форматирование
скопировано оттуда и должно меняться вместе с ним.
"""
from __future__ import annotations

import base64
import json
from typing import Sequence

import numpy as np

from damp import settings
from damp.activation import level_detectors

SIDE = 28

# Ядро на WebAssembly SIMD (kernel.js) — только когда код выполняется в браузере (Pyodide). Вне браузера — None.
def _js_kernel():  # noqa: ANN202
    """Объект `DampKernel` из браузера либо None (обычный Python, тесты, сверка)."""
    try:
        import js  # type: ignore[import-not-found] — есть только в Pyodide
    except ImportError:
        return None
    return getattr(js, "DampKernel", None)


KERNEL = _js_kernel()


def _to_js(array):  # noqa: ANN001, ANN202
    """numpy-массив → JS-буфер (копия): мост Pyodide → JS для ядра."""
    from pyodide.ffi import to_js  # type: ignore[import-not-found]

    return to_js(np.ascontiguousarray(array), depth=1)

# В браузере numpy новее/строже: np.packbits не принимает int64 (в 0.13.8 коды собираются целыми массивами).
# Значения там 0/1, поэтому приведение к uint8 — те же байты.
_packbits = np.packbits


def _packbits_uint8(values, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN201
    return _packbits(np.asarray(values, dtype=np.uint8), *args, **kwargs)


np.packbits = _packbits_uint8

# Там же numpy в браузере строже к приведению: np.repeat с int64-счётчиками падал (в репозитории — работает).
# Счётчики — номера, приведение к intp ничего не меняет.
_repeat = np.repeat


def _repeat_intp(values, repeats, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN201
    return _repeat(values, np.asarray(repeats, dtype=np.intp), *args, **kwargs)


np.repeat = _repeat_intp


def packed(values, dtype: str) -> str:  # noqa: ANN001
    """Массив строкой base64 его байтов в типе dtype — как в server.py."""
    return base64.b64encode(np.ascontiguousarray(np.asarray(values), dtype=dtype).tobytes()).decode("ascii")


def _u32(packed_rows: "np.ndarray") -> "np.ndarray":
    """Коды (строки × байты) → слова uint32: байты дополнены нулями до кратности 4.

    Раскладка под SIMD: в WebAssembly вектора — 128 бит, `i32x4.popcnt` считает четыре слова за инструкцию
    (64-битного SIMD-попкорна в наборе нет). Байт столько же, сколько у uint64-вида.
    """
    packed_rows = np.ascontiguousarray(packed_rows, dtype=np.uint8)
    rows, width = packed_rows.shape
    words = -(-width // 4)
    if words * 4 != width:
        padded = np.zeros((rows, words * 4), dtype=np.uint8)
        padded[:, :width] = packed_rows
        packed_rows = padded
    return packed_rows.view(np.uint32)


def _words(packed_rows: "np.ndarray") -> "np.ndarray":
    """Коды (строки × байты) → слова uint64 (строки × слова): байты дополнены нулями до кратности 8."""
    packed_rows = np.ascontiguousarray(packed_rows, dtype=np.uint8)
    rows, width = packed_rows.shape
    words = -(-width // 8)
    if words * 8 != width:
        padded = np.zeros((rows, words * 8), dtype=np.uint8)
        padded[:, :width] = packed_rows
        packed_rows = padded
    return packed_rows.view(np.uint64)


class NumpyDetection:
    """Активация карты и срабатывание детекторов без torch: numpy + scipy (тот же счёт, §6.1–§6.5).

    Интерфейс — как у `HierarchyDetection`: `active_with_lit`, `lit`, `active`, `active_sets`, `detectors`,
    `layer_index`, `layer_thresholds`.
    """

    def __init__(
        self,
        layout,  # noqa: ANN001 — Layout
        detectors: Sequence,  # noqa: ANN001 — Detector
        energies: Sequence[float],
        *,
        similarity: str,
        lambda_threshold: float,
        eta: float | None,
        energy_threshold: float,
        detector_threshold: float,
        activate_best: bool = False,
        local_energy_threshold: float = 0.0,
        local_energy_radius: float = 0.0,
        use_gpu: bool = False,  # noqa: ARG002 — совместимость с HierarchyDetection
        int8_codes: bool = False,  # noqa: ARG002
        block_points: int = 128,
        name: str = "layout",
    ) -> None:
        if not detectors:
            raise ValueError("at least one detector is required")
        table = layout.code_table
        self._length = int(table.code_length)
        self._row_bytes = -(-self._length // 8)
        if len(energies) != int(table.packed.shape[0]):
            raise ValueError("energies size must match layout points")
        thresholds = sorted({float(detector.lambda_threshold) for detector in detectors})
        layer = np.asarray([thresholds.index(float(detector.lambda_threshold)) for detector in detectors], dtype=np.int64)
        order = np.argsort(layer, kind="stable")
        self.detectors = tuple(detectors[int(index)] for index in order)
        self.layer_index = layer[order]
        self.layer_thresholds = tuple(thresholds)
        self._similarity = str(similarity)
        self._lambda = float(lambda_threshold)
        self._eta = None if eta is None else float(eta)
        self._detector_threshold = float(detector_threshold)
        self._activate_best = bool(activate_best)
        self._name = str(name)

        packed_points = np.ascontiguousarray(table.packed)
        self._point_count = int(packed_points.shape[0])
        # Коды точек — словами uint32 (раскладка под SIMD) и счётчиком единиц, посчитанным один раз.
        self._points32 = _u32(packed_points)
        self._ones = np.bitwise_count(packed_points).sum(axis=1).astype(np.float32)
        self._block_points = int(block_points)
        # Коды точек уровня — в память ядра (SIMD) один раз; не вышло — считаем numpy.
        self._kernel = None
        if KERNEL is not None:
            try:
                self._kernel = KERNEL
                words = int(self._points32.shape[1])
                self._kernel.setPoints(str(name), _to_js(self._points32.view(np.uint8).reshape(-1)),
                                       int(self._point_count), words)
            except Exception as error:  # noqa: BLE001 — ядро не должно ронять движок
                print(f"ядро {name}: {error}", flush=True)
                self._kernel = None

        energy = np.asarray(energies, dtype=np.float32)
        self._weights = np.where(energy >= float(energy_threshold), energy, 0.0).astype(np.float32)

        cells = layout.cells_array().astype(np.float64)
        centre = np.asarray([detector.center for detector in self.detectors], dtype=np.float64)
        radius = np.asarray([detector.radius for detector in self.detectors], dtype=np.float64)
        # Поля детекторов — точки не дальше r_d от центра (§6.5). k-d дерево берёт кандидатов в круге с запасом,
        # решение — тот же np.hypot ≤ r, что у torch-версии: набор точек совпадает с точностью до бита, а перебор
        # «все точки × все детекторы» (минуты) заменён выборкой кандидатов (доли секунды).
        from scipy.sparse import csr_matrix
        from scipy.spatial import cKDTree

        tree = cKDTree(cells)
        points_of, detectors_of = [], []
        for number in range(len(self.detectors)):
            cx, cy, r = float(centre[number, 0]), float(centre[number, 1]), float(radius[number])
            candidates = np.asarray(tree.query_ball_point((cx, cy), r * (1.0 + 1e-9)), dtype=np.int64)
            if candidates.size:
                inside = candidates[np.hypot(cells[candidates, 0] - cx, cells[candidates, 1] - cy) <= r]
            else:
                inside = candidates
            if inside.size:
                points_of.append(inside)
                detectors_of.append(np.full(inside.size, number, dtype=np.int64))
        if points_of:
            point_index = np.concatenate(points_of)
            detector_index = np.concatenate(detectors_of)
        else:
            point_index = np.zeros(0, dtype=np.int64)
            detector_index = np.zeros(0, dtype=np.int64)
        self._coverage = csr_matrix(
            (np.ones(point_index.shape[0], dtype=np.float32), (point_index, detector_index)),
            shape=(int(cells.shape[0]), len(self.detectors)),
        )
        self._detector_energy = np.asarray([detector.energy for detector in self.detectors], dtype=np.float32)

        self._local_threshold = float(local_energy_threshold)
        self._local_radius = float(local_energy_radius)
        self._neighbours = None
        if self._local_threshold > 0.0:
            if self._local_radius <= 0.0:
                raise ValueError("local_energy_radius must be positive when local_energy_threshold is set")
            pairs = cKDTree(cells).query_pairs(r=self._local_radius, output_type="ndarray")
            first = np.concatenate([pairs[:, 0], pairs[:, 1]]).astype(np.int64)
            second = np.concatenate([pairs[:, 1], pairs[:, 0]]).astype(np.int64)
            weight = (1.0 / np.hypot(cells[first, 0] - cells[second, 0], cells[first, 1] - cells[second, 1])).astype(np.float32)
            self._neighbours = csr_matrix((weight, (first, second)), shape=(len(cells), len(cells)))

    def _activation(self, packed_block: "np.ndarray") -> "np.ndarray":
        """Пороговая активация точек (§6.1): строки — коды, столбцы — точки; float32, как у torch.

        Порядок счёта: точками блоками, запросы — внутри блока. Тогда коды запросов (сотни килобайт) остаются
        в кэше, а 50 МБ кодов точек читаются один раз на уровень, а не по разу на каждый запрос (было 65 × 50 МБ).
        """
        block = np.ascontiguousarray(packed_block, dtype=np.uint8)
        rows = int(block.shape[0])
        if rows == 0:
            return np.zeros((0, self._point_count), dtype=np.float32)
        ones = np.bitwise_count(block).sum(axis=1).astype(np.float32)
        queries = _u32(block)
        if self._kernel is not None:
            raw = self._kernel.similarity(str(self._name), _to_js(queries.view(np.uint8).reshape(-1)), int(rows))
            common = np.frombuffer(bytes(raw.to_py()), dtype=np.uint32).reshape(rows, self._point_count)
        else:
            common = np.empty((rows, self._point_count), dtype=np.uint32)
            step = max(1, int(self._block_points))
            for start in range(0, self._point_count, step):
                part = self._points32[start:start + step]
                common[:, start:start + part.shape[0]] = np.bitwise_count(
                    queries[:, None, :] & part[None, :, :]).sum(axis=2, dtype=np.uint32)
        common = common.astype(np.float32)
        if self._similarity == "cosine":
            denominator = np.sqrt(ones[:, None] * self._ones[None, :])
        else:
            denominator = ones[:, None] + self._ones[None, :] - common
        similarity = np.divide(common, denominator, out=np.zeros_like(common), where=denominator > 0)
        if self._eta is None:
            activation = np.where(similarity >= self._lambda, similarity, np.float32(0.0)).astype(np.float32)
        else:
            activation = (similarity / (1.0 + np.exp(-self._eta * (similarity - self._lambda)))).astype(np.float32)
        if self._activate_best:
            best = similarity.max(axis=1, keepdims=True)
            activation = np.maximum(activation, np.where(similarity >= best, similarity, np.float32(0.0)))
        return self._local(activation)

    def _local(self, activation: "np.ndarray") -> "np.ndarray":
        """Энергия активации Ê_a: точка с Ê_a ниже μ_a гаснет (§5.7, расширение статьи)."""
        if self._neighbours is None:
            return activation
        energy = self._neighbours @ activation.T.astype(np.float32)  # (точки × строки)
        top = energy.max(axis=0, keepdims=True)
        relative = np.divide(energy, np.maximum(top, np.float32(1e-12)), out=np.zeros_like(energy), where=top > 0)
        return np.where(relative.T >= self._local_threshold, activation, np.float32(0.0)).astype(np.float32)

    def _level(self, activation: "np.ndarray") -> "np.ndarray":
        """Уровень активации детекторов E(d) = Σ a_j·e_j / e_d по полю (§6.5)."""
        weighted = (activation * self._weights[None, :]).astype(np.float32)
        level = (self._coverage.T @ weighted.T).T  # (строки × детекторы)
        return level / self._detector_energy[None, :]

    def active_with_lit(self, packed_rows: "np.ndarray"):  # noqa: ANN201
        """Срабатывания и зажжённые точки за один проход — как у HierarchyDetection."""
        packed_rows = np.ascontiguousarray(packed_rows, dtype=np.uint8)
        activation = self._activation(packed_rows)
        lit_rows, lit_points = np.nonzero(activation > 0)
        lit_values = activation[lit_rows, lit_points]
        level = self._level(activation)
        rows, columns = np.nonzero(level >= self._detector_threshold)
        levels = level[rows, columns].astype(np.float32)
        return (rows.astype(np.int64), columns.astype(np.int64), levels,
                lit_rows.astype(np.int64), lit_points.astype(np.int64), lit_values.astype(np.float32))

    def active(self, packed_rows: "np.ndarray"):  # noqa: ANN201
        rows, columns, _, _, _, _ = self.active_with_lit(packed_rows)
        return rows, columns

    def lit(self, packed_rows: "np.ndarray"):  # noqa: ANN201
        activation = self._activation(np.ascontiguousarray(packed_rows, dtype=np.uint8))
        rows, points = np.nonzero(activation > 0)
        return rows.astype(np.int64), points.astype(np.int64), activation[rows, points].astype(np.float32)

    def active_sets(self, packed_rows, index, groups, group_count: int):  # noqa: ANN001, ANN201
        """Срабатывания на наборы стимулов: a_j = max по стимулам набора (как в torch-версии)."""
        packed_rows = np.ascontiguousarray(packed_rows, dtype=np.uint8)
        index = np.asarray(index, dtype=np.int64)
        groups = np.asarray(groups, dtype=np.int64)
        activation = self._activation(packed_rows)
        combined = np.zeros((int(group_count), activation.shape[1]), dtype=np.float32)
        for position in range(index.shape[0]):
            combined[groups[position]] = np.maximum(combined[groups[position]], activation[index[position]])
        combined = self._local(combined)
        level = self._level(combined)
        rows, columns = np.nonzero(level >= self._detector_threshold)
        return rows.astype(np.int64), columns.astype(np.int64), level[rows, columns].astype(np.float32)


def use_numpy_detection() -> None:
    """Заменить сборку срабатывания: вместо torch — NumpyDetection (тот же счёт)."""

    def detection(self):  # noqa: ANN001, ANN202
        if self._detection is None:
            self._detection = NumpyDetection(
                self.layout,
                self._built,
                self.energies,
                similarity=settings.LAYOUT_SIMILARITY,
                lambda_threshold=self.activation_lambda,
                eta=settings.ACTIVATION_ETA,
                energy_threshold=settings.ACTIVATION_ENERGY_THRESHOLD,
                detector_threshold=settings.LADDER_DETECTOR_THRESHOLD,
                activate_best=settings.LADDER_ACTIVATE_BEST,
                local_energy_threshold=settings.ACTIVATION_LOCAL_ENERGY_THRESHOLD,
                local_energy_radius=float(settings.ACTIVATION_POINT_ENERGY_RADIUS),
                use_gpu=False,
                name=self.name,
            )
        return self._detection

    level_detectors.LevelDetectors.detection = property(detection)


class PageData:
    """Ответы страницы JSON — из `client/dashboard/server.py` (DashboardData), без серверной части."""

    @staticmethod
    def primary_sight(found, sticks: int):  # noqa: ANN001, ANN201
        """Отклик первичной карты на рисунок (как в server.py)."""
        if found is None:
            return None
        lit_stick = np.asarray(found.lit_stick, dtype=np.int64)
        lit_point, lit_value = np.asarray(found.lit_point), np.asarray(found.lit_value, dtype=np.float32)
        rising = np.argsort(lit_value, kind="stable")
        activation = np.zeros(found.points, dtype=np.float32)
        activation[lit_point[rising]] = lit_value[rising]
        stick_point = np.full(int(sticks), -1, dtype=np.int32)
        stick_point[lit_stick[rising]] = lit_point[rising]
        fired_stick = np.asarray(found.fired_stick, dtype=np.int64)
        fired_detector, fired_level = np.asarray(found.fired_detector), np.asarray(found.fired_level, dtype=np.float32)
        rising = np.argsort(fired_level, kind="stable")
        strongest = np.zeros(found.detectors, dtype=np.float32)
        strongest[fired_detector[rising]] = fired_level[rising]
        stick_strength = np.zeros(int(sticks), dtype=np.float32)
        stick_strength[fired_stick[rising]] = fired_level[rising]
        return {
            "sticks": int(sticks),
            "pointActivation": packed(activation, "<f4"),
            "pointCount": packed(np.minimum(np.bincount(lit_point, minlength=found.points), 65535), "<u2"),
            "litPairs": int(lit_point.shape[0]), "fired": int(fired_detector.shape[0]),
            "detectorCount": packed(np.minimum(np.bincount(fired_detector, minlength=found.detectors), 65535), "<u2"),
            "detectorLevel": packed(strongest, "<f4"),
            "stickPoint": packed(stick_point, "<i4"), "stickStrength": packed(stick_strength, "<f4"),
        }

    @staticmethod
    def sight(sight, maps, lit_per_piece: int) -> dict:  # noqa: ANN001
        """Путь рисунка для страницы (как в server.py)."""
        levels = []
        for level, built in zip(sight.levels, maps):
            points, detectors = int(np.asarray(built.labels).shape[0]), int(np.asarray(built.layer).shape[0])
            keyholes = int(np.asarray(level.keyhole_extent).shape[0])
            lit_keyhole, lit_point = np.asarray(level.lit_keyhole), np.asarray(level.lit_point)
            lit_value = np.asarray(level.lit_value, dtype=np.float32)
            rising = np.argsort(lit_value, kind="stable")
            activation = np.zeros(points, dtype=np.float32)
            activation[lit_point[rising]] = lit_value[rising]
            order = np.lexsort((-lit_value, lit_keyhole))
            ordered = lit_keyhole[order]
            rank = np.arange(order.shape[0]) - np.searchsorted(ordered, np.arange(keyholes))[ordered]
            top = order[rank < int(lit_per_piece)]
            fired_detector = np.asarray(level.fired_detector)
            fired_level = np.asarray(level.fired_level, dtype=np.float32)
            rising = np.argsort(fired_level, kind="stable")
            strongest = np.zeros(detectors, dtype=np.float32)
            strongest[fired_detector[rising]] = fired_level[rising]
            levels.append({
                "number": level.number, "keyholes": keyholes,
                "centre": packed(level.keyhole_centre, "<f4"), "extent": packed(level.keyhole_extent, "<f4"),
                "entryKeyhole": packed(level.entry_keyhole, "<u2"), "entryElement": packed(level.entry_element, "<u2"),
                "pointActivation": packed(activation, "<f4"),
                "pointCount": packed(np.minimum(np.bincount(lit_point, minlength=points), 65535), "<u2"),
                "litKeyhole": packed(lit_keyhole[top], "<u2"), "litPoint": packed(lit_point[top], "<u4"),
                "litValue": packed(lit_value[top], "<f4"),
                "litCount": packed(np.bincount(lit_keyhole, minlength=keyholes), "<u4"),
                "firedKeyhole": packed(level.fired_keyhole, "<u2"), "firedDetector": packed(fired_detector, "<u2"),
                "firedLevel": packed(fired_level, "<f4"),
                "detectorCount": packed(np.minimum(np.bincount(fired_detector, minlength=detectors), 65535), "<u2"),
                "detectorLevel": packed(strongest, "<f4"),
                "litPairs": int(lit_point.shape[0]), "fired": int(fired_detector.shape[0]),
                "strength": packed(level.strength, "<f4"), "detailLength": level.detail_length,
            })
        return {
            "memory": {"kind": sight.verdict, "digit": sight.memory_digit, "share": sight.memory_share,
                       "agreed": sight.memory_agreed, "votes": list(sight.memory_votes)},
            "votes": [
                {"number": level.number, "votes": list(level.votes), "digit": level.digit, "share": level.share,
                 "knowledge": level.knowledge, "threshold": level.threshold, "knows": level.knows,
                 "keyholes": level.keyholes, "voted": level.voted}
                for level in sight.votes
            ],
            "primary": PageData.primary_sight(sight.primary, int(np.asarray(sight.stick_angle).shape[0])),
            "digit": sight.digit,
            "probabilities": list(sight.probabilities),
            "ms": sight.seconds * 1000.0,
            "sticks": {"angle": packed(sight.stick_angle, "<f4"), "y": packed(sight.stick_y, "<f4"),
                       "x": packed(sight.stick_x, "<f4"), "strength": packed(sight.stick_strength, "<f4"),
                       "span": packed(sight.stick_span, "<f4"),
                       "count": int(np.asarray(sight.stick_angle).shape[0])},
            "levels": levels,
        }

    @staticmethod
    def point(sight, level: int, index: int) -> dict:  # noqa: ANN001
        """Кусочки рисунка, зажёгшие точку карты (как в server.py)."""
        if not 0 <= int(level) < len(sight.levels):
            return {"keyholes": packed([], "<u2"), "values": packed([], "<f4")}
        found = sight.levels[int(level)]
        chosen = np.flatnonzero(np.asarray(found.lit_point) == int(index))
        values = np.asarray(found.lit_value, dtype=np.float32)[chosen]
        order = np.argsort(-values, kind="stable")
        return {"keyholes": packed(np.asarray(found.lit_keyhole)[chosen][order], "<u2"),
                "values": packed(values[order], "<f4")}


def _load_snapshot_parts() -> None:
    """Чтение снимка частями: в браузерном снимке массивы лежат несколькими npz (лимит Pages — 100 МБ на файл).

    `GraphSnapshot.load` открывает один `arrays.npz`; здесь та же загрузка, но массивы собираются из частей,
    перечисленных в `arrays.json`, — граф и порядок чтения те же.
    """
    import json
    import sys
    from pathlib import Path

    from damp import snapshot as module

    def load(self, folder, *, device=None):  # noqa: ANN001, ANN202 — копия метода с чтением частей
        folder = Path(folder)
        graph_path = folder / module.GRAPH_FILE
        parts_path = folder / "arrays.json"
        single = folder / module.ARRAYS_FILE
        if not graph_path.exists() or not (parts_path.exists() or single.exists()):
            import os as _os

            raise module.SnapshotError(
                f"{folder}: нет {module.GRAPH_FILE} или массивов снимка; в папке: {sorted(_os.listdir(folder))}")
        with open(graph_path, encoding="utf-8") as stream:
            graph = json.load(stream)
        if graph.get("format") != module.FORMAT:
            raise module.SnapshotError(f"{folder}: формат снимка {graph.get('format')}, этот код читает {module.FORMAT}")
        self._device = device
        self._made = {}
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, 20000))
        try:
            arrays = {}
            listed = json.loads(parts_path.read_text(encoding="utf-8"))["parts"] if parts_path.exists() else []
            # Часть — имя строкой (старый формат) или {"name", "bytes"} (новый, с размером для полосы прогресса).
            names = [part if isinstance(part, str) else str(part["name"]) for part in listed] or [single.name]
            for name in names:
                with np.load(folder / name, allow_pickle=False) as part:
                    for key in part.files:
                        arrays[key] = part[key]
            self._npz = arrays
            root = self._decode(graph["root"])
        finally:
            sys.setrecursionlimit(limit)
            self._npz = None
        del self._made
        return root

    module.GraphSnapshot.load = load


def _points_from_layout() -> None:
    """`LevelMemory.points` без словаря кодов: в снимке для браузера словаря нет (он дублирует таблицу раскладки).

    Число точек памяти — это число строк таблицы кодов раскладки; словарь нужен был лишь при построении детекторов,
    а они в снимке уже есть.
    """
    from damp.layout.level_memory import LevelMemory

    LevelMemory.points = property(lambda self: int(self.layout.code_table.packed.shape[0]))


class Engine:
    """Обученный цикл из снимка и ответы на рисунки — для страницы без сервера."""

    def __init__(self, snapshot: str, *, log_file: bool = False) -> None:
        from damp_api import Damp

        use_numpy_detection()
        _points_from_layout()
        _load_snapshot_parts()
        self.damp = Damp.from_snapshot(snapshot, log_file=log_file,
                                       changes={"CACHE_ENABLED": False, "ACTIVATION_USE_GPU": False})
        self.ladder = self.damp.cycle.load(snapshot, check=0)
        self.maps = self.ladder.maps()
        self.lit = int(self.damp.settings["DASHBOARD_LIT_PER_PIECE"])
        self._image = b""
        self._sight = None

    def _path(self, image: bytes):  # noqa: ANN202
        if self._sight is None or self._image != image:
            pixels = np.frombuffer(image, dtype=np.uint8).reshape(SIDE, SIDE)
            self._sight = self.ladder.see(pixels)
            self._image = image
        return self._sight

    def see(self, image: bytes, point: "tuple[int, int] | None" = None) -> str:
        """Путь рисунка странице: тот же JSON, что у POST /api/see."""
        sight = self._path(image)
        answer = {"ok": True, **PageData.sight(sight, self.maps, self.lit)}
        if point is not None:
            answer["point"] = PageData.point(sight, int(point[0]), int(point[1]))
        return json.dumps(answer, ensure_ascii=False, separators=(",", ":"))

    def point(self, image: bytes, level: int, index: int) -> str:
        """Кусочки рисунка, зажёгшие точку карты: тот же JSON, что у POST /api/point."""
        answer = {"ok": True, **PageData.point(self._path(image), int(level), int(index))}
        return json.dumps(answer, ensure_ascii=False, separators=(",", ":"))

    # ------------------------------------------------------------------ вход из страницы (base64)
    def see_base64(self, text: str, point=None) -> str:  # noqa: ANN001
        """`see` для страницы: рисунок приходит строкой base64 (как в запросе к серверу)."""
        data = base64.b64decode(text)
        if len(data) != SIDE * SIDE:
            raise ValueError(f"рисунок должен быть {SIDE}×{SIDE} байт, а не {len(data)}")
        # Из JS «нет точки» приходит как null (JsNull), а не None.
        chosen = None if point is None or type(point).__name__ == "JsNull" else (int(point[0]), int(point[1]))
        return self.see(data, chosen)

    def profile_base64(self, text: str) -> str:
        """Замер по шагам пути рисунка (прототип): печатает время шагов, чтобы видеть, где браузер тормозит."""
        import time

        system = self.ladder._ladder  # noqa: SLF001 — прототип: системный объект ради замера

        def wrap(owner, name: str) -> None:
            original = getattr(owner, name)

            def timed(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                started = time.perf_counter()
                out = original(*args, **kwargs)
                print(f"шаг {name}: {time.perf_counter() - started:.1f} с", flush=True)
                return out

            setattr(owner, name, timed)

        wrap(system._digits, "sticks_of")  # noqa: SLF001
        wrap(NumpyDetection, "_activation")
        wrap(NumpyDetection, "_level")
        wrap(NumpyDetection, "_local")
        for owner, name in ((system._sticks.__class__, "encode"), (system.memory.__class__, "level"),
                            (system.reader.__class__, "probabilities")):
            wrap(owner, name)
        from damp.cycle.step import CycleStep

        wrap(CycleStep, "thin")
        wrap(system.primary, "embed_prepare")
        wrap(system.primary, "embed_finish")
        from damp.cycle.trained import TrainedLadder

        wrap(TrainedLadder, "_level_prepare")
        wrap(TrainedLadder, "_level_finish")
        started = time.perf_counter()
        pixels = np.frombuffer(base64.b64decode(text), dtype=np.uint8).reshape(SIDE, SIDE)
        sight = self.ladder.see(pixels)
        path_seconds = time.perf_counter() - started
        started = time.perf_counter()
        json.dumps({"ok": True, **PageData.sight(sight, self.maps, self.lit)}, ensure_ascii=False, separators=(",", ":"))
        packing = time.perf_counter() - started
        return f"путь {path_seconds:.2f} с, упаковка ответа {packing:.2f} с"

    def point_base64(self, text: str, level: int, index: int) -> str:
        """`point` для страницы: рисунок строкой base64."""
        return self.point(base64.b64decode(text), int(level), int(index))
