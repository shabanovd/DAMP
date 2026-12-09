"""Заглушка Rerun для браузера: в Pyodide Rerun нет, а `damp.logging` импортирует его на уровне модуля.

Журнал при этом идёт в консоль (и в файл, если он открыт); окна Rerun в браузере нет — `is_enabled()` всегда False,
поэтому все вызовы отрисовки в `damp.logging` пропускаются штатной проверкой.
"""
from __future__ import annotations


def is_enabled() -> bool:
    """Rerun выключен: рисовать некуда."""
    return False


def _noop(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
    return None


class _Stub:
    """Что угодно из rerun: конструктор-пустышка, любой метод — пустышка."""

    def __init__(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
        pass

    def __getattr__(self, name: str):  # noqa: ANN201
        return _noop


def __getattr__(name: str):  # noqa: ANN201
    """Любое недостающее имя rerun — пустышка (rr.Image, rr.Points2D, rr.Scalars, ...)."""
    return _Stub
