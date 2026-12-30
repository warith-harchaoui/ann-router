"""The hardware report: JSON-ready values, whatever the platform reports."""

from __future__ import annotations

import os

from ann_router import detect


def test_cpu_count_is_never_null_in_the_report(monkeypatch) -> None:
    """A sandbox where ``os.cpu_count()`` is None still reports a count."""
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    report = detect.hardware_report()
    assert isinstance(report["cpu_count"], int)
    assert report["cpu_count"] >= 1


def test_apple_silicon_follows_the_interpreter(monkeypatch) -> None:
    """Under Rosetta (x86_64 Python on a Mac) the arm64 paths are out of reach."""
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    assert detect._is_apple_silicon() is False
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    assert detect._is_apple_silicon() is True
    monkeypatch.setattr("platform.system", lambda: "Linux")
    assert detect._is_apple_silicon() is False
