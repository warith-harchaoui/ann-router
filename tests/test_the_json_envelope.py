"""
Every JSON the CLI prints is one envelope, ``{ok, data, error}``.

The suite settled the contract on 2026-12-28 (see
:mod:`ann_router.envelope`). ``route``, ``build``, ``search``, ``bench`` and
``capabilities`` print JSON with no option, so each prints the envelope with
no option. A criterion the router refuses sets ``ok`` to false. ``route
--markdown`` stays a Markdown report, so its failures stay off stdout.
"""

from __future__ import annotations

import json

from click.testing import CliRunner

from ann_router import cli


def test_a_refused_criterion_is_a_failed_envelope() -> None:
    result = CliRunner().invoke(cli.cli, ["route", "--n-vectors", "10", "--dim", "0"])
    assert result.exit_code == 1
    assert json.loads(result.stdout) == {
        "ok": False,
        "data": None,
        "error": {"type": "ValueError", "message": "dim must be >= 1, got 0"},
    }
    assert result.stderr.startswith("Error: ValueError: ")


def test_a_markdown_failure_leaves_stdout_empty() -> None:
    result = CliRunner().invoke(cli.cli, ["route", "--n-vectors", "10", "--dim", "0", "--markdown"])
    assert result.exit_code == 1
    assert result.stdout == ""
