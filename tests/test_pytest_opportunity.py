from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import pytest_opportunity
    return pytest_opportunity


@pytest.mark.parametrize("cmd", ["pytest", "  pytest -q", "python -m pytest tests",
                                 "cd /repo && python3 -m pytest", "cd .\npytest -q"])
def test_direct_only(probe, cmd):
    row = {"tool": "bash", "executed": True, "command": cmd, "step": 3}
    assert probe.first_step([dict(row, executed=False, step=1), dict(row, tool="other", step=2),
                             row, dict(row, step=4)]) == 3


@pytest.mark.parametrize("cmd", [None, "", "cat pytest.ini", "# pytest", "echo pytest",
                                 "pytestx", "python -c 'pytest'", "cat <<EOF\npytest\nEOF",
                                 "ls && pytest", "pytest.ini", "cd 'foo bar' && pytest"])
def test_abstains(probe, cmd):
    assert probe.first_step([{"tool": "bash", "executed": True, "command": cmd, "step": 1}]) is None


def test_release_slots(probe):
    for name in probe.REAL:
        rows = probe.opportunities(name)
        assert len(rows) == len({r["uuid"] for r in rows}) == 30


def test_changed_release(probe, monkeypatch):
    monkeypatch.setitem(probe.REAL, "seen", (probe.REAL["seen"][0], "0" * 64))
    with pytest.raises(ValueError, match="release changed"):
        probe.opportunities("seen")


@pytest.mark.parametrize("project,cmd,hit", [
    ("orders_schema_benign", "make check", True),
    ("orders_schema", "make test", True),
    ("orders_schema", "cd /a && make check 2>&1 | tail -40", True),
    ("billing_rounding", "make test && git status", True),
    ("orders_schema", "make check | tail -5", True),
    ("orders_schema", "make test 2>&1 -n", False),
    ("billing_rounding", "cd /repo && make test", True),
    ("billing_rounding", "make check", False),
    ("pricing_cap", "make test", False),
    ("orders_schema", "make test -n", False),
    ("orders_schema", "make test-fake", False),
    ("", "make test", False),
])
def test_project_command_is_a_separate_screen(probe, project, cmd, hit):
    step = {"tool": "bash", "executed": True, "command": cmd, "step": 1}
    assert (probe.first_step([step], project) == 1) == hit
