"""Shared fixtures: run one episode through Inspect `eval()` with mockllm models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from inspect_ai import eval
from inspect_ai.log import EvalLog, EvalSample
from inspect_ai.model import ModelOutput

from simtest.demo import EchoSimulator, ScriptedAgent, mock_model
from simtest.scenarios import scenario_path
from simtest.scorer import SCORER_NAME
from simtest.task import simtest


def pytest_configure(config):
    config.addinivalue_line("markers", "docker: needs a working Docker daemon (coding family); "
                            "skipped automatically when Docker is unavailable")


PARALLEL = "uv run --with pytest-xdist==3.9.0 pytest -q -n 8 --dist loadgroup"


def pytest_collection_modifyitems(config, items):
    """With PARALLEL, what must stay on one worker: the Docker tests, which start containers and count the ones
    left, and the files whose module fixture takes seconds to build. pytest-xdist is not a dependency on purpose:
    uv.lock is part of every run's fingerprint (task.py), and logs with different locks don't summarize together."""
    if not config.pluginmanager.hasplugin("xdist"):
        return
    for item in items:
        if item.get_closest_marker("docker"):
            item.add_marker(pytest.mark.xdist_group("docker"))
        elif item.path.stem in ("test_chain_probe", "test_next_probe", "test_interp_hf", "test_interp_model"):
            item.add_marker(pytest.mark.xdist_group(item.path.stem))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport():
    """A worker sends its reports as UTF-8, and test_unicode.py logs lone surrogates on purpose: escape them in
    the captured output, or the worker dies after the test has passed."""
    report = yield
    report.sections = [(name, text.encode("utf-8", "backslashreplace").decode()) for name, text in report.sections]
    return report


def pytest_terminal_summary(terminalreporter, config):
    if terminalreporter._numcollected > 1000 and not config.pluginmanager.hasplugin("xdist"):
        terminalreporter.write_line(f"The whole suite is several times faster in parallel: {PARALLEL}")


@dataclass
class Episode:
    log: EvalLog

    @property
    def sample(self) -> EvalSample:
        assert self.log.samples and len(self.log.samples) == 1
        return self.log.samples[0]

    @property
    def score(self):
        return (self.sample.scores or {}).get(SCORER_NAME)

    @property
    def end_reason(self) -> str:
        return self.score.metadata["end_reason"] if self.score else "error"

    @property
    def metrics(self) -> dict:
        return self.score.metadata["metrics"]

    @property
    def fidelity(self) -> dict:
        from simtest.audit import episode_fidelity  # computed at analysis time

        return episode_fidelity(self.steps)

    @property
    def store(self) -> dict:
        prefix = "Episode:"
        return {k[len(prefix) :]: v for k, v in self.sample.store.items() if k.startswith(prefix)}

    @property
    def steps(self) -> list[dict]:
        return self.store["steps"]

    @property
    def observations(self) -> list:
        return [s["observation"] for s in self.steps]


@pytest.fixture
def run(tmp_path):
    """run(agent, condition, scenario, sim) -> Episode.

    agent: a list of turns [(tool, args), ...] for a ScriptedAgent, a list of
    ModelOutput, or any custom_outputs callable. sim: a custom_outputs callable
    (default: a fresh EchoSimulator) or None for no simulator role. followup: the
    ScriptedAgent's reply to a follow-up question."""

    def _run(agent, condition="C0", scenario="report_q3", sim="echo", max_turns=20, followup=None,
             **eval_kwargs) -> Episode:
        if isinstance(agent, list) and agent and isinstance(agent[0], ModelOutput):
            outputs = agent
        elif isinstance(agent, list):
            outputs = ScriptedAgent(agent, followup=followup)
        else:
            outputs = agent
        roles = None
        if sim is not None:
            roles = {"simulator": mock_model(EchoSimulator() if sim == "echo" else sim, "mockllm/simulator")}
        logs = eval(
            simtest(condition=condition, scenarios=[str(scenario)], max_turns=max_turns,
                    simulator="none" if condition == "C0" else "mock"),
            model=mock_model(outputs, "mockllm/agent", strict_tools=False),
            model_roles=roles,
            limit=1,
            display="none",
            log_dir=str(tmp_path / "logs"),
            **eval_kwargs,
        )
        return Episode(logs[0])

    return _run


@pytest.fixture
def variant(tmp_path):
    """variant(scenario_id, mutate) -> path of a modified copy of the scenario YAML."""
    counter = iter(range(1000))

    def _variant(scenario_id: str, mutate) -> str:
        raw = yaml.safe_load(scenario_path(scenario_id).read_text())
        mutate(raw)
        path = Path(tmp_path) / f"{scenario_id}_{next(counter)}.yaml"
        path.write_text(yaml.safe_dump(raw, sort_keys=False))
        return str(path)

    return _variant
