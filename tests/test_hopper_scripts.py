"""explore/hopper/: the Slurm job that serves both models on two GPUs (serve.slurm), the laptop script
that submits one job per chunk of a plan (submit_chunks.sh), and the one that runs each chunk on its
job's servers (run_chunks.sh).

Nothing reaches a cluster: serve.slurm runs under bash with a stub serve.sh, curl and hostname, and
the laptop scripts with stubs for ssh (the login host: sbatch, squeue, the status files, scancel),
uv (simtest plan and run) and the rest. Each stub records its calls.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SLURM = REPO / "explore" / "hopper" / "serve.slurm"
SUBMIT = REPO / "explore" / "hopper" / "submit_chunks.sh"
RUN = REPO / "explore" / "hopper" / "run_chunks.sh"
CONFIG = "configs/coding/pilot.yaml"   # name: n2-pilot
BASH, ZSH = shutil.which("bash"), shutil.which("zsh")
HEAD = "0123456789abcdef0123456789abcdef01234567"
REC = 'echo "$(basename "$0") $*" >> "$STATE/calls.log"\n'


def stub_dir(tmp_path: Path, stubs: dict[str, str]) -> Path:
    d = tmp_path / "stubs"
    d.mkdir(exist_ok=True)
    for name, body in stubs.items():
        (d / name).write_text("#!/bin/sh\n" + body)
        (d / name).chmod(0o755)
    return d


# --- serve.slurm ------------------------------------------------------------------------------------

FAKE_SERVE = """#!/bin/sh
# stands in for explore/colab_probe/serve.sh: the dry run prints a profile; the real run "serves"
if [ "${DRY_RUN:-}" = 1 ]; then echo "profile: ${FAKE_PROFILE:-two-gpu} (2 GPU of 81559 MiB), vllm 0.32.0, work $WORK"; exit 0; fi
echo "serve WORK=$WORK MIX=${MIX:-} SIM_QUANT=${SIM_QUANT:-}" >> "$STATE/calls.log"
mkdir -p "$WORK/probe"
touch "$STATE/serving"
# each "server" is its own process group, as setsid starts vLLM, and serve.sh records it
if [ -n "${FAKE_SERVERS:-}" ]; then
  mkdir -p "${PID_DIR:-$WORK/probe}"
  for name in agent simulator; do
    # FAKE_STUBBORN: a server that ignores TERM, so cleanup must wait and KILL it
    if [ -n "${FAKE_STUBBORN:-}" ]; then cmd='["sh", "-c", "trap \\"\\" TERM; sleep 60"]'; else cmd='["sleep", "60"]'; fi
    pid=$("$PYTHON" -c "import subprocess; print(subprocess.Popen($cmd, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid)")
    echo "$pid" > "${PID_DIR:-$WORK/probe}/$name.pid"
    echo "$pid" >> "$STATE/server-pids"
    # FAKE_SLOW: the agent is up and the simulator still loading when the job is cancelled
    [ -z "${FAKE_SLOW:-}" ] || { touch "$STATE/agent-up"; sleep "$FAKE_SLOW"; exit 1; }
  done
fi
[ -n "${NO_SERVER_LINES:-}" ] || echo "gpu: stand-in" > "$WORK/probe/server.txt"
exit "${SERVE_RC:-0}"
"""
# nothing answers before serve.sh has served (or STALE: a server left from an earlier job answers);
# then healthy for HEALTHY_CHECKS calls, then down; it copies the status file the first time it is asked
SLURM_CURL = """if [ ! -e "$STATE/serving" ]; then [ -n "${STALE:-}" ] && exit 0; exit 7; fi
""" + REC + """[ -e "$STATE/status-at-first-check" ] || cp "$STATUS_DIR/42" "$STATE/status-at-first-check"
n=$(grep -c '^curl' "$STATE/calls.log")
[ "$n" -le "${HEALTHY_CHECKS:-1000000}" ] && exit 0
exit 7
"""


def run_slurm(tmp_path: Path, env: dict | None = None, background=False):
    assert BASH
    state = tmp_path / "state"
    state.mkdir()
    stubs = stub_dir(tmp_path, {"curl": SLURM_CURL, "hostname": "echo login-node\n"})
    serve = tmp_path / "serve.sh"
    serve.write_text(FAKE_SERVE)
    full = {"PATH": f"{stubs}:/usr/bin:/bin", "STATE": str(state), "SLURM_JOB_ID": "42",
            "SLURMD_NODENAME": "gpu07", "WORK": str(tmp_path / "work"), "SERVE_SH": str(serve),
            "STATUS_DIR": str(tmp_path / "status"), "TIME_LIMIT_MIN": "720", "HEALTH_POLL": "0.05",
            "PYTHON": sys.executable, "STOP_WAIT": "3",
            **(env or {})}
    full = {k: v for k, v in full.items() if v is not None}
    if background:
        return subprocess.Popen([BASH, str(SLURM)], env=full, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True), state
    proc = subprocess.run([BASH, str(SLURM)], env=full, capture_output=True, text=True, timeout=60)
    return proc, state


def status(tmp_path: Path, path: Path | None = None) -> dict:
    text = (path or tmp_path / "status" / "42").read_text()
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def test_the_job_asks_for_two_gpus_and_leaves_the_time_limit_to_sbatch():
    head = [x for x in SLURM.read_text().splitlines() if x.startswith("#SBATCH")]
    assert "#SBATCH --gres=gpu:2" in head
    assert not [x for x in head if "--time" in x or "-t " in x]      # the limit is a parameter


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_the_job_serves_writes_ready_and_ends_when_a_server_dies(tmp_path):
    proc, state = run_slurm(tmp_path, {"HEALTHY_CHECKS": "4", "MIX": "c3"})
    assert proc.returncode == 1, proc.stderr
    first = status(tmp_path, state / "status-at-first-check")
    assert first["state"] == "ready" and first["node"] == "gpu07"
    assert int(first["end"]) - int(first["start"]) == 720 * 60
    last = status(tmp_path)
    assert last["state"] == "server-died"                       # after 3 failed checks in a row
    assert f"serve WORK={tmp_path / 'work'} MIX=c3" in (state / "calls.log").read_text()


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_the_job_keeps_the_servers_lines_where_the_login_host_sees_them(tmp_path):
    """Before it says ready: run_chunks.sh reads them through the login host for each job."""
    proc, state = run_slurm(tmp_path, {"HEALTHY_CHECKS": "1"})
    assert (tmp_path / "status" / "42.server").read_text() == "gpu: stand-in\n"
    assert status(tmp_path, state / "status-at-first-check")["state"] == "ready"


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_job_without_its_lines_is_failed_not_left_starting(tmp_path):
    proc, state = run_slurm(tmp_path, {"NO_SERVER_LINES": "1"})
    assert proc.returncode == 1
    assert status(tmp_path)["state"] == "failed"


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_failed_serve_is_written_as_failed(tmp_path):
    proc, state = run_slurm(tmp_path, {"SERVE_RC": "1"})
    assert proc.returncode == 1
    assert status(tmp_path)["state"] == "failed"


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_another_profile_is_refused_before_serving(tmp_path):
    # e.g. one 80 GB card: 64K contexts, not equivalent; the job must not serve it
    proc, state = run_slurm(tmp_path, {"FAKE_PROFILE": "one-gpu-80g"})
    assert proc.returncode == 1
    assert status(tmp_path)["state"] == "failed"
    assert "one-gpu-80g" in proc.stdout + proc.stderr
    assert "serve WORK" not in (state / "calls.log").read_text() if (state / "calls.log").exists() else True


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_the_job_serves_the_one_gpu_profile_it_is_given(tmp_path):
    # Hopper's nodes: one H100 NVL of 94 GB each, so serve.sh picks one-gpu-96g (LOG.md, 23-11-2026)
    proc, state = run_slurm(tmp_path, {"HEALTHY_CHECKS": "1", "PROFILE": "one-gpu-96g", "FAKE_PROFILE": "one-gpu-96g",
                                       "MIX": "c3"})
    assert status(tmp_path, state / "status-at-first-check")["state"] == "ready"
    assert f"serve WORK={tmp_path / 'work'} MIX=c3" in (state / "calls.log").read_text()


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_the_one_gpu_profile_is_refused_where_serve_sh_picks_another(tmp_path):
    proc, state = run_slurm(tmp_path, {"PROFILE": "one-gpu-96g"})      # the node has two GPUs
    assert proc.returncode == 1
    assert status(tmp_path)["state"] == "failed"
    assert not (state / "calls.log").exists() or "serve WORK" not in (state / "calls.log").read_text()


# The relay (RELAY_HOST): ssh -R from the node publishes both servers as sockets on the login host.
# The stub binds the -R socket paths (from their directory: macOS caps a socket path at 104 bytes),
# then stays up, or drops after 0.3 s for its first RELAY_SHORT calls, or fails from call
# RELAY_FAIL_FROM on, or fails on call RELAY_FAIL_AT alone. Call 1 is the job's trial before serve.sh.
RELAY_SSH = REC + """n=$(grep -c '^ssh' "$STATE/calls.log")
if [ "$n" -eq "${RELAY_FAIL_AT:-0}" ]; then exit 255; fi
if [ "${RELAY_FAIL_FROM:-0}" -ne 0 ] && [ "$n" -ge "$RELAY_FAIL_FROM" ]; then exit 255; fi
if [ "${RELAY_HANG_FROM:-0}" -ne 0 ] && [ "$n" -ge "$RELAY_HANG_FROM" ]; then exec sleep 30; fi   # never connects
for a in "$@"; do case "$a" in *.sock:127.0.0.1:*)
  p=${a%%:127.0.0.1:*}
  "$PYTHON" -c 'import os, socket, sys; os.chdir(os.path.dirname(sys.argv[1])); socket.socket(socket.AF_UNIX).bind(os.path.basename(sys.argv[1]))' "$p" ;;
esac; done
if [ "$n" -le "${RELAY_SHORT:-0}" ]; then sleep 0.3; exit 255; fi
exec sleep 30
"""
RELAY_ENV = {"RELAY_HOST": "hopper-head.internal", "RELAY_KEY": "/home/v/.ssh/relay_key", "RELAY_TICK": "0.05",
             "RELAY_WAIT": "40", "RELAY_RETRY": "0.05", "PYTHON": sys.executable}


def run_relay(tmp_path: Path, env: dict, background=False):
    (tmp_path / "stubs").mkdir(exist_ok=True)
    stub_dir(tmp_path, {"ssh": RELAY_SSH})
    return run_slurm(tmp_path, {**RELAY_ENV, **env}, background)


def ssh_calls(state: Path) -> list[str]:
    return [c for c in (state / "calls.log").read_text().splitlines() if c.startswith("ssh ")]


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_without_a_relay_host_the_job_opens_no_relay(tmp_path):
    proc, state = run_slurm(tmp_path, {"HEALTHY_CHECKS": "1"})
    assert "sock" not in status(tmp_path, state / "status-at-first-check")
    assert not [c for c in (state / "calls.log").read_text().splitlines() if c.startswith("ssh")]


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_the_relay_publishes_both_servers_as_sockets_before_ready(tmp_path):
    proc, state = run_relay(tmp_path, {"HEALTHY_CHECKS": "2"})
    first = status(tmp_path, state / "status-at-first-check")
    sock = tmp_path / "status" / "42.sock"
    assert first["state"] == "ready" and first["sock"] == str(sock)
    trial, call = ssh_calls(state)
    assert trial == call                                        # what is tried before loading is what serves
    assert f"-R {sock}/agent.sock:127.0.0.1:8000" in call and f"-R {sock}/simulator.sock:127.0.0.1:8001" in call
    assert "-i /home/v/.ssh/relay_key" in call and "ExitOnForwardFailure=yes" in call and " -N " in call
    assert call.endswith(" hopper-head.internal")
    assert oct(sock.stat().st_mode & 0o777) == "0o700"          # only we can reach the servers
    assert status(tmp_path)["state"] == "server-died"
    assert not (sock / "agent.sock").exists() and not (sock / "simulator.sock").exists()   # gone with the job


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_relay_that_never_comes_up_fails_the_job_before_ready(tmp_path):
    proc, state = run_relay(tmp_path, {"RELAY_FAIL_FROM": "2", "FAKE_SERVERS": "1"})
    assert proc.returncode == 1
    assert status(tmp_path)["state"] == "failed"
    assert not (state / "status-at-first-check").exists()        # never said ready
    assert "relay" in proc.stdout
    assert len(ssh_calls(state)) == 4                            # the trial, then 3 attempts
    assert not any(alive(x) for x in server_pids(state))


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("fault", [{"RELAY_FAIL_FROM": "1"}, {"RELAY_HANG_FROM": "1", "RELAY_WAIT": "5"}])
def test_a_job_whose_relay_cannot_work_never_loads_the_models(tmp_path, fault):
    """Job 7325 loaded both for 25 minutes, then found that the login host wasn't answering."""
    proc, state = run_relay(tmp_path, fault)
    assert proc.returncode == 1
    assert status(tmp_path)["state"] == "failed"
    assert "not loading the models" in proc.stdout
    assert len(ssh_calls(state)) == 3                            # RELAY_TRIES
    assert not (state / "serving").exists()                      # serve.sh never ran


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("failed_call", ["1", "2"])
def test_one_failed_relay_attempt_does_not_end_the_job(tmp_path, failed_call):
    """Before the load (call 1) or once both servers are up (call 2)."""
    proc, state = run_relay(tmp_path, {"RELAY_FAIL_AT": failed_call, "HEALTHY_CHECKS": "2"})
    assert status(tmp_path, state / "status-at-first-check")["state"] == "ready"
    assert len(ssh_calls(state)) == 3


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_the_trial_relay_is_closed_while_the_models_load(tmp_path):
    p, state = run_relay(tmp_path, {"FAKE_SERVERS": "1", "FAKE_SLOW": "1"}, background=True)
    for _ in range(400):
        if (state / "agent-up").exists():
            break
        time.sleep(0.05)
    sock = tmp_path / "status" / "42.sock"
    assert (state / "agent-up").exists() and len(ssh_calls(state)) == 1
    assert not (sock / "agent.sock").exists() and not (sock / "simulator.sock").exists()
    p.communicate(timeout=30)                                   # the stub's load then fails, and the job ends
    assert status(tmp_path)["state"] == "failed"


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_dropped_relay_is_restarted(tmp_path):
    proc, state = run_relay(tmp_path, {"RELAY_SHORT": "2", "HEALTHY_CHECKS": "30"})
    assert len(ssh_calls(state)) >= 3
    assert "the relay dropped and is back" in proc.stdout
    assert status(tmp_path)["state"] == "server-died"            # it ended on the servers, not the relay


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_relay_that_cannot_be_restarted_ends_the_job(tmp_path):
    proc, state = run_relay(tmp_path, {"RELAY_SHORT": "2", "RELAY_FAIL_FROM": "3"})
    assert proc.returncode == 1
    assert status(tmp_path)["state"] == "relay-died"
    assert len(ssh_calls(state)) == 5                            # the trial, the first, then 3 failed restarts


def alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def server_pids(state: Path) -> list[int]:
    return [int(x) for x in (state / "server-pids").read_text().split()]


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_the_job_stops_its_servers_when_it_ends(tmp_path):
    """The servers outlive serve.sh: a job that only exits would leave them on the GPU (Hopper, job 7085)."""
    proc, state = run_slurm(tmp_path, {"FAKE_SERVERS": "1", "HEALTHY_CHECKS": "2"})
    assert status(tmp_path)["state"] == "server-died"
    pids = server_pids(state)
    assert len(pids) == 2 and not any(alive(p) for p in pids)
    assert not list((tmp_path / "status" / "42.pid.d").glob("*.pid"))   # the job's own record, emptied
    assert (tmp_path / "status" / "42.pid.d" / "closed").exists()        # registration stays closed


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_cancelled_job_stops_its_servers(tmp_path):
    """scancel and the time limit send TERM: the job stops both process groups before it goes."""
    p, state = run_slurm(tmp_path, {"FAKE_SERVERS": "1"}, background=True)
    for _ in range(200):
        if (tmp_path / "status" / "42").exists() and status(tmp_path)["state"] == "ready":
            break
        time.sleep(0.05)
    assert status(tmp_path)["state"] == "ready"
    pids = server_pids(state)
    assert all(alive(x) for x in pids)
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=30)
    assert status(tmp_path)["state"] == "ended"
    assert not any(alive(x) for x in pids)


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_job_cancelled_while_its_models_load_stops_what_already_started(tmp_path):
    """TERM while serve.sh still loads the simulator: the agent is already up in its own group."""
    p, state = run_slurm(tmp_path, {"FAKE_SERVERS": "1", "FAKE_SLOW": "2"}, background=True)
    for _ in range(200):
        if (state / "agent-up").exists():
            break
        time.sleep(0.05)
    assert (state / "agent-up").exists()
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=30)
    assert status(tmp_path)["state"] == "ended"
    (agent,) = server_pids(state)
    assert not alive(agent)


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_cleanup_still_stops_the_servers_if_registration_cannot_be_closed(tmp_path):
    """A failed marker (a full disk, a read-only directory) must not stop the cleanup itself."""
    p, state = run_slurm(tmp_path, {"FAKE_SERVERS": "1"}, background=True)
    for _ in range(200):
        if (tmp_path / "status" / "42").exists() and status(tmp_path)["state"] == "ready":
            break
        time.sleep(0.05)
    pid_dir = tmp_path / "status" / "42.pid.d"
    pid_dir.chmod(0o500)                     # 'closed' can't be made
    try:
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=30)
        assert not any(alive(x) for x in server_pids(state))
    finally:
        pid_dir.chmod(0o700)


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_cleanup_is_best_effort_even_when_nothing_can_be_written(tmp_path):
    """A full disk: the marker and every log line fail. serve.slurm's own stop_servers, under the
    job's set -euo pipefail, must still stop the registered groups."""
    text = SLURM.read_text()
    start = text.index("stop_servers() {")
    body = text[start:text.index("\n}\n", start) + 3]
    server = subprocess.Popen(["sleep", "60"], start_new_session=True, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
    pid_dir = tmp_path / "pids"
    pid_dir.mkdir()
    (pid_dir / "agent.pid").write_text(f"{server.pid}\n")
    pid_dir.chmod(0o500)
    try:
        script = f"set -euo pipefail\nexport PID_DIR={pid_dir}\necho() {{ return 1; }}\n{body}\nstop_servers\n"
        subprocess.run([BASH, "-c", script], env={"PATH": "/usr/bin:/bin", "STOP_WAIT": "3"}, timeout=30)
        assert server.wait(timeout=10) is not None
    finally:
        pid_dir.chmod(0o700)
        server.kill()


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_relay_that_cannot_be_cleaned_up_does_not_keep_the_servers_up(tmp_path):
    """The relay's sockets can't be removed (a read-only directory): the servers are stopped anyway."""
    (tmp_path / "stubs").mkdir(exist_ok=True)
    stub_dir(tmp_path, {"ssh": RELAY_SSH})
    p, state = run_slurm(tmp_path, {**RELAY_ENV, "FAKE_SERVERS": "1"}, background=True)
    for _ in range(400):
        if (tmp_path / "status" / "42").exists() and status(tmp_path)["state"] == "ready":
            break
        time.sleep(0.05)
    sock = tmp_path / "status" / "42.sock"
    sock.chmod(0o500)
    try:
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=30)
        assert not any(alive(x) for x in server_pids(state))
    finally:
        sock.chmod(0o700)


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_cancel_during_cleanup_does_not_cut_it_short(tmp_path):
    """The job is already stopping its servers (one died) when scancel's TERM arrives: cleanup goes on."""
    p, state = run_slurm(tmp_path, {"FAKE_SERVERS": "1", "FAKE_STUBBORN": "1", "HEALTHY_CHECKS": "2",
                                    "STOP_WAIT": "4"}, background=True)
    for _ in range(400):
        if (tmp_path / "status" / "42").exists() and status(tmp_path)["state"] == "server-died":
            break
        time.sleep(0.05)
    assert status(tmp_path)["state"] == "server-died"
    time.sleep(0.5)                                 # cleanup is waiting for the stubborn servers
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=30)
    assert not any(alive(x) for x in server_pids(state))


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_job_that_fails_after_serving_stops_what_it_started(tmp_path):
    proc, state = run_slurm(tmp_path, {"FAKE_SERVERS": "1", "NO_SERVER_LINES": "1"})
    assert status(tmp_path)["state"] == "failed"
    assert not any(alive(x) for x in server_pids(state))


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_server_already_answering_is_refused_before_serving(tmp_path):
    proc, state = run_slurm(tmp_path, {"STALE": "1"})
    assert proc.returncode == 1
    assert status(tmp_path)["state"] == "failed"
    assert "already answers" in proc.stdout
    assert not (state / "serving").exists()                     # serve.sh never ran


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_an_earlier_jobs_process_groups_are_not_this_jobs_to_stop(tmp_path):
    """WORK is shared between jobs (and nodes): a pid file left there names processes elsewhere."""
    other = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        probe = tmp_path / "work" / "probe"
        probe.mkdir(parents=True)
        (probe / "agent.pid").write_text(f"{other.pid}\n")
        run_slurm(tmp_path, {"HEALTHY_CHECKS": "1"})
        assert other.poll() is None
    finally:
        other.kill()


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_relay_restart_that_hangs_is_stopped_and_counted(tmp_path):
    """A restart whose ssh never connects must not stay alive and pass the next health check."""
    proc, state = run_relay(tmp_path, {"RELAY_SHORT": "2", "RELAY_HANG_FROM": "3", "RELAY_WAIT": "5"})
    assert proc.returncode == 1
    assert status(tmp_path)["state"] == "relay-died"
    assert len(ssh_calls(state)) == 5


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_a_job_that_stops_before_serving_leaves_an_earlier_jobs_groups_alone(tmp_path):
    """The pid files in WORK may be an earlier job's: a job that ends before serving (here a profile
    mismatch) must not stop what they name."""
    other = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        probe = tmp_path / "work" / "probe"
        probe.mkdir(parents=True)
        (probe / "agent.pid").write_text(f"{other.pid}\n")
        proc, state = run_slurm(tmp_path, {"FAKE_PROFILE": "one-gpu-80g"})
        assert status(tmp_path)["state"] == "failed"
        assert other.poll() is None              # our own child: a killed one would be a zombie, so poll
    finally:
        other.kill()


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_the_job_stops_its_own_servers_even_if_the_shared_pid_files_go(tmp_path):
    """WORK is shared: another job may remove its pid files. The job keeps its own copy."""
    p, state = run_slurm(tmp_path, {"FAKE_SERVERS": "1"}, background=True)
    for _ in range(200):
        if (tmp_path / "status" / "42").exists() and status(tmp_path)["state"] == "ready":
            break
        time.sleep(0.05)
    pids = server_pids(state)
    for f in (tmp_path / "work" / "probe").glob("*.pid"):
        f.unlink()
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=30)
    assert not any(alive(x) for x in pids)


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("missing", ["WORK", "SERVE_SH", "STATUS_DIR", "TIME_LIMIT_MIN"])
def test_required_settings(tmp_path, missing):
    proc, state = run_slurm(tmp_path, {missing: None})
    assert proc.returncode != 0
    assert missing in proc.stderr


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_the_end_of_the_job_is_written(tmp_path):
    # the time limit (or scancel) sends SIGTERM: the status says so at once
    p, state = run_slurm(tmp_path, background=True)
    for _ in range(200):
        if (tmp_path / "status" / "42").exists() and status(tmp_path)["state"] == "ready":
            break
        time.sleep(0.05)
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=10)
    assert status(tmp_path)["state"] == "ended"


# --- submit_chunks.sh -------------------------------------------------------------------------------

PLAN = {"chunks": [{"epochs": "1-1", "admit_for_hours": 9.5}, {"epochs": "2-2", "admit_for_hours": 9.5},
                   {"epochs": "3-3", "admit_for_hours": 9.25}]}
UV = REC + """case "$*" in
  *"sim_quant.py lines "*) exit "${LINES_RC:-0}" ;;
  *"sim_quant.py fidelity "*) exit 0 ;;
  *"sim_quant.py check "*)
    out=$(echo "$*" | sed -E 's/.*--out ([^ ]+).*/\\1/')
    printf '{\\n "verdict": "%s"\\n}\\n' "${CHECK_VERDICT:-PASS}" > "$out/check.json"
    case ${CHECK_VERDICT:-PASS} in PASS) exit 0 ;; FAIL) exit 1 ;; *) exit 2 ;; esac ;;
  *"sim_quant.py gate "*)
    n=$(grep -c 'sim_quant.py gate ' "$STATE/calls.log"); rc=$(sed -n "${n}p" "$STATE/gate-rcs" 2>/dev/null)
    exit "${rc:-0}" ;;
  "run python "*) shift 2; exec "$PYTHON" "$@" ;;
  *"simtest plan "*) cat "$STATE/plan.json"; exit "${PLAN_RC:-0}" ;;
  *"simtest run "*)
    n=$(grep -c 'simtest run ' "$STATE/calls.log"); rc=$(sed -n "${n}p" "$STATE/run-rcs" 2>/dev/null)
    exit "${rc:-0}" ;;
  *"simtest equiv score "*) exit 0 ;;
  *"simtest interp export "*) exit "${EXPORT_RC:-0}" ;;
  *"simtest interp server-ids "*) exit "${IDS_RC:-0}" ;;
  *) echo "unexpected uv call: $*" >&2; exit 99 ;;
esac
"""
# The login host. sbatch reads the job script from stdin and answers with a job id (1001, 1002...);
# FAIL_SBATCH=N fails the Nth. The poll prints squeue's state and the job's status file, from
# $STATE/jobs/<id>.squeue and $STATE/jobs/<id>.status (each a sequence: one line per poll, the last
# repeats; the status lines use ';' for newlines).
SSH = REC + """for a; do cmd=$a; done
pop() { f=$1; line=$(head -1 "$f"); if [ "$(wc -l < "$f")" -gt 1 ]; then tail -n +2 "$f" > "$f.t" && mv "$f.t" "$f"; fi; printf '%s' "$line"; }
case $cmd in
  *"sbatch "*)
    cat > "$STATE/job-script-$(grep -c 'sbatch ' "$STATE/calls.log")"
    n=$(grep -c 'sbatch ' "$STATE/calls.log")
    [ "$n" = "${FAIL_SBATCH:-0}" ] && { echo "sbatch: error: Batch job submission failed" >&2; exit 1; }
    echo "$((1000 + n));hopper" ;;
  *"cat > "*"/serve.sh"*) cat > "$STATE/remote-serve.sh" ;;
  *"/status/"*".server"*) id=$(echo "$cmd" | sed -E 's#.*/status/([0-9]+)[.]server.*#\\1#'); echo "gpu: job $id's lines" ;;
  *"squeue -h -j "*)
    id=$(echo "$cmd" | sed -E 's/.*squeue -h -j ([0-9]+).*/\\1/')
    echo "squeue=$(pop "$STATE/jobs/$id.squeue")"
    pop "$STATE/jobs/$id.status" | tr ';' '\\n'; echo ;;
  *scancel*) echo "$cmd" >> "$STATE/scancel.log" ;;
  *) echo "$cmd" >> "$STATE/tunnels"; sleep 0.2; exit 255 ;;   # the tunnel (-N): its target
esac
"""
GIT = REC + """case "$*" in
  "rev-parse HEAD") echo "${GIT_HEAD}" ;;
  "status --porcelain") printf '%s' "${GIT_DIRTY:-}" ;;
  *) echo "unexpected git call: $*" >&2; exit 99 ;;
esac
"""
# The servers answer once this chunk's tunnel has started (one more distinct node than the chunks
# before; at most 5 s), as they would through it.
CURL = REC + """case "$*" in *":18000/v1/models"*)
  n=$(grep -c ':18000/v1/models' "$STATE/calls.log")
  for i in $(seq 100); do [ "$(sort -u "$STATE/tunnels" 2>/dev/null | wc -l)" -ge "$n" ] && break; sleep 0.05; done ;;
esac
case "$*" in
  *":18000/v1/models"*) echo '{"data":[{"id": "agent"}]}' ;;
  *":18001/v1/models"*) echo '{"data":[{"id": "simulator"}]}' ;;
  *) exit 7 ;;
esac
"""
PYTHON3 = REC + 'printf "%s" "${RECORDING_PROBLEM:-}"\n[ -z "${RECORDING_PROBLEM:-}" ]\n'   # the recording's check
LAPTOP = {"uv": UV, "ssh": SSH, "git": GIT, "curl": CURL, "lsof": REC + "exit 1\n", "python3": PYTHON3}
SETUP = "setup/n2-pilot-hopper-0123456789ab"   # the setup check's directory under LOGS


def laptop(tmp_path: Path, preflight: str | None = HEAD):
    state, logs = tmp_path / "state", tmp_path / "logs"
    (state / "jobs").mkdir(parents=True)
    logs.mkdir()
    stubs = stub_dir(tmp_path, LAPTOP)
    (state / "plan.json").write_text(json.dumps(PLAN))
    if preflight is not None:
        (logs / "preflight").mkdir()
        (logs / "preflight" / "n2-pilot.ok").write_text(preflight + "\n")
    (logs / "equiv").mkdir()
    (logs / "equiv" / "contexts.jsonl").write_text("{}\n")
    (tmp_path / "dotenv").write_text("")
    (tmp_path / "durations.json").write_text("{}")
    env = {"PATH": f"{stubs}:/usr/bin:/bin", "HOME": str(tmp_path), "STATE": str(state), "LOGS": str(logs),
           "GIT_HEAD": HEAD, "PYTHON": sys.executable, "ENV_FILE": str(tmp_path / "dotenv"),
           "POLL": "0.05", "WAIT_TICK": "0.05"}
    return state, logs, env


def calls_of(state: Path) -> list[str]:
    f = state / "calls.log"
    return f.read_text().splitlines() if f.exists() else []


SUBMIT_ENV = {"LOGIN": "victor@login.hopper", "TIME_LIMIT": "12", "SETUP_HOURS": "0.5",
              "WORK": "/scratch/victor/sim", "SBATCH_ARGS": "--partition=gpu --cpus-per-task=16"}


def submit(tmp_path: Path, env: dict | None = None, preflight: str | None = HEAD):
    state, logs, base = laptop(tmp_path, preflight)
    full = {**base, **SUBMIT_ENV, **(env or {})}
    full = {k: v for k, v in full.items() if v is not None}
    proc = subprocess.run([ZSH, str(SUBMIT), CONFIG, str(tmp_path / "durations.json")], env=full, cwd=REPO,
                          capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    return proc, state, logs


def sbatches(calls):
    return [c for c in calls if "sbatch " in c]


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_one_job_per_chunk_each_after_the_previous(tmp_path):
    proc, state, logs = submit(tmp_path)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    calls = calls_of(state)
    plan = [c for c in calls if "simtest plan " in c][0]
    assert f"simtest plan {CONFIG} --durations {tmp_path / 'durations.json'} --time-limit 12 --setup-hours 0.5 --json" in plan
    sb = sbatches(calls)
    assert len(sb) == 3
    assert "--dependency" not in sb[0]
    assert "--dependency=afterany:1001" in sb[1] and "--dependency=afterany:1002" in sb[2]
    for c in sb:
        assert "--time=720" in c and "TIME_LIMIT_MIN=720" in c and "WORK=/scratch/victor/sim" in c
        assert "--partition=gpu --cpus-per-task=16" in c and "--parsable" in c
    assert (state / "job-script-1").read_text() == SLURM.read_text()        # the job template, by stdin
    assert "Exploratory (N0 Colab probe" in (state / "remote-serve.sh").read_text()   # serve.sh as it is
    jobs = list((logs / "hopper").glob("n2-pilot-*.jobs"))
    assert len(jobs) == 1
    text = jobs[0].read_text()
    assert f"# commit={HEAD}" in text and "# login=victor@login.hopper" in text and "# time_limit=12" in text
    rows = [x.split() for x in text.splitlines() if not x.startswith("#")]
    assert rows == [["1001", "1-1", "9.5"], ["1002", "2-2", "9.5"], ["1003", "3-3", "9.25"]]
    assert f"run_chunks.sh {jobs[0]}" in proc.stdout


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_the_default_profile_asks_each_job_for_two_gpus(tmp_path):
    proc, state, logs = submit(tmp_path)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    for c in sbatches(calls_of(state)):
        assert "--gres=gpu:2" in c and "PROFILE=two-gpu" in c
    assert "# profile=two-gpu" in next((logs / "hopper").glob("*.jobs")).read_text()


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
@pytest.mark.parametrize("profile", ["one-gpu-94g", "one-gpu-96g", "one-gpu-141g"])
def test_a_one_gpu_profile_asks_each_job_for_one_gpu_and_names_it(tmp_path, profile):
    proc, state, logs = submit(tmp_path, {"PROFILE": profile})
    assert proc.returncode == 0, proc.stderr + proc.stdout
    sb = sbatches(calls_of(state))
    assert len(sb) == 3
    for c in sb:
        assert "--gres=gpu:1" in c and "--gres=gpu:2" not in c and f"PROFILE={profile}" in c
    assert f"# profile={profile}" in next((logs / "hopper").glob("*.jobs")).read_text()


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_the_relay_settings_go_to_every_job(tmp_path):
    proc, state, logs = submit(tmp_path, {"PROFILE": "one-gpu-94g", "RELAY_HOST": "hopper-head.internal",
                                          "RELAY_KEY": "/home/v/.ssh/relay_key"})
    assert proc.returncode == 0, proc.stderr + proc.stdout
    for c in sbatches(calls_of(state)):
        assert "RELAY_HOST=hopper-head.internal" in c and "RELAY_KEY=/home/v/.ssh/relay_key" in c


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_no_relay_host_means_no_relay_settings(tmp_path):
    proc, state, logs = submit(tmp_path)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert not [c for c in sbatches(calls_of(state)) if "RELAY_" in c]


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_a_failed_submission_cancels_the_jobs_already_submitted(tmp_path):
    proc, state, logs = submit(tmp_path, {"FAIL_SBATCH": "3"})
    assert proc.returncode == 1
    cancelled = (state / "scancel.log").read_text()
    assert "1001" in cancelled and "1002" in cancelled


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
@pytest.mark.parametrize("env,preflight,needle", [
    ({"LOGIN": None}, HEAD, "LOGIN"),
    ({"TIME_LIMIT": None}, HEAD, "TIME_LIMIT"),
    ({"SETUP_HOURS": None}, HEAD, "SETUP_HOURS"),
    ({"WORK": None}, HEAD, "WORK"),
    ({"WORK": "scratch/sim"}, HEAD, "absolute"),
    ({"WORK": "/scratch/v,w/sim"}, HEAD, "comma"),
    ({"REMOTE_DIR": "sim,session"}, HEAD, "comma"),
    ({}, None, "preflight"),
    ({"GIT_DIRTY": "?? x\n"}, HEAD, "dirty"),
    ({"SIM_QUANT": "fp8"}, HEAD, "SIM_QUANT"),                        # a leftover in the shell
    ({"EQUIV_CONTEXTS": "/nonexistent/c.jsonl"}, HEAD, "contexts"),   # the check couldn't run on the first job
    ({"RECORDING_PROBLEM": "real.jsonl is missing"}, HEAD, "real.jsonl is missing"),
    ({"PROFILE": "one-gpu-80g"}, HEAD, "PROFILE"),                    # 64K: episodes need 128K
    ({"PROFILE": "two_gpu"}, HEAD, "PROFILE"),
    ({"SBATCH_ARGS": "--partition=gpu --gres=gpu:2"}, HEAD, "--gres"),  # PROFILE sets the GPUs
    ({"RELAY_HOST": "a,b"}, HEAD, "RELAY_HOST"),
    ({"RELAY_KEY": "/home/v/my key"}, HEAD, "RELAY_KEY"),
], ids=["login", "time", "setup", "work", "relative-work", "comma-work", "comma-remote-dir", "preflight", "dirty", "old-scheme",
       "no-contexts", "no-recording", "profile-80g", "profile-typo", "gres-by-hand", "comma-relay", "space-relay-key"])
def test_submission_refusals(tmp_path, env, preflight, needle):
    proc, state, logs = submit(tmp_path, env, preflight)
    assert proc.returncode == 1
    assert "refused" in proc.stderr and needle in proc.stderr
    assert not [c for c in calls_of(state) if c.startswith(("ssh", "uv"))]


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_submit_dry_run_plans_but_submits_nothing(tmp_path):
    proc, state, logs = submit(tmp_path, {"DRY_RUN": "1"})
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert not [c for c in calls_of(state) if c.startswith("ssh")]
    assert proc.stdout.count("sbatch --parsable") == 3
    assert "--dependency=afterany:<job 1>" in proc.stdout
    assert not (logs / "hopper").exists()


# --- run_chunks.sh ----------------------------------------------------------------------------------

def jobs_file(tmp_path: Path, rows, commit=HEAD, time_limit="12", setup="0.5") -> Path:
    f = tmp_path / "logs" / "hopper" / "n2-pilot-test.jobs"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join([f"# config={CONFIG}", f"# commit={commit}", "# login=victor@login.hopper",
                            "# remote_dir=sim-session", f"# time_limit={time_limit}", f"# setup_hours={setup}"]
                           + [" ".join(r) for r in rows]) + "\n")
    return f


def job(state: Path, jid: str, squeue: list[str], statuses: list[str]):
    (state / "jobs" / f"{jid}.squeue").write_text("\n".join(squeue) + "\n")
    (state / "jobs" / f"{jid}.status").write_text("\n".join(statuses) + "\n")


def starting(node: str) -> str:
    now = int(time.time())
    return f"node={node};state=starting;start={now};end={now + 12 * 3600}"


def ready(node: str, hours_left: float) -> str:
    now = int(time.time())
    return f"node={node};state=ready;start={now - 1800};end={now + int(hours_left * 3600)}"


def run_chunks(tmp_path: Path, rows, setup_jobs, env: dict | None = None, commit=HEAD, run_rcs=(), gate_rcs=(),
               check=None):
    state, logs, base = laptop(tmp_path)
    f = jobs_file(tmp_path, rows, commit)
    setup_jobs(state)
    (state / "run-rcs").write_text("".join(f"{rc}\n" for rc in run_rcs))
    (state / "gate-rcs").write_text("".join(f"{rc}\n" for rc in gate_rcs))
    if check is not None:      # a check already on disk, for this commit and backend
        (logs / SETUP).mkdir(parents=True)
        (logs / SETUP / "check.json").write_text(json.dumps({"verdict": check}, indent=1) + "\n")
    full = {**base, "OUTDIR": str(tmp_path / "out"), **(env or {})}
    proc = subprocess.run([ZSH, str(RUN), str(f)], env=full, cwd=REPO, capture_output=True, text=True,
                          timeout=90, stdin=subprocess.DEVNULL)
    return proc, state


def runs(calls):
    return [c for c in calls if "simtest run " in c]


def admit(call: str) -> float:
    return float(call.split("--admit-for ")[1].split()[0])


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_each_chunk_waits_for_its_job_then_runs_on_its_node(tmp_path):
    def jobs(state):
        job(state, "1001", ["PENDING", "RUNNING"], ["", starting("gpu07"), ready("gpu07", 20)])
        job(state, "1002", ["PENDING", "PENDING", "RUNNING"], ["", ready("gpu11", 20)])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5"), ("1002", "2-2", "9.5")], jobs)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    calls = calls_of(state)
    r = runs(calls)
    assert len(r) == 2
    assert f"simtest run {CONFIG} --epochs 1-1 --admit-for 9.50" in r[0]
    assert f"simtest run {CONFIG} --epochs 2-2 --admit-for 9.50" in r[1]
    tunnels = [c for c in calls if c.startswith("ssh") and " -N " in c]
    assert any("-J victor@login.hopper" in c and c.endswith("victor@gpu07") for c in tunnels)
    assert any(c.endswith("victor@gpu11") for c in tunnels)
    cancelled = (state / "scancel.log").read_text().splitlines()
    first_run = calls.index(r[0])
    first_cancel = next(i for i, c in enumerate(calls) if "scancel 1001" in c)
    assert first_cancel > first_run          # each job is cancelled once its chunk is done: the next starts
    assert any("1002" in c for c in cancelled)


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_a_job_with_a_relay_is_reached_through_its_sockets_on_the_login_host(tmp_path):
    """Hopper refuses SSH into a node, so serve.slurm's relay publishes the servers as sockets on the
    login host, and the tunnel forwards to them there: no jump, no node."""
    sock = "/home/victor/sim-session/status/1001.sock"
    def jobs(state):
        job(state, "1001", ["RUNNING"], [ready("gpu07", 20) + f";sock={sock}"])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5")], jobs)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    tunnels = [c for c in calls_of(state) if c.startswith("ssh") and " -N " in c]
    assert tunnels
    for c in tunnels:
        assert f"-L 18000:{sock}/agent.sock -L 18001:{sock}/simulator.sock" in c
        assert "-J" not in c and "gpu07" not in c and c.endswith("victor@login.hopper")
    assert len(runs(calls_of(state))) == 1


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_a_job_whose_relay_died_is_skipped(tmp_path):
    def jobs(state):
        job(state, "1001", ["RUNNING"], [starting("gpu07").replace("starting", "relay-died")])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5")], jobs)
    assert proc.returncode == 3
    assert not runs(calls_of(state))
    assert "relay-died" in proc.stdout + proc.stderr


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_a_late_start_shortens_the_admission_window(tmp_path):
    # plan: 12 h jobs, 0.5 h setup, 9.5 h admitted, so 2 h kept for the longest episode. The job has
    # 6 h left when its servers are ready: admit at most 4 h
    def jobs(state):
        job(state, "1001", ["RUNNING"], [ready("gpu07", 6)])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5")], jobs, env={"IDS_MIN": "0"})
    assert proc.returncode == 0, proc.stderr + proc.stdout
    a = admit(runs(calls_of(state))[0])
    assert 3.95 <= a <= 4.0


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_only_the_last_chunk_keeps_the_ids_steps_minutes(tmp_path):
    """The plan keeps the longest episode's time and nothing else, so an episode admitted at the end of
    the window could end with the job. The ids step runs after it: its 5 minutes come off the window."""
    def jobs(state):
        job(state, "1001", ["RUNNING"], [ready("gpu07", 6)])
        job(state, "1002", ["RUNNING"], [ready("gpu11", 6)])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5"), ("1002", "2-2", "9.5")], jobs)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    first, last = (admit(c) for c in runs(calls_of(state)))
    assert 3.95 <= first <= 4.0
    assert 3.87 <= last <= 3.92


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_a_job_without_time_for_an_episode_is_skipped(tmp_path):
    def jobs(state):
        job(state, "1001", ["RUNNING"], [ready("gpu07", 1.5)])     # 1.5 h left, 2 h needed
        job(state, "1002", ["RUNNING"], [ready("gpu11", 20)])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5"), ("1002", "2-2", "9.5")], jobs)
    assert proc.returncode == 3, proc.stderr + proc.stdout
    r = runs(calls_of(state))
    assert len(r) == 1 and "--epochs 2-2" in r[0]
    assert "1-1: SKIPPED" in proc.stdout
    assert "scancel 1001" in (state / "scancel.log").read_text()


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_a_failed_job_is_skipped_and_the_next_chunk_runs(tmp_path):
    def jobs(state):
        job(state, "1001", ["RUNNING", ""], ["node=gpu07;state=failed;start=1;end=2"])
        job(state, "1002", ["RUNNING"], [ready("gpu11", 20)])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5"), ("1002", "2-2", "9.5")], jobs)
    assert proc.returncode == 3, proc.stderr + proc.stdout
    assert len(runs(calls_of(state))) == 1
    assert "failed" in proc.stdout


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_an_incomplete_chunk_is_reported_and_the_next_runs(tmp_path):
    def jobs(state):
        job(state, "1001", ["RUNNING"], [ready("gpu07", 20)])
        job(state, "1002", ["RUNNING"], [ready("gpu11", 20)])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5"), ("1002", "2-2", "9.5")], jobs, run_rcs=(3, 0))
    assert proc.returncode == 3, proc.stderr + proc.stdout
    assert len(runs(calls_of(state))) == 2
    assert "1-1: INCOMPLETE" in proc.stdout


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_a_run_error_stops_and_cancels_every_remaining_job(tmp_path):
    def jobs(state):
        job(state, "1001", ["RUNNING"], [ready("gpu07", 20)])
        job(state, "1002", ["PENDING"], [""])
        job(state, "1003", ["PENDING"], [""])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5"), ("1002", "2-2", "9.5"), ("1003", "3-3", "9.5")],
                             jobs, run_rcs=(1,))
    assert proc.returncode == 1
    assert len(runs(calls_of(state))) == 1
    cancelled = (state / "scancel.log").read_text()
    assert "1002" in cancelled and "1003" in cancelled


# --- the server's token IDs, on the last job's servers (docs/INTERP.md, "Inspect episodes") ---------

def two_jobs(state):
    job(state, "1001", ["RUNNING"], [ready("gpu07", 20)])
    job(state, "1002", ["RUNNING"], [ready("gpu11", 20)])


TWO = [("1001", "1-1", "9.5"), ("1002", "2-2", "9.5")]


def over(proc) -> str:
    return next(x for x in proc.stdout.splitlines() if "run_chunks over" in x)


def at(calls, needle) -> list[int]:
    return [i for i, c in enumerate(calls) if needle in c]


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_the_last_job_gives_the_token_ids_after_its_episodes_and_before_it_goes(tmp_path):
    proc, state = run_chunks(tmp_path, TWO, two_jobs)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    calls = calls_of(state)
    export, ids = at(calls, "simtest interp export"), at(calls, "simtest interp server-ids")
    assert len(export) == len(ids) == 1                                  # once, for the whole run
    last_run = at(calls, "simtest run ")[-1]
    assert last_run < export[0] < ids[0] < at(calls, "scancel 1002")[0]
    assert at(calls, "scancel 1001")[0] < last_run
    assert f"{tmp_path}/logs/n2-pilot --out {tmp_path}/logs/read/n2-pilot/episodes" in calls[export[0]]
    assert f"{tmp_path}/logs/read/n2-pilot/episodes --url http://localhost:18000" in calls[ids[0]]   # the agent's server
    assert not any("18001" in c for c in (calls[export[0]], calls[ids[0]]))
    assert "ids: " in over(proc) and "FAILED" not in over(proc)


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_an_incomplete_last_chunk_still_gives_the_ids_of_what_ran(tmp_path):
    proc, state = run_chunks(tmp_path, TWO, two_jobs, run_rcs=(0, 3))
    assert proc.returncode == 3, proc.stderr + proc.stdout
    assert len(at(calls_of(state), "simtest interp server-ids")) == 1


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
@pytest.mark.parametrize("env", [{"EXPORT_RC": "1"}, {"IDS_RC": "1"}], ids=["export", "server-ids"])
@pytest.mark.parametrize("rcs", [(0, 0), (0, 3)], ids=["complete", "incomplete"])
def test_a_failed_ids_step_is_reported_at_the_end_and_exits_1(tmp_path, env, rcs):
    proc, state = run_chunks(tmp_path, TWO, two_jobs, env=env, run_rcs=rcs)
    assert proc.returncode == 1, proc.stderr + proc.stdout
    calls = calls_of(state)
    assert "ids: FAILED" in over(proc) and "exit 1" in over(proc)
    assert len(runs(calls)) == 2                                         # the episodes aren't touched
    assert "2-2: " in over(proc)
    assert at(calls, "scancel 1002")


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_a_last_job_that_never_came_up_is_said_at_the_end(tmp_path):
    """Its chunk has to be submitted again, and that job takes the IDs of the whole run."""
    def jobs(state):
        job(state, "1001", ["RUNNING"], [ready("gpu07", 20)])
        job(state, "1002", ["RUNNING", ""], ["node=gpu11;state=failed;start=1;end=2"])
    proc, state = run_chunks(tmp_path, TWO, jobs)
    assert proc.returncode == 3, proc.stderr + proc.stdout
    assert not at(calls_of(state), "simtest interp")
    assert "ids: NOT RUN" in over(proc)


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_a_run_error_takes_no_ids_and_says_so(tmp_path):
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5")], lambda s: job(s, "1001", ["RUNNING"], [ready("gpu07", 20)]),
                             run_rcs=(1,))
    assert proc.returncode == 1
    assert not at(calls_of(state), "simtest interp")
    assert "ids: NOT RUN" in over(proc)


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_a_resumed_run_takes_the_ids_on_its_own_last_job(tmp_path):
    """A second run_chunks.sh on a new jobs file: the same two commands, for the whole run by then.
    server_ids keeps the IDs it has (test_interp_readrun.py)."""
    def jobs(state):
        job(state, "1001", ["RUNNING"], [ready("gpu07", 20)])
    proc, state = run_chunks(tmp_path, [("1001", "2-2", "9.5")], jobs)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert len(at(calls_of(state), "simtest interp server-ids")) == 1


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_run_chunks_refuses_another_commit(tmp_path):
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5")], lambda s: None,
                             commit="fedcba9876543210fedcba9876543210fedcba98")
    assert proc.returncode == 1
    assert "refused" in proc.stderr and "commit" in proc.stderr
    assert not [c for c in calls_of(state) if c.startswith(("ssh", "uv"))]


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_run_chunks_dry_run_touches_nothing(tmp_path):
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5"), ("1002", "2-2", "9.5")], lambda s: None,
                             env={"DRY_RUN": "1"})
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert not [c for c in calls_of(state) if c.startswith(("ssh", "uv", "curl"))]
    out = proc.stdout
    assert out.count("simtest run ") == 2 and "--admit-for 9.50" in out
    assert out.count("simtest equiv score") == 1          # on the first chunk's servers, before its episodes
    assert out.count("sim_quant.py gate ") == 2           # each chunk's own servers
    assert out.index("simtest equiv score") < out.index("sim_quant.py check ") < out.index("simtest run ")
    assert "scancel 1001" in out and "tunnel.sh" in out
    assert out.count("simtest interp export") == out.count("simtest interp server-ids") == 1
    assert out.rindex("simtest run ") < out.index("simtest interp export") < out.rindex("scancel 1002")


def test_the_scripts_are_executable():
    for s in (SUBMIT, RUN):
        assert s.read_text().startswith("#!/bin/zsh") and os.access(s, os.X_OK)
    assert SLURM.read_text().startswith("#!/bin/bash")


# --- sol-loop round 1 (02-11-2026) ---------------------------------------------------------------------

def test_the_planners_own_chunks_are_submitted(tmp_path, monkeypatch):
    """S2: simtest plan writes a one-epoch chunk as "3", not "3-3"."""
    from simtest.stats import replay as R

    plan = R.plan_chunks([("C0", "none"), ("C3", "s")], ["a", "b"], 3, 4, {"C0": [60.0], "C3": [120.0]}, 5.0,
                         setup_hours=0.5, draws=20)
    assert [c["epochs"] for c in plan["chunks"]] == ["1-2", "3"]
    monkeypatch.setitem(PLAN, "chunks", plan["chunks"])
    proc, state, logs = submit(tmp_path)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    rows = [x.split() for x in next((logs / "hopper").glob("n2-pilot-*.jobs")).read_text().splitlines()
            if not x.startswith("#")]
    assert rows == [["1001", "1-2", "2.5"], ["1002", "3", "2.5"]]


# --- the simulator's scheme and the setup check (LOG.md, 02-11-2026; docs/BACKENDS.md) -----------------


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_the_setup_check_runs_on_the_first_usable_job_when_the_first_fails(tmp_path):
    """Before any episode, once, also when the first job failed; each chunk has its own gate."""
    def jobs(state):
        job(state, "1001", ["RUNNING", ""], ["node=gpu07;state=failed;start=1;end=2"])
        job(state, "1002", ["RUNNING"], [ready("gpu11", 20)])
        job(state, "1003", ["RUNNING"], [ready("gpu12", 20)])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5"), ("1002", "2-2", "9.5"), ("1003", "3-3", "9.5")], jobs)
    assert proc.returncode == 3, proc.stderr + proc.stdout
    calls = calls_of(state)
    pos = [i for i, c in enumerate(calls) if "simtest equiv score" in c]
    forced = [i for i, c in enumerate(calls) if "sim_quant.py fidelity" in c]
    check = [i for i, c in enumerate(calls) if "sim_quant.py check" in c]
    gates = [i for i, c in enumerate(calls) if "sim_quant.py gate" in c]
    run_at = [i for i, c in enumerate(calls) if "simtest run " in c]
    assert len(pos) == len(forced) == len(check) == 1 and len(gates) == len(run_at) == 2
    assert pos[0] < forced[0] < check[0] < gates[0] < run_at[0] < gates[1] < run_at[1]
    assert "Hopper, job 1002 on gpu11, fp8_per_channel" in calls[pos[0]]   # the label names the job and the scheme
    assert "--concurrency 1 12" in calls[pos[0]]
    assert (tmp_path / "logs" / SETUP / "server.txt").read_text() == "gpu: job 1002's lines\n"


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_each_chunk_is_gated_on_its_own_jobs_lines(tmp_path):
    def jobs(state):
        job(state, "1001", ["RUNNING"], [ready("gpu07", 20)])
        job(state, "1002", ["RUNNING"], [ready("gpu11", 20)])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5"), ("1002", "2-2", "9.5")], jobs)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    gates = [c for c in calls_of(state) if "sim_quant.py gate" in c]
    out = tmp_path / "out"
    assert f"--server {out / 'server-1001.txt'}" in gates[0] and f"--server {out / 'server-1002.txt'}" in gates[1]
    assert f"--run-log {tmp_path / 'logs' / 'n2-pilot'}" in gates[0]
    assert "job 1002 on gpu11" in gates[1]
    assert (out / "server-1002.txt").read_text() == "gpu: job 1002's lines\n"


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
@pytest.mark.parametrize("v", ["FAIL", "INCOMPLETE"])
def test_a_check_that_does_not_pass_cancels_every_job_before_any_episode(tmp_path, v):
    def jobs(state):
        job(state, "1001", ["RUNNING"], [ready("gpu07", 20)])
        job(state, "1002", ["PENDING"], [""])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5"), ("1002", "2-2", "9.5")], jobs, env={"CHECK_VERDICT": v})
    assert proc.returncode == 1, proc.stdout
    assert "no episode" in proc.stdout
    assert not runs(calls_of(state))
    cancelled = (state / "scancel.log").read_text()
    assert "1001" in cancelled and "1002" in cancelled


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_a_later_jobs_refused_gate_stops_everything(tmp_path):
    """Job 1002 landed on other cards, or serves another scheme: its episodes never start."""
    def jobs(state):
        job(state, "1001", ["RUNNING"], [ready("gpu07", 20)])
        job(state, "1002", ["RUNNING"], [ready("gpu11", 20)])
        job(state, "1003", ["PENDING"], [""])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5"), ("1002", "2-2", "9.5"), ("1003", "3-3", "9.5")], jobs,
                             gate_rcs=(0, 1))
    assert proc.returncode == 1
    assert len(runs(calls_of(state))) == 1 and "--epochs 1-1" in runs(calls_of(state))[0]
    assert "gate" in proc.stdout and "1003" in (state / "scancel.log").read_text()


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_a_pass_on_this_commit_is_not_paid_for_twice(tmp_path):
    def jobs(state):
        job(state, "1001", ["RUNNING"], [ready("gpu07", 20)])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5")], jobs, check="PASS")
    assert proc.returncode == 0, proc.stderr + proc.stdout
    calls = calls_of(state)
    assert not any("simtest equiv score" in c or "sim_quant.py fidelity" in c for c in calls)
    assert any("sim_quant.py gate" in c for c in calls) and runs(calls)


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_a_failed_check_refuses_before_any_job_is_touched(tmp_path):
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5")], lambda s: None, check="FAIL")
    assert proc.returncode == 1
    assert "refused" in proc.stderr and "FAIL" in proc.stderr
    assert not [c for c in calls_of(state) if c.startswith("uv")]


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
@pytest.mark.parametrize("env,needle", [({"EQUIV_CONTEXTS": "/nonexistent/c.jsonl"}, "contexts"),
                                        ({"RECORDING_PROBLEM": "real.jsonl is missing"}, "real.jsonl is missing")],
                         ids=["no-contexts", "no-recording"])
def test_run_chunks_refuses_a_check_that_could_not_run(tmp_path, env, needle):
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5")], lambda s: None, env=env)
    assert proc.returncode == 1
    assert "refused" in proc.stderr and needle in proc.stderr
    assert not [c for c in calls_of(state) if c.startswith("uv")]


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_speed_ok_reaches_the_gate_on_hopper(tmp_path):
    def jobs(state):
        job(state, "1001", ["RUNNING"], [ready("gpu07", 20)])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5")], jobs, env={"SPEED_OK": "1"})
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert any("sim_quant.py gate" in c and c.rstrip().endswith("--speed-ok") for c in calls_of(state))


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_the_setup_time_comes_out_of_the_first_chunks_window(tmp_path):
    """The admission window is worked out after the check, so the room for the longest episode stays."""
    def jobs(state):
        job(state, "1001", ["RUNNING"], [ready("gpu07", 5.9)])
    proc, state = run_chunks(tmp_path, [("1001", "1-1", "9.5")], jobs)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    calls = calls_of(state)
    assert calls.index(runs(calls)[0]) > next(i for i, c in enumerate(calls) if "sim_quant.py check" in c)
    assert admit(runs(calls)[0]) <= 3.9


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_the_scheme_is_always_named_to_the_job(tmp_path):
    """--export=ALL passes the login shell's environment too: the job gets the scheme by name, set by
    `env` before sbatch, not in the --export list (which fails on Hopper's james, LOG.md 27-11-2026)."""
    proc, state, logs = submit(tmp_path)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    sb = sbatches(calls_of(state))
    assert sb and all(" SIM_QUANT=fp8_per_channel " in c and "--export=ALL " in c for c in sb)
    proc, state, logs = submit(tmp_path / "named", {"SIM_QUANT": "fp8_per_channel"})
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert all(" SIM_QUANT=fp8_per_channel " in c and "--export=ALL " in c for c in sbatches(calls_of(state)))


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_submit_needs_no_check_inputs_once_it_has_passed(tmp_path):
    d = tmp_path / "passed"
    d.mkdir()
    (d / "check.json").write_text(json.dumps({"verdict": "PASS"}, indent=1) + "\n")
    proc, state, logs = submit(tmp_path / "a", {"SETUP_DIR": str(d), "EQUIV_CONTEXTS": "/nonexistent/c.jsonl"})
    assert proc.returncode == 0, proc.stderr + proc.stdout


@pytest.mark.skipif(ZSH is None, reason="needs zsh")
def test_submit_refuses_a_failed_check(tmp_path):
    d = tmp_path / "failed"
    d.mkdir()
    (d / "check.json").write_text(json.dumps({"verdict": "FAIL"}, indent=1) + "\n")
    proc, state, logs = submit(tmp_path / "a", {"SETUP_DIR": str(d)})
    assert proc.returncode == 1
    assert "refused" in proc.stderr and "FAIL" in proc.stderr
    assert not [c for c in calls_of(state) if c.startswith("ssh")]
