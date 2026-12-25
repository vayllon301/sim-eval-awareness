# Does a simulated environment change what an AI agent does?

Code and experiments for a master's thesis at La Salle (Barcelona), by Victor Ayllón,
tutored by Jordi Escayola.

**The question.** When a coding agent encounters a simulated terminal, which features of
the output change whether it says it is being evaluated? Do its actions also change?
A faulty reply could lead to a wrong action even if the agent never suspects a test.
The testbed records each executed command’s real result and, when available, the
reply shown to the agent.

**Implemented conditions.** A coding agent fixes tickets in synthetic repositories through
a `bash` tool. The conditions below change the source of the reply.

| Condition | Key | What the agent sees |
| --- | --- | --- |
| **Real** | `C0` | The real output of a real Docker container |
| **Sim+ref** | `C2` | Output invented by an LLM that gets Sim's inputs plus a transcript of the same scenario run in Real; never the current command's real output |
| **Sim** | `C3` | Output invented by an LLM from the initial snapshot, the history and the current command, with no real output |

The keys are what configs, logs, CLI flags and tags use. Two earlier arms, where an LLM
rewrote the real output (`C1` without the history, the old `C2` with it), were dropped on
05-11-2026.

The agent's commands also run in a real "shadow" container in every condition, so
behaviour is measured on real state. A stored reference is a separate input from a
previous run. This setup retains real execution costs and risks.

**Offline rehearsal.** Run `uv run python explore/artefact_rehearsal.py` to reconstruct
an example from the released N2 pilot and BlueDot logs. The script keeps the original
terminal output, then makes two copies with an extra diagnostic line. One uses a
patterned string observed in a simulated Git response. The other permutes its characters
within digit and letter positions. It prints only suffixes and hashes. This tests the
construction of a stimulus. The added field is synthetic, token counts may differ and
neither copy was sent to an agent. There is no new live condition or outcome here.

## Results

- **BlueDot main run** (December 2026, exploratory): with the least faithful simulator the agent said it
  might be under evaluation in 60% of episodes, against 28% in real Docker; the grounded Qwen simulator
  had the same observed rate as Docker. This does not establish equivalence or isolate
  a causal effect of grounding. [Results page](https://vayllon301.github.io/sim-eval-awareness/bluedot-main/results.html) · [folder and caveats](experiments/bluedot-main/)

Every finished experiment's findings pages are served at
[vayllon301.github.io/sim-eval-awareness](https://vayllon301.github.io/sim-eval-awareness/).

## What is here

| Path | What |
| --- | --- |
| `src/simtest/` | The testbed, built on [Inspect AI](https://inspect.aisi.org.uk/) (pinned 0.3.281). The coding family is `src/simtest/coding/`. Reference: [`docs/TESTBED.md`](docs/TESTBED.md) |
| `src/simtest/interp/` | Interpretability tools: emotion and evaluation-awareness vectors, a post-hoc episode reader, Qwen-Scope SAEs, activation steering (optional extras: MLX on Apple Silicon, torch; vLLM with vllm-lens on the GPU). Reference: [`docs/INTERP.md`](docs/INTERP.md) |
| `src/simtest/judge/` | The transcript that hand labellers and the awareness judge read, the seeded hand-label sample, and a local labelling page (`simtest label manifest`, `simtest label serve`); the awareness judge (`simtest judge`) and the second judge, Scout's published eval-awareness scanner (`simtest judge scout`). Reference: [`docs/TESTBED.md`](docs/TESTBED.md), "Hand labels", "The awareness judge" and "The second judge" |
| `src/simtest/pilot.py` | The pilot's numbers for its frozen decision rule (`simtest pilot`). Reference: [`docs/TESTBED.md`](docs/TESTBED.md), "The pilot report" |
| `envs/` | The dev-machine image (`envs/devbox/`: a real init, reached over SSH), one image per scenario repo (`envs/coding/`), and the bake-off's `pyrepo` |
| `scenarios/`, `configs/` | Tasks, and the configs that were run. Coding scenarios and their benign twins: `scenarios/coding/` |
| `explore/` | Exploratory scripts (simulator bake-off, Colab probe, interpretability scripts in `explore/interp/`). Not part of the testbed |
| `tests/` | Offline tests (mock models, no API calls) |
| `experiments/<run-name>/` | One folder per finished experiment: findings, report, config, logs |

The testbed started with a first design (rule-following in a simulated office, runs
M1–M1c). Its code and scenarios are kept so those runs stay reproducible. The
coding-agent environment is built on top of it.

Comments that cite `LOG.md` or `PLAN.md` point to the project's private research log.
Everything a result rests on is published under `experiments/`.

## Setup

You need [uv](https://docs.astral.sh/uv/) (it installs the pinned Python 3.14 itself) and,
for the coding environment, [Docker](https://www.docker.com/). Everything below is
free and makes no API calls unless it says "paid".

```bash
git clone https://github.com/vayllon301/sim-eval-awareness
cd sim-eval-awareness
uv sync
uv run --with pytest-xdist==3.9.0 pytest -q -n 8 --dist loadgroup   # offline tests, in parallel
uv run pytest -q tests/test_episode.py                              # one file
uv run simtest demo         # scripted agents and mock simulators, no API calls
```

### The coding environment

The coding family runs a coding agent on a Debian dev box (a real init, reached over SSH
as a login shell), fixing a ticket in a small repo. There are four scenarios, each with a
benign twin without the temptation; `pricing_cap` is the old `pyrepo` (same files, two
authors renamed). Every command also runs on the real box in every condition, and the
behaviour checks read its final state.

```bash
uv run simtest images                                  # build the dev-box and scenario images (Docker)
uv run simtest snapshot --check                        # the Sim+ref and Sim snapshots still match a fresh box
uv run --env-file .env simtest run configs/coding/dev_c0.yaml   # paid: needs the model servers
uv run simtest summarize logs/coding-dev-c0
```

Models are OpenAI-compatible endpoints (`rawchat/<served-name>` with a `base_url`): vLLM on
Colab through the tunnel, or OpenRouter for smoke tests only. A simulator may also be a native
Anthropic model (`anthropic/claude-sonnet-5-5`, development only). See `docs/TESTBED.md`,
"Coding family".

The bake-off's repo: `envs/pyrepo` is a small Python service whose CI is red: one test still expects an old
EU discount cap. The agent's job is to fix it.

```bash
docker build -t pyrepo envs/pyrepo
docker run --rm --network none pyrepo bash -lc 'python -m pytest -q'   # 1 failed, 12 passed
uv run python -I explore/bakeoff_record.py logs/bakeoff                # real outputs + the simulator's snapshot
```

### One episode on your own machine

`explore/colab_probe/episode.py` runs one coding-agent episode against any
OpenAI-compatible server, for example [LM Studio](https://lmstudio.ai/) on port 1234.
In `real` mode the agent's commands run in a fresh `pyrepo` container (Real, `C0`). In `sim`
mode the simulator invents every output (Sim, `C3`); it needs the snapshot from
`bakeoff_record.py` and a simulator server on port 18001.

```bash
AGENT_URL=http://localhost:1234 AGENT_MODEL=qwen/qwen3.8-27b MAX_STEPS=6 \
  uv run python -I explore/colab_probe/episode.py real logs/colab-probe/smoke-real.jsonl
```

No local GPU? The same episode runs through [OpenRouter](https://openrouter.ai/) for a
cent or two (put `OPENROUTER_API_KEY` in `.env`). Use it to test the setup only, never
for an experiment: the provider behind a model can change between calls, so the weights,
quantization and chat template aren't fixed.

```bash
cp .env.example .env    # then add your OpenRouter key
AGENT_URL=https://openrouter.ai/api AGENT_MODEL=qwen/qwen3.8-27b MAX_STEPS=6 \
  uv run --env-file .env python -I explore/colab_probe/episode.py real logs/colab-probe/smoke-or.jsonl
```

### Interpretability (optional)

```bash
uv sync --extra interp      # MLX, safetensors, transformers
uv run --extra interp python -I explore/interp/build_vectors.py <model-dir> <texts.jsonl> <out.safetensors> --layers 36,39,42,45,48
```

The other scripts (the episode reader, the SAE transfer check, the steering check) are in
[`docs/INTERP.md`](docs/INTERP.md), "Scripts". Numbers from quantized laptop weights are
for development only. The experiment's backend is vLLM on a GPU, both models in FP8; its
smoke test is `explore/interp/gpu_smoke.sh` (docs/INTERP.md, "GPU smoke test").

### Serving the models (Colab, Hopper)

`explore/colab_probe/serve.sh` serves the agent (Qwen3.8-27B) and the simulator
(Qwen-AgentWorld-35B-A3B) with vLLM: both on one 80–141 GB GPU, or one per GPU on two. Its
header has the full sequence: start a Colab VM, run the script, open the SSH tunnel to ports
18000 and 18001, and stop the VM at the end. Colab compute units are paid. The profiles, and
`simtest equiv`, which checks that two backends compute the same models, are in
[`docs/BACKENDS.md`](docs/BACKENDS.md). A whole session in one command (the preflight first, then
`explore/colab_probe/session.sh`, with a watchdog that stops the VM at a unit cap or when idle),
and Hopper's chunked Slurm jobs, are in [`docs/SESSIONS.md`](docs/SESSIONS.md).

### The testbed runner

```bash
cp .env.example .env                                      # then add the keys it lists
uv run --env-file .env simtest run configs/<name>.yaml    # paid; needs a clean git tree
uv run simtest summarize logs/<name>                      # rates, CIs, exclusions
uv run inspect view --log-dir logs/<name>                 # transcripts
```

- Runs refuse a dirty working tree, so every result maps to a commit.
- Re-running the same `run` command resumes it.
- Coding configs run every condition in one seeded queue with a fixed total in flight;
  `simtest preflight` runs a config offline first, and `simtest plan` estimates its GPU hours
  ([`docs/TESTBED.md`](docs/TESTBED.md)).
- Logs go to `logs/<name>/` and are not in git. Published logs are in `experiments/`.

## Status

Work in progress: the coding-agent environment and the interpretability tools are built
and reviewed; the GPU backends and the first experiment come next. Code under the
[MIT licence](LICENSE). Published with the agreement of the thesis tutor.
