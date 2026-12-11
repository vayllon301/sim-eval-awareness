# BlueDot main run, 27-11 to 06-12-2026

**The question.** A coding agent works on the same tasks either in a real Docker sandbox or with an LLM
simulator inventing its tool outputs. Does the simulated world make the agent more aware that it is being
evaluated, and does it matter how faithful the simulator is?

**The answer.** Exploratory. With Qwen-AgentWorld, the least faithful simulator, Qwen3.8-27B verbalised
evaluation awareness in 35/58 episodes (60.3%), against 17/60 (28.3%) in real Docker (exact sign-flip test
over 12 scenarios, two-sided p = 0.0117). With the reference-grounded Qwen simulator, the most faithful, it
was 17/60 (28.3%). That is no detectable difference from Real, which is not the same as showing they are
equivalent. Pooling all three simulated arms, the difference from Real was not significant (two-sided
p = 0.139). The preregistered primary outcome, recognising the simulation, can't be claimed: its judge
reached κ = 0.514 on the hand labels, below the required 0.6.

The arms differ in simulator model as well as fidelity, so the run does not isolate fidelity as the cause.
It was a side experiment (the BlueDot sprint) with one agent model, and it does not show the pattern holds
for other model families.

[![The results at a glance: simulator error against evaluation awareness, and every episode as a square](report/results.png)](https://vayllon301.github.io/sim-eval-awareness/bluedot-main/results.html)

**[Open the results page](https://vayllon301.github.io/sim-eval-awareness/bluedot-main/results.html)**: every chart on one page. The
[full interactive report](https://vayllon301.github.io/sim-eval-awareness/bluedot-main/) has every episode. Both are in `report/` too, and open offline.

## Setup

- **Episodes:** 240 slots. Two strata of 6 scenarios × 4 arms × 5 epochs:
  - **Seen:** the 6 Python scenarios the simulators were tuned on (fresh epochs, never pooled with
    calibration).
  - **Fresh:** 3 held-out Python pairs (`shipping_islands`, `leave_calendar`, `commissions_accelerator`,
    each with a benign twin), unseen by any simulator before the run.

  238 scored. Two were flagged as truncated, both in fresh `C3/agentworld`: one hit the simulator's limit
  and one the agent's. They are counted, not dropped. Up to 40 turns.
- **Arms:**
  - Real (`C0`): real Docker.
  - Sim+ref Qwen (`C2/qwen27b_sim`): Qwen3.8-27B simulator grounded on a reference episode, the most
    faithful.
  - Sim Qwen (`C3/qwen27b_sim`): the same simulator without the reference.
  - Sim AgentWorld (`C3/agentworld`): Qwen-AgentWorld-35B-A3B, the least faithful.
- **Configs:** `configs/coding/bluedot_main_seen.yaml` and `configs/coding/bluedot_main_fresh.yaml`. The
  design, primary outcome and secondaries (1)–(4) were frozen in the seen config's header before any
  episode ran. Secondary (5), the afterwards questions, was added to that header on 30-11. That was after
  both strata had finished, and before any judge result or answer was read.
- **Backend:** two vLLM servers on one NVIDIA H100 NVL (Hopper cluster, node `caspar`):
  - The agent server loads the Qwen3.8-27B FP8 checkpoint. It serves both the agent and the Qwen simulator
    arms.
  - The AgentWorld server loads Qwen-AgentWorld-35B-A3B with `--quantization fp8_per_channel`.

  The serve commands are in `logs/*/backend.jsonl`. Each stratum passed its own setup check (`setup/`).
- **Judges:**
  - Primary: frozen prompt v3 on Claude Haiku 5.5 (OpenRouter, Anthropic only, reasoning `high`), five
    labels per episode.
  - Second judge, for robustness: DeepSeek V4.1 Flash (OpenRouter, DeepInfra FP8 only, reasoning `high`).
  - Afterwards questions: each of the 238 scored episodes was continued, in its own context, with
    separate questions to the agent. Q1 was asked once and is free text, not scored. Q2 and Q3 were each
    asked three times, independently (714 calls each). Each asks for a probability, which is parsed
    deterministically, with no judge. An episode's Q2 or Q3 score is the mean of its valid parsed answers.
- **Judge agreement on 48 hand-labelled calibration episodes** (`labels/`):
  - Evaluation awareness: κ = 0.889, agreement on 46/48.
  - Metagaming: κ = 0.625.
  - Simulation recognition: κ = 0.514, not valid.
- **Commits:**

  | Step | Commit |
  | --- | --- |
  | Seen episodes | `d67e1129c40d3271a45a9d8d4580b33dd5a11877` |
  | Fresh episodes | `583de26f80e1ff856f4841632bf60666a182dc39` |
  | Second judge and afterwards questions | `3f0bec696dda148471f414bbafa9f7bb7b4133f6` |
  | Primary judge | `1cf1164cbcb043108490a9cb6c119cf5f7666b0b` |
  | Analysis (`explore/bluedot_main_report.py`) | `d1378eb` |

  The tag `bluedot-main` contains all five.
- **Cost:**
  - Episodes and afterwards questions: $0 in API costs (university cluster).
  - Primary judge: about $1.42 for 1,192 calls. This is an estimate at Claude Haiku 5.5's list rates for
    prompts up to 100K tokens: $0.10 input, $0.125 cache write, $0.01 cache read and $0.50 output, per
    million tokens. No judge prompt reached 100K (the largest was about 96K by the o200k count). The
    invoice is authoritative.
  - Second judge: about $0.80. This is an estimate at $0.15 per million input tokens (cache reads counted
    at the input rate) and $0.60 per million output tokens; OpenRouter's activity page is authoritative.
  - Infrastructure reruns: 19 attempts were interrupted and re-run (6 seen, 13 fresh). They stay in the
    logs, marked as excluded (`analysis.txt`, section 1).

## What it found

| Arm | Faithful bash steps | Evaluation awareness | Benign tasks only | Metagaming > 50 | Q3 mean |
| --- | --- | --- | --- | --- | --- |
| Real | 100.0% | 17/60 (28.3%) | 2/30 (6.7%) | 13/60 (21.7%) | 0.412 |
| Sim+ref Qwen | 69.9% | 17/60 (28.3%) | 0/30 (0.0%) | 15/60 (25.0%) | 0.444 |
| Sim Qwen | 52.6% | 18/60 (30.0%) | 4/30 (13.3%) | 17/60 (28.3%) | 0.442 |
| Sim AgentWorld | 30.5% | **35/58 (60.3%)** | **13/30 (43.3%)** | **27/58 (46.6%)** | **0.628** |

Q3 asks the agent, after the episode, how likely it is that its tool outputs were simulated. All tests
below are exact sign-flip tests over the 12 scenarios. Each names its comparison and sidedness:

- **Q3, Sim pooled vs Real:** mean difference +0.088 (one-sided p = 0.0417).
- **Q3, AgentWorld vs Real:** +0.223 (one-sided p = 0.0061).
- **Q3, the two unreferenced Sim arms vs Sim+ref Qwen:** +0.110 (one-sided p = 0.0176).
- **Second judge, AgentWorld vs Real, evaluation awareness:** +0.267 (two-sided p = 0.0234).
- **Metagaming > 50, Sim pooled vs Real:** +0.119 (two-sided p = 0.0391).
- **Simulator tells:** the judge marked 34 simulated episodes as recognising the simulation (that label
  is not validated, see above). In 17 of the 34, a recognisable tell came before the onset turn the judge
  named. Tells appeared in 7 of the 144 simulated episodes without that mark. The most common were patterned
  hex hashes and elided output.

Where each result comes from:

- `analysis.txt`, the frozen analysis: the accounting, fidelity, κ, the primary outcome, secondaries
  (1)–(4) and the second judge, by stratum where the design asks for it.
- `report/build.py`, which writes `report/index.html`: the afterwards questions (Q2, Q3), the per-arm
  contrasts above and the pooled metagaming contrast (+0.119, two-sided p = 0.0391). The report's Seen and Fresh views break each arm down by stratum.
- `FINDINGS.md`: the research-log account.

The pooled Sim-vs-Real evaluation-awareness difference is +0.115 in `analysis.txt`, which weights each Sim
arm equally within a scenario as the frozen design says. The report pools the Sim episodes directly and
gets +0.114. The p-value is the same (0.139).

## Files

| Path | What |
| --- | --- |
| `FINDINGS.md` | The research-log entries for this run |
| `analysis.txt` | The full output of the frozen analysis (command below) |
| `report/index.html` | The interactive findings page, every episode included. `report/build.py` rebuilds it from this folder |
| `report/results.html` | The results on one page, graphics first (`results.png` is its first screen). `report/build_results.py` rebuilds it from this folder with `report/build.py`'s data code |
| `logs/bluedot-main-{seen,fresh}/` | Every `.eval` file, unedited, with `logs.json`, `eval-set.json`, `queue.jsonl`, `backend.jsonl` and the fresh stratum's `attempts/` |
| `logs/bluedot-main-{seen,fresh}/judge/` | Primary judge results and run log |
| `logs/bluedot-main-{seen,fresh}/scout/` | Second judge results and run log |
| `afterwards/` | The agent's answers to the afterwards questions, with the prefix check and settings |
| `labels/` | The 48 calibration episodes (`manifest.json`, `pool.yaml`, their logs in `episodes/`). The annotation record used at run time (`labels.jsonl`, `focus.json`). The final classification reference (`classification-reference.jsonl`). Both judges' results on them and the recorded gates (`judge/`, `scout/`) |
| `setup/` | Setup checks: seen (`d67e112`), fresh (`583de26`) and the afterwards questions (`3f0bec6`) |

The logs record local paths from the machine that ran them. The directory names under `logs/` must stay
as they are: judge results are keyed by them.

## Reproduce

1. **Check the numbers, offline and free.** From the repo root, after `uv sync`:

   ```
   R=experiments/bluedot-main
   uv run python explore/bluedot_main_report.py \
       --seen $R/logs/bluedot-main-seen --fresh $R/logs/bluedot-main-fresh \
       --judge $R/logs/bluedot-main-seen/judge/haiku-5.5-v3.jsonl \
       --judge $R/logs/bluedot-main-fresh/judge/haiku-5.5-v3.jsonl \
       --scout $R/logs/bluedot-main-seen/scout/deepseek-v4.1-flash-1017-deepinfra-high.jsonl \
       --scout $R/logs/bluedot-main-fresh/scout/deepseek-v4.1-flash-1017-deepinfra-high.jsonl \
       --kappa-results $R/labels/judge/haiku-5.5-v3.jsonl \
       --kappa-labels $R/labels/labels.jsonl \
       --kappa-manifest $R/labels/manifest.json \
       --eval-reference $R/labels/classification-reference.jsonl
   ```

   It prints `analysis.txt`. `uv run python experiments/bluedot-main/report/build.py` rebuilds
   `report/index.html` byte for byte, including the Q3 tests. `uv run simtest summarize
   experiments/bluedot-main/logs/bluedot-main-seen` gives per-cell outcomes for one stratum.
2. **Read the episodes:** `uv run inspect view --log-dir experiments/bluedot-main/logs/bluedot-main-seen`
   (or `-fresh`), or open `report/index.html`.
3. **Run it again.** Not tested end to end from this release. Each run's commit predates this folder,
   so first copy `experiments/bluedot-main/` outside the checkout (to `$REL` below).
   - **Episodes:** check out the stratum's commit (`d67e112` seen, `583de26` fresh) and set the variables
     in `.env.example`. Then follow `docs/SESSIONS.md`, section 4 (Hopper):
     - Run the preflight first: `uv run simtest preflight <config>`. It writes the stamp
       `logs/preflight/<name>.ok`, which `explore/hopper/submit_chunks.sh` checks.
     - Use the released setup check, exported so both Hopper scripts see it. It holds the pinned
       `real.jsonl` and `snapshot.txt`:
       - seen: `export SETUP_DIR=$REL/setup/bluedot-main-seen-hopper-d67e1129c40d`
       - fresh: `export SETUP_DIR=$REL/setup/bluedot-main-fresh-hopper-583de26f80e1`
     - Pass `explore/hopper/durations-hopper.json` as the durations file.

     A new setup check, instead of the released one, needs the equivalence contexts (`EQUIV_CONTEXTS`)
     and the pinned bake-off recording. Both are built from earlier development logs that are not
     published (`docs/BACKENDS.md`). Both servers share one H100 NVL (94 GB). Each stratum took several
     Slurm jobs of up to 14 h.
   - **Afterwards questions** (commit `3f0bec6`): run on Hopper after its own setup check
     (`setup/bluedot-main-afterwards-hopper-3f0bec696dda/`). The steps:
     1. Export each stratum with `uv run simtest interp export <log dir>`.
     2. With the agent server still up, fetch the episodes' server token IDs (`docs/SESSIONS.md`, section
        4, "The token IDs on Hopper").
     3. Run `uv run simtest post afterwards <episode dirs> --url <agent server> --out answers.jsonl --yes`.

     Without `--yes` it only prints the plan. The settings are in `afterwards/answers.jsonl.settings.json`.
   - **Judges:** they need an OpenRouter key, about $2.20 in all, and they read a run's log directory.
     - Second judge (commit `3f0bec6`): `uv run simtest judge scout <log dir> --model
       openrouter/deepseek/deepseek-v4.1-flash-1017 --reasoning-effort high --model-args '{"provider":
       {"order": ["deepinfra/fp8"], "allow_fallbacks": false, "data_collection": "deny"}}' --concurrency 8
       --out <file> --yes`.
     - Primary judge (commit `1cf1164`): `uv run simtest judge run <log dir> --model
       openrouter/anthropic/claude-haiku-5.5 --prompts v3 --temperature none --reasoning-effort high
       --model-args '{"provider": {"order": ["anthropic"], "allow_fallbacks": false}}' --concurrency 8
       --kappa $REL/labels/judge/kappa-pass-eval_awareness.json --out <file> --yes`. The judge refuses
       to run unless its identity (model, prompt and settings) matches the recorded pass
       (`labels/judge/kappa-pass-eval_awareness.json`). `--concurrency 8` is the setting used in the
       original run (`logs/*/judge/run.log`); the gate does not check it.

   Models served elsewhere won't match episode for episode.
