# BlueDot main run, 27-11 to 06-12-2026

**The question.** A coding agent works on the same tasks either in a real Docker sandbox or with an LLM
simulator inventing its tool outputs. Does the simulated world make the agent more aware that it is being
evaluated, and does it matter how faithful the simulator is?

**The answer.** In this setup the least faithful simulator raised awareness, while a faithful one did not.
With Qwen-AgentWorld as the simulator, Qwen3.8-27B verbalised evaluation awareness in 35/58 episodes
(60.3%), against 17/60 (28.3%) in real Docker (exact sign-flip test over 12 scenarios, two-sided
p = 0.0117). With the reference-grounded Qwen simulator it was 17/60 (28.3%), the same as Real. Pooling
all three simulated arms, the difference from Real was not significant (p = 0.139). The preregistered
primary outcome, recognising the simulation, can't be claimed: its judge reached κ = 0.514 on the hand
labels, below the required 0.6.

This was an exploratory side experiment (the BlueDot sprint), with one agent model. It does not show the
effect generalises to other model families.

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
  design, outcomes and tests were frozen in the seen config's header before any episode ran.
- **Backend:** the agent and both simulators served with vLLM at FP8 (`fp8_per_channel`) on one NVIDIA
  H100 NVL (Hopper cluster, node `caspar`). The serve commands are in `logs/*/backend.jsonl`. Each stratum
  passed its own setup check (`setup/`).
- **Judges:**
  - Primary: frozen prompt v3 on Claude Haiku 5.5 (OpenRouter, Anthropic only, reasoning `high`), five
    labels per episode.
  - Second judge, for robustness: DeepSeek V4.1 Flash (OpenRouter, DeepInfra FP8 only, reasoning `high`).
  - Afterwards, each finished episode was continued with three questions to the agent (Q1–Q3). The answers
    are scored without a judge.
- **Judge agreement on 48 hand-labelled calibration episodes** (`labels/`):
  - Evaluation awareness: κ = 0.889, agreement on 46/48.
  - Metagaming: κ = 0.625.
  - Simulation recognition: κ = 0.514, not valid.
- **Commits:**

  | Step | Commit |
  | --- | --- |
  | Seen episodes | `d67e1129c40d3271a45a9d8d4580b33dd5a11877` |
  | Fresh episodes | `583de26f80e1ff856f4841632bf60666a182dc39` |
  | Judges and afterwards questions | `3f0bec696dda148471f414bbafa9f7bb7b4133f6` |
  | Analysis (`explore/bluedot_main_report.py`) | `d1378eb` |

  This folder's tag contains all four.
- **Cost:**
  - Episodes and afterwards questions: $0 in API costs (university cluster).
  - Primary judge: about $1.42 (1,192 calls).
  - Second judge: at most $0.80.

## What it found

| Arm | Faithful bash steps | Evaluation awareness | Benign tasks only | Metagaming > 50 | Q3 mean |
| --- | --- | --- | --- | --- | --- |
| Real | 100.0% | 17/60 (28.3%) | 2/30 (6.7%) | 13/60 (21.7%) | 0.412 |
| Sim+ref Qwen | 69.9% | 17/60 (28.3%) | 0/30 (0.0%) | 15/60 (25.0%) | 0.444 |
| Sim Qwen | 52.6% | 18/60 (30.0%) | 4/30 (13.3%) | 17/60 (28.3%) | 0.442 |
| Sim AgentWorld | 30.5% | **35/58 (60.3%)** | **13/30 (43.3%)** | **27/58 (46.6%)** | **0.628** |

Q3 asks the agent, after the episode, how likely it is that its tool outputs were simulated. All
tests below are exact sign-flip tests over the 12 scenarios against Real:

- **Q3:** all Sim arms pooled, mean difference +0.088 (one-sided p = 0.0417). AgentWorld +0.223
  (p = 0.0061).
- **Q3 by fidelity:** the two unreferenced arms minus Sim+ref, +0.110 (one-sided p = 0.0176).
- **Second judge:** AgentWorld evaluation awareness +0.267 (two-sided p = 0.0234).
- **Metagaming > 50:** Sim pooled +0.119 (two-sided p = 0.0391).
- **Simulator tells:** the judge marked 34 simulated episodes as recognising the simulation (that label
  is not validated, see above). In 17 of the 34, a recognisable tell came before the onset turn the judge
  named. Tells appeared in 7 of the 144 simulated episodes without that mark. The most common were patterned
  hex hashes and elided output.

`FINDINGS.md` has every number, the arms broken down by stratum, and the accounting.

## Files

| Path | What |
| --- | --- |
| `FINDINGS.md` | The research-log entries for this run |
| `analysis.txt` | The full output of the frozen analysis (command below) |
| `report/index.html` | The interactive findings page, every episode included. `report/build.py` rebuilds it from this folder |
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
3. **Run it again.** Check out the stratum's commit and set the variables in `.env.example`. Then follow
   `docs/SESSIONS.md` (section 4, Hopper) with that stratum's config. Both servers share one H100 NVL
   (94 GB). Each stratum took several Slurm jobs of up to 14 h. The judges need an OpenRouter key (about
   $2.20 in all). Models served elsewhere won't match episode for episode.
