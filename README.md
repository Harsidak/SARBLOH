<div align="center">

# SARBLOH

### Transforming Integer Grids to Spatial Intuition:<br>Perception, Not Planning, Governs ARC-AGI-3

[![arXiv](https://img.shields.io/badge/arXiv-2611.06793-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.06793)
[![Kaggle Writeup](https://img.shields.io/badge/Kaggle-Writeup-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/transforming-integer-grids-to-spatial-intuition)
[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?style=for-the-badge&logo=jupyter&logoColor=white)](https://www.kaggle.com/code/banwait13/sarbloh-experimentation/notebook)
[![Dataset](https://img.shields.io/badge/Dataset-SarblohAgent-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/dsv/21700961)
[![Blog](https://img.shields.io/badge/Blog-Read-111111?style=for-the-badge&logo=readdotcv&logoColor=white)](https://harsidaksinghbanwait.com/blog/7)
[![Tests](https://img.shields.io/github/actions/workflow/status/Harsidak/SARBLOH/tests.yml?branch=main&style=for-the-badge&label=Tests)](https://github.com/Harsidak/SARBLOH/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/License-MIT--0-555555?style=for-the-badge)](LICENSE)

[✨ Getting started](#-getting-started) • [📖 How it works](#-how-it-works) • [🧪 Experiments](#-experiments) • [🗂️ Repository](#️-repository)

[📌 Citation](#-citation) • [🌻 Acknowledgements](#-acknowledgements) • [📫 Contact](#-contact)

</div>

---

**SARBLOH** is an offline, open-weight agent for [ARC-AGI-3](https://arcprize.org/arc-agi/3/) (ARC Prize 2026).
ARC-AGI-3 drops an agent into a game it has never seen, with no instructions, and scores it by how few actions it
needs compared with a human. Our bet: what breaks first is *seeing*, not planning. So every frame passes through a
deterministic perception engine before the model reads it, and the model then acts by writing and running Python.

<div align="center">

**24.50** final private score on the hidden Kaggle set &nbsp;·&nbsp; **143 / 183** public levels in one pass &nbsp;·&nbsp;
**35 ms** perception per frame &nbsp;·&nbsp; **one GPU, offline, 9 h**

<img src="Writing/figures/png/per_game.png" width="100%" alt="Efficiency score per public game: SARBLOH against five frontier API models">

<sub>Action efficiency on the 25 public ARC-AGI-3 games, sorted by SARBLOH's score. SARBLOH runs an open-weight
model on one GPU; the other five are frontier API models. Each SARBLOH point is its best score on that game across
runs.</sub>

</div>

> [!NOTE]
> Public-game scores are a development signal only, since those games are partly memorised by now. The hidden Kaggle
> score is the uncontaminated number. The paper analyses the 26 Oct 2026 submission (16.53 public, 14.02 private). The
> final submission (29 Oct) scored 17.07 public and 24.50 private, rank 2,249 of 4,926 teams on the public leaderboard.
> The leading entries scored above 70, so this is a mid-table result.

*Sarbloh* means "all-steel".

---

## 📖 How it works

<div align="center">
<img src="Writing/figures/png/perception_pipeline.png" width="100%" alt="Perception pipeline: plain frame, objects, relations, map and briefing">
</div>

1. **See.** A zero-parameter perception engine ([`perception.py`](Sarbloh/harness/agent/perception.py)) turns each
   64×64 frame into tracked objects, a map, and a **briefing** that separates `MEASURED` facts (true by construction)
   from `GUESSES` (each with a confidence and the one action that would test it).
2. **Think in code.** One tool: a persistent Python kernel. The agent models the game, searches its model, and sends a
   whole path with `await play(path, predict)`, which stops at the first move its model got wrong.
3. **Remember.** `GOAL`, `PLAN`, `HYPOTHESES` and `FINDINGS` live as kernel variables. The prompt is append-only, so
   98.4% of prompt tokens come from the prefix cache, and a curator writes cross-game lessons at every level-up.
4. **Serve.** Qwen3.8-Flash-Next (125B MoE, 6B active, W4A16) on SGLang, with a watchdog and a scheduler that keeps 25
   games alive on 10 GPU slots.

The full account, with ablations and negative results, is in the [paper](https://arxiv.org/abs/2611.06793).

---

## ✨ Getting started

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

**See the perception engine on a real frame.** No GPU and no model needed:

```bash
git clone https://github.com/Harsidak/SARBLOH && cd SARBLOH
uv sync                                   # base environment
uv run python scripts/fetch_games.py      # the 25 public games, pinned versions, from the ARC API
uv run python Writing/scripts/make_perception_figure.py ls20 r11l
```

This is what the agent is told about the first frame of `ls20`
([`briefing.txt`](Writing/figures/perception/ls20/briefing.txt)):

```text
BRIEFING (arrow keys)
MEASURED (certain):
- Floor is a 5x5 tile grid.
- obj 4 (blue 6-cell shape): sits inside a black box that is NOT plain floor; the floor reaches the box's bottom side in 5 steps (the only way in)
- obj 6 (white/light grey plus): reachable in 6 steps
- obj 4 (blue 6-cell shape) is directly above obj 10 (blue/orange square) (shared columns 35-37)
- obj 12 (blue irregular shape (24 cells)) (drawn 2x bigger), mirrored left-right OR turned 90 deg clockwise, becomes exactly obj 4 (blue 6-cell shape)
- 3 identical red square (2x2): obj 16, 17, 18 -> a count of something (lives, items, tiles)
- obj 6 (white/light grey plus) has a symmetric shape but lopsided colours (marks a direction/state)
- obj 10 (blue/orange square) has a symmetric shape but lopsided colours (marks a direction/state)
GUESSES (check with one action):
- obj 10 (blue/orange square) = YOU (80%) - test: press one arrow key: it should move one tile and the gauge should drop
- obj 12 (blue irregular shape (24 cells)) = INVENTORY (80%) - test: watch it after touching the modifier
- obj 4 (blue 6-cell shape) = GOAL (75%) - test: get the right thing into it and see if the level ends
- obj 15 (yellow bar) = MOVES LEFT (75%) - test: take any action and check it shrinks by one unit
- obj 16, 17, 18 (red square) = LIVES (75%) - test: watch it when the gauge runs out or you fail
- obj 6 (white/light grey plus) = MODIFIER (67%) - test: step onto it, then check whether the inventory icon changed
```

The same folder gets the map, the plain frame and the object list.

**Run the tests:**

```bash
uv run python tests/run_all.py            # 33 CPU-only test suites, about two minutes
```

**Play locally** against any OpenAI-compatible server (llama.cpp, vLLM, SGLang). This tests the plumbing only: a small
local model's score says nothing about the Kaggle run.

```bash
cd Sarbloh
uv run python -m harness.run --games ls20 --minutes 10 --max-actions 60 \
    --base-url http://127.0.0.1:8080/v1 --ctx 16384 --vision
```

**Run on Kaggle.** Open the [notebook](https://www.kaggle.com/code/banwait13/sarbloh-experimentation/notebook), or push
your own copy (credentials in a git-ignored `.env` or `~/.kaggle/kaggle.json`):

```bash
uv run python scripts/kaggle_push.py experimentation          # push + run
uv run python scripts/kaggle_push.py experimentation-status   # poll
uv run python scripts/kaggle_push.py experimentation-output   # download outputs into runs/
```

<details>
<summary><b>Build the paper</b></summary>

```bash
uv run python Writing/scripts/plot_results.py           # figures (PDF for the paper, PNG for this README)
cd Writing && latexmk -pdf main.tex                     # -> Writing/output/main.pdf (needs TeX Live)
```
The figure data is committed in [`Writing/data/`](Writing/data/), so this works without the run logs.
</details>

---

## 🧪 Experiments

Every change started as `Lab/experiments/E###_name/hypothesis.md` (mechanism, prediction, kill criterion) before any
code was written, and a `verdict.md` was added when the experiment closed. Ids were never reused, so the gaps are
ideas from [`BACKLOG.md`](Lab/experiments/BACKLOG.md) that never got a folder. Public-game results are smoke tests;
only the hidden Kaggle score counts as evidence.

**Hidden-set score over time.** These are the main steps out of 33 submissions. The full list is in
[`kaggle_submissions.csv`](Lab/history/kaggle_submissions.csv), and the commit behind each step is in
[`LEDGER.md`](Lab/history/LEDGER.md).

| Date | Private | Public | What changed |
| --- | ---: | ---: | --- |
| 28 Sep to 3 Oct | 0.00 to 0.95 | 0.00 to 0.27 | Prime Agent port on Gemma-4-31B and Qwen3.8-27B |
| 5 Oct | 4.52 | 5.14 | Qwen3.8-Flash-Next on SGLang |
| 8 Oct | 6.15 | 5.65 | Python tool and action tool merged into one |
| 21 Oct | 9.87 | 10.98 | |
| 26 Oct | 14.02 | 16.53 | the run the paper analyses |
| 28 Oct | 20.39 | 16.30 | stuck review, curator upgrade, more guardrails |
| **29 Oct** | **24.50** | **17.07** | **final submission:** geometry tools |

<details>
<summary><b>Experiment index (35 folders)</b></summary>

*Outcome* is taken from the folder's `verdict.md` where one exists; "no verdict" means the folder has only a
hypothesis. *Final agent* says whether the mechanism is in the code of the 24.50 submission (`Sarbloh/`).

| Id | Experiment | Axis | Outcome | Final agent |
| --- | --- | --- | --- | --- |
| [E001](Lab/experiments/E001_duck_fast_vllm) | Tufa Labs' Duck agent with a faster vLLM serving layer | serving | baseline, no verdict | no |
| [E02](Lab/experiments/E02_png_scaled_perception) | Whole frame as a 10× PNG instead of cell deltas | perception | kept | yes |
| [E03](Lab/experiments/E03_segmentation_ascii) | Segmented objects and an ASCII grid next to the image | perception | kept | replaced by E116 |
| [E003](Lab/experiments/E003_prime_harness_smoke) | Prime Agent harness, 1-hour smoke on Kaggle | harness | plumbing pass, agent fail | harness base |
| [E004](Lab/experiments/E004_forced_harness_local) | Host-forced compaction and a per-cell action cap | harness | inconclusive, superseded | no |
| [E005](Lab/experiments/E005_prime_fidelity) | Faithful Prime host and a precise ARC interface | harness | 1 of 76 levels; harness pass, agent fail | harness base |
| [E006](Lab/experiments/E006_dedicated_tools) | Dedicated tools, planner, REPL world model | action policy | no verdict | replaced by one tool |
| [E007](Lab/experiments/E007_vllm_dual_model) | One vLLM layer for Qwen3.8-27B and Gemma-4-31B | serving | measured; superseded by SGLang | no |
| [E008](Lab/experiments/E008_perception_memory) | Perception after every move, agent-owned memory | perception, memory | no verdict | memory base |
| [E08](Lab/experiments/E08_transition_database) | Queryable transition database | memory | kept as a JSON log in the REPL | became `moves()` |
| [E018](Lab/experiments/E018_wrong_rulebook) | Per-game store of refuted rules | memory | no verdict | no |
| [E021](Lab/experiments/E021_versioned_goal) | Explicit, versioned goal hypothesis | memory | useful (owner), score not measured | no |
| [E022](Lab/experiments/E022_level_review) | Review of the whole level at every level-up | memory | plumbing pass, score not measured | curator at level-ups |
| [E039](Lab/experiments/E039_lessons_reconcile) | Correct the lessons graph against refuted rules | memory | no verdict | no |
| [E84](Lab/experiments/E84_quantisation) | Quantisation formats on the RTX Pro 6000 | serving | kept: NVFP4 | yes |
| [E105](Lab/experiments/E105_oracle_briefing) | Same model with and without a written briefing | diagnosis | briefing cleared the level in ~6 actions | motivated the briefing |
| [E106](Lab/experiments/E106_timeline_toon) | Timeline in TOON instead of JSON | memory | no verdict | no |
| [E107](Lab/experiments/E107_lora_sft_pipeline) | LoRA SFT pipeline on a Kaggle T4 | training | kept: pipeline passes | no (SFT played worse) |
| [E108](Lab/experiments/E108_lora_rl_pipeline) | LoRA GRPO pipeline beside SFT | training | kept: pipeline passes | no |
| [E109](Lab/experiments/E109_sglang_serving) | SGLang instead of vLLM (FP8) | serving | inconclusive, superseded by E112 | no |
| [E110](Lab/experiments/E110_fast_thinking_prompts) | Prompts that keep thinking short | prompts | no verdict | not traced |
| [E111](Lab/experiments/E111_priority_scheduler) | GPU time to the games most likely to score next | scheduling | no verdict | yes (`scheduler.py`) |
| [E112](Lab/experiments/E112_nvfp4_sglang_serving) | NVFP4 + MTP on SGLang | serving | kept: over 500 tok/s at 10 streams | yes |
| [E113](Lab/experiments/E113_engine_world_model) | Agent writes the game in `arcengine` | world model | parked, never started | no |
| [E114](Lab/experiments/E114_harness_self_evolution) | Harness self-evolution with a frozen model | harness | parked, never started | no |
| [E115](Lab/experiments/E115_perception_lab) | Perception lab: eight ways to read one frame | perception | kept: X8 fusion wins | yes |
| [E116](Lab/experiments/E116_x8_perception) | X8 perception in the agent, one `observe()` | perception | no verdict | yes (`perception.py`) |
| [E117](Lab/experiments/E117_act_to_verify) | Verify by acting, not by writing checks | verification | no verdict | yes, via E123 |
| [E118](Lab/experiments/E118_level_skills) | Skills written at every level-up | memory | no verdict | yes (curator) |
| [E119](Lab/experiments/E119_engine_rebuild) | Rebuild the game in `arcengine`, then plan | world model | not run | no |
| [E120](Lab/experiments/E120_glm) | GLM-4.6V as the agent model | model | not run | no |
| [E121](Lab/experiments/E121_sft_wire_trace) | SFT traces from the exact requests sent | training | no verdict | yes (`tracing`) |
| [E122](Lab/experiments/E122_guardrails) | Catalogue of the Duck's guardrails | harness | catalogue; ported 27 Oct | yes (`guardrails.py`) |
| [E123](Lab/experiments/E123_play_until_surprise) | `play()`: send a whole plan, stop at the first surprise | action policy | no verdict | yes |

</details>

---

## 🗂️ Repository

```
Sarbloh/                   the agent of the final submission  (harness/ is ours, rlm/ is Prime Agent's kernel, MIT)
Alignment/                 LoRA SFT + GRPO pipelines (built and tested; not used in the submission)
archive/                   superseded code: the 27 Oct agent copy and the retired SFT-authoring pipeline
Writing/                   the paper: LaTeX source, figures, data, and the scripts that rebuild them
kaggle/                    submission.ipynb (the final submission), wheel builders; archive/ holds retired launchers
eval/                      official RHAE scorer; games.lock.json pins the 25 public games (fetched, not shipped)
tests/                     CPU-only test suites (scripts, not pytest): uv run python tests/run_all.py
scripts/                   game download, Kaggle push/poll/download, local llama.cpp server, trace ingestion
Lab/                       the research record
  experiments/             one folder per experiment: hypothesis.md before code, verdict.md after
  history/                 run ledger and the full Kaggle submission history (kaggle_submissions.csv)
  planning/                roadmap, mistakes log, architecture decisions, early designs
  resources/               index of papers, repos and official rules used (third-party files not redistributed)
CLAUDE.md                  the operating spec the coding agents worked under, kept as it was used
```

<details>
<summary><b>What did not work</b></summary>

- **LoRA SFT on our own cleared levels.** Loss fell, play got worse: the model memorised coordinate paths.
- **Replacing old code with comment stubs.** The model copied the stub instead of writing code, and cleared 0 levels.
- **Sending only frame deltas.** Effects far from the changed cells disappeared, so the model looped.
- **Separate tools for code and moves.** Merging them into `await play()` raised the hidden score from 5.14 to 5.65.

More in the paper's appendix, [`Lab/planning/MISTAKES.md`](Lab/planning/MISTAKES.md) and
[`Lab/history/LEDGER.md`](Lab/history/LEDGER.md).
</details>

---

## 📌 Citation

If you use SARBLOH, please cite the paper:

```bibtex
@misc{banwait2026transformingintegergridsspatial,
      title={Transforming Integer Grids to Spatial Intuition: Perception, Not Planning, Governs ARC-AGI-3},
      author={Harsidak Singh Banwait},
      year={2026},
      eprint={2611.06793},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2611.06793},
}
```

<details>
<summary><b>Agent dataset and Kaggle writeup</b></summary>

```bibtex
@misc{harsidak_singh_banwait_2026,
	title={SarblohAgent},
	url={https://www.kaggle.com/dsv/21700961},
	DOI={10.34740/KAGGLE/DSV/21700961},
	publisher={Kaggle},
	author={Harsidak Singh Banwait},
	year={2026}
}
```

Harsidak Singh Banwait. *Transforming Integer Grids to Spatial Intuition.*
https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/transforming-integer-grids-to-spatial-intuition.
2026. Kaggle.
</details>

---

## 🌻 Acknowledgements

The [ARC Prize Foundation](https://arcprize.org) for ARC-AGI-3. [Prime Intellect](https://github.com/PrimeIntellect-ai/prime-agent)
for Prime Agent, whose kernel and host loop this harness started from. Tufa Labs for the Duck harness, the
Milestone #1 winner and our baseline throughout.

## 📜 Licence

MIT-0: see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). `Sarbloh/rlm/` is vendored from Prime Agent and keeps its MIT
licence. The public ARC-AGI-3 games belong to the ARC Prize Foundation and are not in this repository:
`scripts/fetch_games.py` downloads the pinned versions. Model weights and third-party repositories are not redistributed.

## 📫 Contact

Harsidak Singh Banwait: [harsidaksinghbanwait.com](https://harsidaksinghbanwait.com) · open an
[issue](https://github.com/Harsidak/SARBLOH/issues) for questions about the code.
