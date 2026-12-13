# SARBLOH ledger

Append-only. Newest first. One row per **scored** run. Every row cites its split; a number without a split is
not a result.

## Hidden-set record (complete)

The rows of this ledger stop on 2026-10-02. From then on, runs were tracked in the Kaggle notebook versions and the
experiment folders instead, and were not logged here. The hidden-set record below is complete:
[`kaggle_submissions.csv`](kaggle_submissions.csv) holds all 33 submissions, read from the Kaggle API on 2026-12-13.
The private score is the final, uncontaminated number.

| Date (UTC) | Public | Private | Last code change before it (git, IST) |
| --- | --- | --- | --- |
| 2026-10-29 | 17.07 | **24.50** | final submission; 7129e68 (10-28): geometry tools |
| 2026-10-28 | 16.30 | 20.39 | 71aec9b (10-28): stuck review, curator upgrade, more guardrails |
| 2026-10-27 | 7.93 | 8.55 | b8cf366 (10-27): Duck guardrails |
| 2026-10-26 | 16.53 | 14.02 | the run the paper analyses |
| 2026-10-23 to 10-25 | error | error | 3 Kaggle "system error" failures |
| 2026-10-22 | 1.96 | 0.95 | |
| 2026-10-21 | 10.98 | 9.87 | |
| 2026-10-16 | 2.97 | 5.78 | |
| 2026-10-15 | 0.35 | 0.08 | |
| 2026-10-11 | 6.06 | 4.39 | |
| 2026-10-08 | 5.65 | 6.15 | 61d5584 (10-07): Python and act tools merged into one |
| 2026-10-05 | 5.14 | 4.52 | 5199c64 (10-04): Qwen3.8-Flash-Next profile on SGLang |
| 2026-09-28 to 10-03 | 0.00 to 0.27 | 0.00 to 0.95 | Prime Agent port |
| 2026-07-06 to 08-15 | 0.00 to 0.31 | 0.00 to 0.29 | pre-reorganisation agents (unattributed) |

## Scored runs, 2026-09-21 to 2026-10-02

| Date | Exp | Hypothesis (one line) | Split | RHAE | Delta | Seeds | Git SHA | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-10-02 | E112 ls20 | Qwen3.8-27B NVFP4 + MTP5 on SGLang plays ls20 (serving check, E008 agent) | public smoke, 1 game (ls20) | 0.0357 (1/7 lv; L1 15 vs human 22 actions) | n/a (E109 SGLang FP8 got 1 action in 16 min; no prior ls20-only E008 run) | 1 | 4d356a4 dirty (embedded) | Serving pass: 0 freezes, 151 tok/s/stream in-game, 101 turns/60 min. Agent: L2 unsolved after 107 actions, ended on wall clock |
| 2026-09-28 | E005 10-game | Faithful Prime port plays 10 public games (Gemma-4-31B NVFP4) | public, 10 games | 0.0015 (1/76 lv) | +0.001 vs E003 (different games) | 1 | UNCONFIRMED | Harness pass; agent fail: brute-force loops, 350 resets, no goal found. See E005/autopsy_10game.md |
| 2026-09-28 | E003 v2 | Prime harness runs on Kaggle with Gemma-4-31B NVFP4 | public smoke, 6 games | 0.0005 (1/40 lv) | — | 1 | a26b167 | Plumbing pass; agent fail. 0 compactions, 0 spawns, 0 harness writes: ran as bare Gemma+REPL |
| 2026-09-21 | — | Repository reorganised under SARBLOH. No score. | — | — | — | — | — | — |

---

## Pre-ledger period

Results from before 2026-09-21 live in `legacy_scores/` and are **not attributable**: fourteen result files
(`battle2`, `champion`, `memo`, `llmagent_*`) with no mapping to the config or hypothesis that produced them.
They are preserved as evidence that work happened, not as evidence of what worked. Nothing in them may be cited
as a baseline until it is reproduced under the protocol.
