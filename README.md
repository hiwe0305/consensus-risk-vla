# When Does Consensus Predict Success?<br><sub>Benefits and Limits of Test-Time Selection in Flow-Matching Robot Policies</sub>

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Benchmarks](https://img.shields.io/badge/benchmarks-VLABench%20%7C%20LIBERO--10%20%7C%20LIBERO--PRO%20%7C%20RoboCasa365-orange.svg)
![Policies](https://img.shields.io/badge/policies-%CF%800.5%20%7C%20%CF%800%20%7C%20GR00T%20N1.7-purple.svg)

<p align="center"><img src="assets/fig1_overview.png" width="860" alt="Overview: N flow-matching samples per observation; the spread sets an adaptive horizon (b) or selects the chunk to run (c)"></p>

A flow-matching vision-language-action (VLA) policy turns different Gaussian noises into different action chunks for
the same observation. This repository asks what that spread is good for at test time:

- **Shortening the executed horizon** from the spread (adaptive action chunking: AAC, DUAC) never beat the best fixed
  horizon in any evaluated configuration.
- **Selecting which chunk to execute** by consensus, the pose medoid of N = 20 samples (minimum Bayes risk decoding
  under end-effector pose distance), raises VLABench π0.5 success from **24.3% to 36.6%**.
- **Consensus risk predicts success.** On VLABench, held-out risk is linearly related to success and predicted six
  pre-registered arms within 1.3 points. The article maps where this prediction stops holding.

## Contents

- [Results](#results)
- [Installation](#installation)
- [Checkpoints and data](#checkpoints-and-data)
- [Reproducing the article's numbers](#reproducing-the-articles-numbers)
- [Running new episodes](#running-new-episodes)
- [Repository structure](#repository-structure)
- [Citation](#citation) · [License](#license) · [Acknowledgements](#acknowledgements)

## Results

<p align="center"><img src="assets/fig3_rq1_forest.png" width="720" alt="Paired differences in success: adaptive horizon vs. best fixed horizon (a) and 20-sample medoid vs. single sample (b)"></p>

| Benchmark | Policy | Single sample | Pose medoid, N = 20 | Paired difference, points [95% CI] | Episodes |
|---|---|---|---|---|---|
| VLABench, 10 tasks × 5 tracks | π0.5 | 24.3% | **36.6%** | **+12.3** [+10.3, +14.4] | 2460 |
| VLABench, 10 tasks × 5 tracks | π0 | 32.4% | **36.0%** | **+3.6** [+1.6, +5.4] | 2460 |
| LIBERO-10 | π0.5 | 93.4% | 95.8% | +2.4 [−0.0, +4.8] | 500 |

Comparisons are paired by episode (all arms share seeds and initial states), with a bootstrap stratified by track or
suite × task and an exact McNemar test. The full tables, with Holm-corrected p-values, are in
[results/paper_tables.md](results/paper_tables.md).

<p align="center"><img src="assets/fig2_benchmarks.png" width="860" alt="The three benchmarks and their sample fans"></p>

## Installation

```bash
git clone https://github.com/hiwe0305/consensus-risk-vla.git aac-duac && cd aac-duac
```

What you install depends on what you want to do:

| Goal | Needs | Command |
|---|---|---|
| Recompute every number of the article from the included results | Python ≥ 3.10, CPU only | `pip install -r requirements.txt` |
| Run new episodes on a benchmark | Linux, NVIDIA GPU with EGL, `git`, `curl`, `unzip`, `python3` | `bash tools/setup/setup.sh <component>` |

`tools/setup/setup.sh` installs everything inside the repository (all of it git-ignored), at the commits, package
versions and checkpoint revisions that produced the article's runs:

| Component | Installs | Download |
|---|---|---|
| `vlabench` | openpi and VLABench virtualenvs, π0.5 and π0 VLABench checkpoints, VLABench assets | ~30 GB |
| `libero` | LIBERO virtualenv, π0.5 and π0 LIBERO checkpoints | ~25 GB |
| `liberopro` | LIBERO-PRO with the `libero_10_object` and `libero_10_env` perturbations (after `libero`) | code only |
| `robocasa` | RoboCasa365 and LeRobot virtualenv, π0.5 RoboCasa checkpoint, RoboCasa assets | ~20 GB |
| `groot` | GR00T N1.7 virtualenv, base model and LIBERO-10 policy | ~20 GB |

```bash
bash tools/setup/setup.sh check              # what is installed; changes nothing
DRY_RUN=1 bash tools/setup/setup.sh all      # print every command without running it
bash tools/setup/setup.sh vlabench           # or: libero liberopro robocasa groot all
```

The script can be re-run safely: finished steps are skipped. One π0.5 policy server uses about 9 GB of GPU memory.

## Checkpoints and data

`setup.sh` downloads all of the following. The table is for downloading by hand or checking a mirror.

| Item | Source | Revision | Size | Installed at |
|---|---|---|---|---|
| π0.5 VLABench | [VLABench/pi05-primitive-10task](https://huggingface.co/VLABench/pi05-primitive-10task) | `f658a8b` | 12.4 GB | `checkpoints/vlabench/pi05-primitive-10task` |
| π0 VLABench | [VLABench/pi0-primitive-10task](https://huggingface.co/VLABench/pi0-primitive-10task) | `1ad7375` | 12.0 GB | `checkpoints/vlabench/pi0-primitive-10task` |
| π0.5 LIBERO | `gs://openpi-assets/checkpoints/pi05_libero` ([openpi](https://github.com/Physical-Intelligence/openpi)) | — | 12.4 GB | `checkpoints/openpi/openpi-assets/checkpoints/pi05_libero` |
| π0 LIBERO | `gs://openpi-assets/checkpoints/pi0_libero` | — | 12.0 GB | `checkpoints/openpi/openpi-assets/checkpoints/pi0_libero` |
| PaliGemma tokenizer | [paligemma_tokenizer.model](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model) | — | — | `checkpoints/openpi/big_vision/` |
| π0.5 RoboCasa | [lerobot/pi05_robocasa](https://huggingface.co/lerobot/pi05_robocasa) | `3206f64` | 9.4 GB | `checkpoints/lerobot/pi05_robocasa` |
| GR00T N1.7 LIBERO-10 | [nvidia/gr00t17-lerobot-libero_10-640](https://huggingface.co/nvidia/gr00t17-lerobot-libero_10-640) | `5ee08ab` | 12.6 GB | `checkpoints/groot/gr00t17-lerobot-libero_10-640` |
| GR00T N1.7 base | [nvidia/GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B) | `373d34e` | 6.9 GB | `checkpoints/groot/GR00T-N1.7-3B` |
| GR00T processor files | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) (9 configuration files) | `8964489` | — | `checkpoints/groot/cosmos_reason2_processor` |
| VLABench assets | Google Drive: [obj.zip](https://drive.google.com/file/d/1ldEMZua2OzXHJTYTCP0IGVU1aFYBCMu-), [scenes.zip](https://drive.google.com/file/d/1KdReRkibJClBHHD32jz_wTkaBzhEJ9Kw) | — | 5.6 GB | `external/VLABench/VLABench/assets/` |
| RoboCasa365 assets | 6 archives from `utexas.box.com` (URLs in `tools/setup/setup.sh`) | — | ~11 GB | `external/robocasa365/robocasa/models/assets/` |
| LIBERO-10, LIBERO-PRO tasks | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) | pinned commits | — | `external/LIBERO`, `external/LIBERO-PRO` |

Every policy is evaluated as released: nothing is trained or fine-tuned, and no demonstration data is needed.

**Included results.** `results/` holds every per-episode result of the article: one directory per benchmark, track (or
suite), arm and task, each with `episodes.csv` (one row per episode: seed, success, progress, steps, error),
`decisions.csv` (one row per decision: chosen sample, horizon, timings), `args.json`, `run_info.json` (software
versions and code commit) and `summary.json`.

**Not included.** The stored action samples read by the offline probes (risk estimates, state banks, branched
rollouts) take several hundred GB. Their outputs are included as JSON next to the per-episode results, and the raw
samples are available from the authors on request.

## Reproducing the article's numbers

These steps need only `requirements.txt` and the included `results/`, and run on a CPU.

```bash
python -m pytest tests                     # selectors and analyses
python analysis/paper_tables.py            # paired comparisons of the main tables -> results/paper_tables.md
python analysis/build_readme.py --check    # every registered comparison, recomputed from the CSVs
python analysis/registry_en.py             # experiment registry in English -> results/registry_en.md
```

Every confirmatory experiment was registered in `results/experiments.json` (question, design, arms, predictions,
pass criteria) before it ran. `results/registry_audit.md` checks each entry against the code commit recorded by its
runs. Each script in `analysis/` names its inputs, registry entry and output in its docstring:

| Article | Script (`analysis/`) | Output |
|---|---|---|
| Adaptive horizon vs. selection (Sec. 4.1, Fig. 2) | `paper_tables.py`, `build_readme.py` | `results/paper_tables.md` |
| Held-out risk, risk–success relation, prospective tests (Sec. 4.2, Fig. 3, Table 2) | `medoid_risk.py` | `results/vlabench/cluster/medoid_risk.json` |
| High risk (Sec. 4.3a, Fig. 4a) | `rank_risk.py`, `keystone_probe.py`, `m3_k3.py` | `results/vlabench/cluster/` |
| Equal risk, different geometry (Sec. 4.3b, Fig. 4b) | `keystone_probe.py`, `keystone_risk.py`, `residual_intervals.py`, `equal_risk_tasks.py` | `results/vlabench/cluster/` |
| Long delta chunks, AmpMedoid (Sec. 4.3c, Fig. 5) | `ampmedoid_offline.py`, `path_threshold.py`, `shrinkage_check.py` | `results/robocasa/cluster/`, `results/shrinkage_check.json` |
| Slopes across policies and benchmarks (Sec. 4.3d, Fig. 4c) | `pi0_risk.py`, `pi0_law.py`, `libero_risk.py`, `robocasa_risk.py`, `slope_predictor.py` | `*_risk.json`, `results/slope_predictor.json` |
| Branched rollouts, verifier headroom (Sec. 4.4, Fig. 6) | `q_branch.py`, `branch_subsets.py` | `results/q_branch.json`, `results/branch_subsets.json` |
| Robustness of the relation (Online Resource 1) | `law_robustness.py`, `law_family_holdout.py`, `risk_estimator_check.py`, `metric_sensitivity.py`, `prediction_baselines.py`, `task_holdout.py` | `results/vlabench/cluster/` |
| Failure taxonomy (Online Resource 1) | `failure_taxonomy.py` | `results/vlabench/cluster/failure_taxonomy.json` |
| Path contraction, Proposition 3 (Online Resource 1) | `shrinkage_condition.py`, `directionality_index.py` | `results/shrinkage_condition.json`, `results/directionality_index.json` |
| Registry audit (Online Resource 1, S5) | `registry_audit.py` | `results/registry_audit.{md,json}` |

> [!WARNING]
> The offline probes (`medoid_risk.py`, `keystone_probe.py`, `q_branch.py` and the other scripts that read stored action
> samples) cannot be re-run from `results/` alone; their outputs are included. Do not run `analysis/m3_k3.py` without
> the samples: it would overwrite its included output with empty risks. `registry_audit.py` needs the original git
> history, which is available from the authors on request; its output is included.

The selector `flowbased_aac/flowbased_aac/ccs.py` and several analysis scripts are registered with their SHA-1 in
`results/experiments.json`. Analyses that depend on them check the hash and refuse to run if a file was edited. These
files are excluded from formatting in `ruff.toml`.

## Running new episodes

All commands run from the repository root after `setup.sh`. New results go to `outputs/` (git-ignored). Re-running a
command resumes it: finished episodes are skipped. Arms are named `<selector>_h<horizon>`: `medoid_h8` executes the
first 8 actions of the pose medoid of 20 samples, `sample0_h8` those of the first sample (the single-sample control).

**VLABench** (π0.5; add `VLA_MODEL=pi0` for π0). Five tracks × 10 tasks × 50 episodes per arm:

```bash
# quick check: 2 episodes of one task
N=2 TRACKS=T1 TASKS=select_fruit ARMS="sample0_h8 medoid_h8" \
  OUT=outputs/vlabench/smoke DEST=outputs/vlabench/smoke_results bash tools/run_vlabench_full.sh

# the medoid comparison of the article
ARMS="sample0_h8 medoid_h8" OUT=outputs/vlabench/rerun DEST=results/vlabench/rerun bash tools/run_vlabench_full.sh
# adaptive horizon (default arms: vanilla fixed_8 fixed_10 duac aac)
OUT=outputs/vlabench/rerun DEST=results/vlabench/rerun bash tools/run_vlabench_full.sh
```

Always set `DEST` to a new directory: the script copies the CSV and JSON files there at the end, and its default
(`results/vlabench/full`) holds the article's exploratory runs.

**LIBERO-10 and LIBERO-PRO** (π0.5 by default):

```bash
source adaptive_action_chunking/server141.env       # PYTHONPATH, LIBERO configuration and caches inside the repository

# LIBERO-PRO, object and environment perturbations
TRACK_A_OUT=outputs/libero_pro python3 tools/schedule_track_a.py --stage select \
  --suites libero_10_object,libero_10_env --arms medoid_h8,sample0_h8
# clean LIBERO-10
LIBERO_EVAL=eval-libero TRACK_A_OUT=outputs/libero10 python3 tools/schedule_track_a.py --stage select \
  --suites libero_10 --arms medoid_h8,sample0_h8
```

For π0, add `LIBERO_POLICY_CONFIG=pi0_libero LIBERO_POLICY_CKPT=checkpoints/openpi/openpi-assets/checkpoints/pi0_libero`.
For GR00T N1.7, add `LIBERO_POLICY=groot GROOT_CKPT=checkpoints/groot/gr00t17-lerobot-libero_10-640`. The adaptive
horizon arms run with `--stage all`.

**RoboCasa365** (π0.5). Five composite tasks × 50 trials, horizon 50:

```bash
mkdir -p outputs/robocasa
for t in KettleBoiling LoadDishwasher PreSoakPan ScrubCuttingBoard StackBowlsCabinet; do
  for arm in sample0 medoid ampmedoid; do
    echo "--tasks $t --trials 50 --port {PORT} --obj-registries objaverse,lightwheel,aigen --select $arm --fixed-horizon 50 --state-bank --output-dir outputs/robocasa/${arm}_h50/$t"
  done
done > outputs/robocasa/jobs.txt
bash tools/run_robocasa_jobs.sh aac outputs/robocasa/jobs.txt outputs/robocasa/logs 1 4   # 1 server, 4 clients
```

RoboCasa clients render with Mesa software EGL by default; all arms of one comparison must use the same renderer.

## Repository structure

```text
flowbased_aac/            selectors, policy servers and evaluation clients
  flowbased_aac/ccs.py           pose medoid and its variants
  flowbased_aac/rank_select.py   rank-k selector and KeyStone-distance medoid
  flowbased_aac/{vlabench,robocasa,groot}/   per-benchmark servers and clients
adaptive_action_chunking/, src/  re-implementations of AAC and DUAC (adaptive horizon)
analysis/                 one script per analysis: every table, figure and number of the article
results/                  per-episode results, experiment registry and its audit
tools/                    setup (tools/setup/setup.sh) and job runners
tests/                    tests of the selectors and analyses
assets/                   figures of this README
```

After `setup.sh`, the repository also holds `external/` (upstream code at pinned commits), `.venv-*/` (one virtualenv
per environment), `checkpoints/`, `data/assets/` and `.cache/`.

## Citation

Citation details (arXiv preprint) will be added here once available.

## License

The code in this repository is released under the [MIT License](LICENSE).
`flowbased_aac/flowbased_aac/vlabench/openpi_config.py` reproduces parts of openpi and keeps their Apache License 2.0.
The upstream code, checkpoints and assets that `setup.sh` downloads keep their own licenses.

## Acknowledgements

This work builds on [openpi](https://github.com/Physical-Intelligence/openpi) (π0, π0.5),
[VLABench](https://github.com/OpenMOSS/VLABench), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO), [RoboCasa](https://github.com/robocasa/robocasa),
[LeRobot](https://github.com/huggingface/lerobot), [GR00T N1.7](https://huggingface.co/nvidia/GR00T-N1.7-3B) and the
[Adaptive Action Chunking](https://github.com/Adaptive-Action-Chunking/libero) code. We thank their authors for
releasing them.
