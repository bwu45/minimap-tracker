<div align="center">

# Minimap Tracker

**Jungle pathing analytics for professional League of Legends, built from broadcast video with computer vision.**

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/status-in%20development-orange)

[Overview](#overview) •
[Architecture](#architecture) •
[Getting started](#getting-started) •
[Workflow](#development-workflow) •
[Evaluation](#evaluation) •
[Roadmap](#roadmap) •
[Limitations](#limitations)

</div>

---

> [!NOTE]
> This project is in active development. Sections marked _planned_ describe the intended design and will be replaced with real usage and measured results as each milestone ships. Progress is tracked in [issues](../../issues) and [milestones](../../milestones).

## Overview

Minimap Tracker reconstructs where each jungler moves during the first 3:30 of a professional League of Legends game, using nothing but the recorded broadcast. It finds champion icons on the in-game minimap, links the detections into tracks over time, and renders **pathing lines** and **positional heatmaps**.

Most of the training data is **synthetic**. A generator composites official champion icons onto real minimap backgrounds and writes bounding-box labels automatically, which removes the need to hand-annotate thousands of frames. A held-out set of hand-labeled broadcast frames measures how well the synthetic training transfers to real footage.

### Planned features

| Capability | Description |
|---|---|
| Minimap extraction | Crops and normalizes the minimap from broadcast VODs using per-broadcast layout configs |
| Synthetic data generation | Procedurally builds labeled YOLO datasets from Data Dragon icons and real minimap backgrounds |
| Icon detection | Small-object detector fine-tuned from a YOLO nano model, trained on a single consumer GPU |
| Temporal tracking | One track per champion, with motion gating, gap handling and smoothing |
| Visualization | Pathing overlays, per-champion heatmaps and animated path playback |
| Evaluation | Synthetic and real mAP reported side by side, so the sim-to-real gap stays visible |

## Problem statement

Early jungle pathing is among the most scouted parts of pro play, but nobody publishes positional data for broadcast games. The minimap carries that information, yet pulling it out reliably is a hard small-object detection problem:

- **Scale.** Icons are roughly 15–25 px across on a 1080p broadcast.
- **Occlusion.** Icons overlap in skirmishes and get covered by pings, wards, minions and the camera box.
- **Domain shift.** Broadcast compression, overlays and differences between leagues set real frames apart from clean synthetic renders.
- **Partial observability.** Fog of war means a missing detection is often correct, not a model failure.

## Architecture

```mermaid
flowchart LR
    A[Broadcast VOD] --> B[Minimap extraction]
    B --> C[Background pool]
    D[Data Dragon icons] --> E[Synthetic generator]
    C --> E
    E --> F[(YOLO dataset)]
    F --> G[Detector training]
    B --> H[Real test set<br/>hand-labeled]
    G --> I[Evaluation]
    H --> I
    B --> J[Inference]
    G --> J
    J --> K[Tracking and smoothing]
    K --> L[Pathing lines<br/>Heatmaps<br/>Playback GIF]
```

| Stage | Responsibility | Key design decision |
|---|---|---|
| Extraction | Frame sampling, minimap crop, resize to a fixed square input | Crop rectangles live in config, never in code, so new broadcast layouts don't need code changes |
| Generation | Icon masking, team-colored rings, placement, augmentation, label writing | Seeded and reproducible. Each realism feature can be switched on or off for ablation |
| Detection | YOLO nano fine-tuned at minimap resolution | Nano model chosen for fast iteration on one GPU |
| Tracking | Pick one detection per class per frame, gate implausible motion, smooth | Each champion appears exactly once per game, so general multi-object trackers aren't needed |
| Output | Overlays, heatmaps, CSV export | Coordinates stored in game time and normalized minimap space |

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Deep learning | PyTorch (CUDA), Ultralytics YOLO |
| Vision and image processing | OpenCV, NumPy |
| Data acquisition | yt-dlp, Riot Data Dragon |
| Annotation | Label Studio or CVAT, YOLO format |
| Hardware | NVIDIA RTX 4070 Super, Windows 11 |

## Repository structure

_Planned. This will be updated as the codebase takes shape._

```
minimap-tracker/
├── configs/          # Champion class list, broadcast layout definitions
├── src/              # Python package: extraction, generation, training, tracking, visualization
├── tests/            # Unit tests
├── docs/             # Design notes, experiment logs, figures
└── data/             # Local only, not committed (VODs, frames, datasets)
```

## Getting started

### Prerequisites

- Windows 10/11 or Linux
- Python 3.12
- An NVIDIA GPU with a recent driver (development uses an RTX 4070 Super)
- [ffmpeg](https://ffmpeg.org/) and [Deno](https://deno.com/), which yt-dlp uses for YouTube downloads

### Installation

Windows (PowerShell). On Linux or macOS, activate with `source .venv/bin/activate` and use `python3.12` instead of `py -3.12`.

```powershell
git clone https://github.com/bwu45/minimap-tracker.git
cd minimap-tracker
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 1. PyTorch with CUDA first. Check the index URL against https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132

# 2. Everything else
pip install -r requirements.txt
```

> [!IMPORTANT]
> Install PyTorch **before** `requirements.txt`. If you don't, Ultralytics pulls in the CPU-only build of torch and training silently runs on the CPU.

### Verify

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
yolo checks
```

Expected output: a `+cu` torch version, `True`, and your GPU name. For an end-to-end check on the GPU, run a 3-epoch smoke test:

```powershell
yolo train model=yolo26n.pt data=coco8.yaml epochs=3 imgsz=640 device=0
```

Reference environment: Windows 11, Python 3.12.10, PyTorch 2.15.0+cu132, Ultralytics 8.4.236, RTX 4070 Super (12 GB).

### Usage

_Planned. The end-to-end workflow will run in this order:_

1. **Acquire** broadcast VODs from a single league and season.
2. **Extract** minimap crops over the time window you want.
3. **Download** champion icons for the configured class list.
4. **Generate** a synthetic training dataset.
5. **Train** the detector.
6. **Evaluate** on the hand-labeled real test set.
7. **Track and visualize** a full game's early jungle phase.

## Development workflow

`main` is protected and always works. Every change gets there through a pull request from a short-lived feature branch, and **every pull request maps to one issue**.

### Branches

```
<type>/<issue-number>-<short-description>
```

| Type | Use for | Example |
|---|---|---|
| `feat` | New functionality | `feat/4-minimap-cropper` |
| `fix` | Bug fixes | `fix/21-label-normalization` |
| `exp` | Model or generator experiments | `exp/12-occlusion-augmentation` |
| `test` | Tests only | `test/7-generator-label-bounds` |
| `docs` | Documentation only | `docs/16-results-writeup` |
| `chore` | Tooling, CI, dependencies | `chore/17-ci-pipeline` |

Every issue lists its branch name.

### Commits

Commits follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <imperative summary, 72 chars max>
```

Examples: `feat(crop): scale minimap rect to frame resolution`, `fix(synth): clamp boxes to image bounds`, `test(synth): check labels are normalized`. Keep each commit to one logical change.

### Pull requests

1. Branch from an up-to-date `main`.
2. Push early and open a **draft** PR so CI runs on every push.
3. Put `Closes #<issue>` in the PR description so merging closes the issue and moves the card on the board.
4. Mark it ready when it meets the Definition of Done, then request review.
5. **Squash merge**, so `main` gets one commit per PR, and delete the branch.

For `exp/*` PRs, also say what you changed, what you expected, and the real-test-set mAP before and after, even when the result is negative.

### Definition of Done

- [ ] Meets every checkbox in the issue
- [ ] CI passes (lint and tests)
- [ ] New logic has unit tests, apart from thin CLI wrappers
- [ ] Nothing large or regenerable is committed (VODs, frames, datasets, weights)
- [ ] README updated if usage or results changed

### Code quality

| Tool | Purpose |
|---|---|
| [ruff](https://docs.astral.sh/ruff/) | Linting and formatting |
| [pytest](https://docs.pytest.org/) | Unit tests |
| GitHub Actions | Runs lint and tests on every push and pull request |

_Planned. These are set up in [#17](../../issues/17)._

## Data

| Dataset | Source | Purpose | Committed |
|---|---|---|---|
| Broadcast VODs | Public pro-play broadcasts | Backgrounds, inference and the real test set | No |
| Champion icons | [Riot Data Dragon](https://developer.riotgames.com/docs/lol#data-dragon) | Synthetic generation | No (downloaded by script) |
| Synthetic dataset | Generated | Training and synthetic validation | No (reproducible from seed) |
| Real test set | Hand-labeled broadcast frames (~200) | Final evaluation only, never trained on | Labels only |

**Initial class set:** 10 junglers that are frequently picked in pro play. The class list lives in config and is fixed once training begins.

## Evaluation

All models are reported on **both** the synthetic validation split and the real hand-labeled test set. The real test set is the headline metric.

| Version | Change | Synthetic mAP50 | Real mAP50 | Real mAP50-95 |
|---|---|---|---|---|
| v1 | Baseline generator | — | — | — |

_Results will be added as experiments are run. Each row is one controlled change to the generator or training setup._

## Results

_Pathing overlays, heatmaps and an animated playback will appear here once tracking is complete._

## Roadmap

| Milestone | Scope | Issues | Target |
|---|---|---|---|
| [Week 1: Data](../../milestone/1) | Environment, VOD acquisition, minimap extraction, icons, synthetic generator v1, label checking | [#1](../../issues/1)–[#8](../../issues/8), [#17](../../issues/17) | Dec 20, 2026 |
| [Week 2: Model](../../milestone/2) | Baseline training, real test set, sim-to-real analysis, generator v2 | [#9](../../issues/9)–[#12](../../issues/12) | Dec 27, 2026 |
| [Week 3: Tracking and output](../../milestone/3) | Inference, tracking, visualization, write-up | [#13](../../issues/13)–[#16](../../issues/16) | Jan 3, 2027 |

### Future work

- Support for multiple broadcast layouts and leagues
- Expanding the class set beyond 10 champions
- Full-game tracking for all 10 players
- Real-time inference on edge hardware (NVIDIA Jetson)

## Limitations

- **Single broadcast layout.** Other leagues or seasons need a new layout config and may need retraining.
- **Fixed class set.** Champions outside the configured list aren't detected and may cause false positives.
- **Early game only.** Scoped to game time 0:00–3:30.
- **Fog of war.** Enemy positions are only known while they're visible on the broadcast minimap.

### Lessons learned

_This section will document approaches that failed and why. Negative results are kept on purpose._

## Responsible use

This project analyzes **recorded broadcast video only**. It does not read, modify or interact with the League of Legends game client in any way, and it is not meant for live in-game assistance. Any such use would violate Riot Games' Terms of Service.

## Acknowledgements

- [Riot Games Data Dragon](https://developer.riotgames.com/docs/lol#data-dragon) for champion assets
- [Ultralytics](https://github.com/ultralytics/ultralytics) for the YOLO training framework

## Legal

Minimap Tracker isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games and all associated properties are trademarks or registered trademarks of Riot Games, Inc.

Broadcast footage belongs to its respective rights holders and is not redistributed in this repository.
