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

_Planned. Exact commands will be added with `requirements.txt`._

1. Clone the repository and create a virtual environment.
2. Install PyTorch with CUDA support using the official [selector](https://pytorch.org/get-started/locally/). Do this **before** the other dependencies, so pip doesn't install the CPU-only build.
3. Install the remaining dependencies from `requirements.txt`.
4. Check GPU access:

   ```bash
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

### Usage

_Planned. The end-to-end workflow will run in this order:_

1. **Acquire** broadcast VODs from a single league and season.
2. **Extract** minimap crops over the time window you want.
3. **Download** champion icons for the configured class list.
4. **Generate** a synthetic training dataset.
5. **Train** the detector.
6. **Evaluate** on the hand-labeled real test set.
7. **Track and visualize** a full game's early jungle phase.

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
| [Week 1: Data](../../milestone/1) | Environment, VOD acquisition, minimap extraction, icons, synthetic generator v1, label checking | [#1](../../issues/1)–[#8](../../issues/8) | Dec 20, 2026 |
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
