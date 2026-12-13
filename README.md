# minimap-tracker

Track where the junglers go in League of Legends pro games by detecting champion icons on the **minimap** of recorded broadcasts (VODs). The output is pathing lines and heatmaps for the first 3:30 of each game, which covers the full first clear.

The detector is a YOLO model trained mostly on **synthetic data**. A generator pastes official champion icons onto real minimap backgrounds and writes the labels automatically, so I don't have to hand-label thousands of frames. A small hand-labeled set of real frames measures how well that actually transfers.

> **Status:** Week 1 of 3, nothing built yet. Progress is tracked in [issues](../../issues) and [milestones](../../milestones).

## Why this is harder than it sounds

- Minimap icons are tiny, at roughly 15–25 px on a 1080p broadcast.
- Icons overlap in fights, and pings, wards, minions and camera boxes cover them.
- Each broadcast puts the minimap in a different place and at a different size.
- A model trained on clean synthetic images can score 0.95 mAP on synthetic data and fall apart on real frames. Closing that **sim-to-real gap** is most of the project.

## Pipeline

```
pro VOD (yt-dlp)
   └─► crop minimap from each frame (fixed rect per broadcast, resized to a fixed square)
          ├─► clean backgrounds ─┐
Data Dragon champion icons ──────┴─► synthetic generator ─► YOLO dataset ─► train (RTX 4070 Super)
                                                                                 │
hand-labeled real frames ───────────────────────────────────► evaluate ◄─────────┘
                                                                  │
                         detections per frame ─► tracking + smoothing ─► pathing lines, heatmaps
```

## Scope

- **Champions:** 10 common pro junglers to start. Not all 170.
- **Footage:** a single league and broadcast layout (for example LCK at 1080p), so the minimap position stays the same.
- **Time window:** game time 0:00–3:30.
- **Out of scope:** anything that touches the live game client. This project only reads recorded broadcast video. Live in-game assistance breaks Riot's terms of service and would get flagged by Vanguard.

## Roadmap

| Week | Milestone | Goal |
|---|---|---|
| 1 | [Week 1: Data](../../milestone/1) | Get VODs, crop minimaps, download icons, and get the synthetic generator writing valid YOLO labels |
| 2 | [Week 2: Model](../../milestone/2) | Train a baseline, hand-label a real test set, measure the sim-to-real gap and shrink it |
| 3 | [Week 3: Tracking and output](../../milestone/3) | Track junglers across frames, then draw pathing lines and heatmaps and write up the results |

Each issue lists its goal, what "done" means, and hints. Work through them in order, starting with [#1](../../issues/1). Week 1 is [#1](../../issues/1)–[#8](../../issues/8), Week 2 is [#9](../../issues/9)–[#12](../../issues/12) and Week 3 is [#13](../../issues/13)–[#16](../../issues/16).

## Setup (Windows)

1. Python 3.12 and a virtual environment at `.venv`.
2. Install PyTorch with CUDA **first**, using the command from the selector on [pytorch.org](https://pytorch.org/get-started/locally/). Then install `ultralytics`, `opencv-python`, `numpy`, `pyyaml`, `requests` and `yt-dlp`.
3. Check that the GPU shows up: `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`.
4. Install `ffmpeg` and Deno, which yt-dlp needs for YouTube.

_TODO (me): replace this section with the exact commands once the repo has a `requirements.txt`._

## Results

_Nothing yet._ When there are results, this section will have:

- A GIF of tracked jungle paths overlaid on the minimap
- A table comparing mAP50 on synthetic validation data with mAP50 on the real hand-labeled test set, for each generator version
- Heatmaps for each jungler

## What didn't work

_To be filled in honestly as I go. This section matters more than the results table._

## Acknowledgements

- Champion icons come from [Data Dragon](https://developer.riotgames.com/docs/lol#data-dragon). This project isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing League of Legends. League of Legends and Riot Games are trademarks or registered trademarks of Riot Games, Inc.
- The detector uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics).
- VODs aren't redistributed in this repo.
