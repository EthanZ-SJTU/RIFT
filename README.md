# RIFT: Feed-Forward Visual–Acoustic 3-D Mapping for Underwater Robots

[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb)](https://ethanz-sjtu.github.io/RIFT/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<p align="center">
  <img src="assets/fig_method_overview.png" width="96%" alt="RIFT Architecture Overview">
</p>

[Watch the overview · 2:30](https://ethanz-sjtu.github.io/RIFT/#video-abstract) · [Pool replay · 18 s](https://ethanz-sjtu.github.io/RIFT/media/rift-pool.mp4?v=6) · [Explore the 3-D map](https://ethanz-sjtu.github.io/RIFT/#explorer) · [Compare seven methods](https://ethanz-sjtu.github.io/RIFT/compare.html) · [View results](https://ethanz-sjtu.github.io/RIFT/#results)

## Overview

RIFT takes its name from the gap between model predictions and sensor measurements. It combines monocular video and sparse acoustic ranges to reconstruct underwater scenes at metric scale. Three challenges arise when using a feed-forward geometry model underwater.

1. **Surface visibility.** Assigning finite depths to open water can introduce false surfaces.
2. **Camera motion.** Translation errors can misalign surfaces across views.
3. **Metric scale.** Monocular predictions lack an absolute scale, and a single acoustic beam can cover surfaces at different depths.

RIFT keeps the visual backbone frozen and uses three complementary estimators.

- **Measurability Gate (MG):** A lightweight 1.3M-parameter head reusing frozen DA3 intermediate tokens (Layers 15 & 23) to reject open water (`15.7 ms` median / `12.7 ms` gate benchmark, `4.3x` faster than standalone DINOv2-L).
- **Parallax Anchoring (PA+):** Training-free SIFT + bidirectional sub-pixel KLT + token-verified epipolar translation & `SE(3)` overlap fusion at fixed rotations.
- **Acoustic Set Calibration (ASC) + Bayes-VSP:** Set-valued 1st-percentile cone constraints from three single-beam sonars (`12°` cones) with depth-ramp intervals, silent-cone tie-breaking, and a closed-form self-calibrated visual scale prior for 0/1-beam dropout.

## Selected results

| Evaluation | Metric | Comparison | RIFT (ours) |
| --- | --- | --- | --- |
| 54 turbid simulation windows | F₁ at 5 cm ↑ | 9.95% (VGGT-Ω) | **57.20%** |
| 393 paired windows out of 434 attempts on six held-out trajectories | F₁ at 5 cm ↑ | 4.61% (DA3) | **39.92%** |
| Same paired windows | ATE ↓ | **1.31 cm** (DA3) | 1.61 cm |
| Pool video, seven segments and 128 windows | Mean scale discrepancy ↓ | 8.45% (visual prior) | **1.36%** (ASC) |

## Video and interactive replay

The [overview video](https://ethanz-sjtu.github.io/RIFT/#video-abstract) covers the method, simulation, experimental setup, pool trial and results. Select a chapter to start there, or [download the 1080p MP4](https://ethanz-sjtu.github.io/RIFT/media/rift-overview.mp4?v=6).

At [1:56 in the overview](https://ethanz-sjtu.github.io/RIFT/?t=116#video-abstract), the pool replay switches to six synchronized reconstructions. All panels use the same source frames, viewpoint, elevation colors and spatial scale. Each gold path is the estimate from the named method. The five baselines with the highest fixed-scale F-score in Table VI appear alongside RIFT. MapAnything remains available in the interactive view.

The [interactive replay](https://ethanz-sjtu.github.io/RIFT/#explorer) pairs the 3-D map with 540 onboard camera frames from seven pool segments. The clips play at 30 fps for 18 seconds. Drag the timeline or select S1–S7 to explore the camera path. White dots mark segment starts, and the source clock follows the original recording. These are offline reconstructions played at the original video speed.

The displayed RIFT variant uses the jointly trained gate, PA+, acoustic set calibration and multiview pruning. The three ranges come from the registered pool model. Image matches and depth in boundary views give rigid transforms that place all segments in a shared view. The same transforms apply to the six comparison methods. Quantitative evaluation uses the [individually registered segments](https://ethanz-sjtu.github.io/RIFT/compare.html).

## Repository Structure

```text
RIFT/
├── rift/
│   ├── measurability_gate.py   # 1.3M MG write head reusing frozen DA3 tokens
│   ├── writehead.py            # Training-free veiling-light deviation baseline
│   ├── pa_plus.py              # MG-gated SIFT + KLT + token-verified PA+
│   ├── anchor.py               # Base epipolar parallax anchoring solver
│   ├── acoustic.py             # Acoustic Set Calibration (cone Q1%, ramp intervals, silence)
│   ├── vsp.py                  # Self-calibrated closed-form Bayes-VSP for sonar dropout
│   ├── sonar.py                # Single-beam cone simulator & range model
│   ├── mono_infer.py           # Frozen feed-forward backbone runner
│   ├── l3_long.py              # Multi-window chaining & SE(3) overlap fusion
│   └── paper_metrics.py        # 3-D map & inverse-depth evaluation metrics
├── configs/
│   └── rig_config.json         # Three-beam ultrasonic rig extrinsics & cone geometry
├── scripts/
│   ├── run_sim_eval.py         # Simulation evaluation entrypoint
│   └── eval_physical_pool.py   # Physical pool segment evaluation entrypoint
└── docs/                       # Interactive GitHub Pages project website
```

## Installation

```bash
git clone https://github.com/EthanZ-SJTU/RIFT.git
cd RIFT
pip install -r requirements.txt
```

## Project page

For a local preview, run `python -m http.server 8000 --directory docs` and open [the local page](http://localhost:8000/).

## Citation

```bibtex
@misc{rift2026,
  title={RIFT: Feed-Forward Visual--Acoustic 3-D Mapping for Underwater Robots},
  author={{RIFT Authors}},
  year={2026},
  url={https://ethanz-sjtu.github.io/RIFT/}
}
```
