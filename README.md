# RIFT: Acoustic Scale Calibration and Visual Measurability for Feed-Forward 3-D Mapping by Underwater Robots

[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb)](https://EthanZ-SJTU.github.io/RIFT/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<p align="center">
  <img src="assets/fig_method_overview.png" width="96%" alt="RIFT Architecture Overview">
</p>

## Overview

Feed-forward 3-D geometry models (e.g., Depth Anything 3, VGGT) predict dense depth, confidence, and camera poses in a single forward pass, but terrestrial priors fail in turbid water:
1. **Phantom surfaces:** Open-water rays receive finite depths and are written as obstacle curtains.
2. **Drifting camera translations:** Predicted translations follow the depth prior while rotations remain reliable.
3. **Missing metric scale:** Monocular sequences lack a metric unit.

**RIFT** keeps the feed-forward backbone completely frozen and replaces those three prior-driven outputs with decoupled measurements:
- **Measurability Gate (MG):** A lightweight 1.3M-parameter head reusing frozen DA3 intermediate tokens (Layers 15 & 23) to reject open water (`15.7 ms` median / `12.7 ms` gate benchmark, `4.3x` faster than standalone DINOv2-L).
- **Parallax Anchoring (PA+):** Training-free SIFT + bidirectional sub-pixel KLT + token-verified epipolar translation & `SE(3)` overlap fusion at fixed rotations.
- **Acoustic Set Calibration (ASC) + Bayes-VSP:** Set-valued 1st-percentile cone constraints from three single-beam sonars (`12°` cones) with depth-ramp intervals, silent-cone tie-breaking, and a closed-form self-calibrated visual scale prior for 0/1-beam dropout.

## Key Results

| Benchmark | Metric | Baseline Best | **RIFT (ours)** |
| :--- | :--- | :---: | :---: |
| **Turbid Simulation (54 windows)** | Open-water writes $\downarrow$ | 3.6% (`VGGT-Ω`) | **1.1%*** / **1.8%** |
| **Turbid Simulation (54 windows)** | Alignment-free $F_1$@5cm $\uparrow$ | 9.9% (`VGGT-Ω`) | **57.2%** |
| **Held-Out Lockbox (434 windows, 6 traj.)** | Alignment-free $F_1$@5cm $\uparrow$ | 4.6% (`DA3`) | **39.9%** (`6/6` traj.) |
| **Physical Test Pool (7 segments, 128 win.)** | Scale error $\|s-1\|$ $\downarrow$ | 36.1% (`Wat3R`) | **1.36%** |
| **Physical Test Pool (7 segments, 128 win.)** | Metric precision $P$@5 / Surface Acc. | 55.5% / 22.2 cm | **89.4% / 2.58 cm** |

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

## Citation

```bibtex
@article{rift2026,
  title={RIFT: Acoustic Scale Calibration and Visual Measurability for Feed-Forward 3-D Mapping by Underwater Robots},
  author={RIFT Authors},
  journal={IEEE Transactions on Instrumentation and Measurement (Under Review)},
  year={2026}
}
```
