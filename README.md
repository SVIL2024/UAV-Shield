# UAV-Shield

Official PyTorch implementation of:

> **UAV-Shield: Aerial Video Anomaly Detection under Corruptions and Adversarial Perturbations via Position-Aware Appearance Memory**  
> Hejin Wang, Lixian Yan, Jiaxin Wang, and Shifeng Li\*  
> *Bohai University, Jinzhou 121013, China*  
> (\*Corresponding author: `limax_2008@outlook.com`)  
> *Submitted to Expert Systems with Applications.*

---

## Overview

![UAV-Shield Overview](assets/teaser.png)

In unsupervised aerial video anomaly detection (UAV-VAD), an anomalous target (such as a track obstacle on a railway) often occupies only a few spatial patches, so frame-averaged prediction easily dilutes it; yet scoring the most extreme local patches allows haze, sensor noise, motion blur, or adversarial perturbations on normal background textures to dominate the frame score.

**UAV-Shield** addresses this trade-off with a frozen-backbone, training-free framework (24.85M frozen parameters, no target-scene fine-tuning):

1. **Shared Differentiable 2D-FFT Low-Pass Front-End (*Spectral-Shield*)**: Filters *both* normal memory-building frames and observed test frames in the same spatial-frequency band ($c_2 = 0.40$ cycles/pixel).
2. **Position-Aware Multiscale Prototype Memory**: Extracts multiscale patch features from stages 2–4 of a frozen ImageNet-pretrained `PVT-v2-b2` encoder ($G = 32$, $D = 960$), augments each patch with soft normalized 2D image coordinates ($\gamma = 0.20$), and stores $K_{\mathrm{mem}} = 10{,}240$ normal prototypes per scene.
3. **Two-Level Local Scoring**: Computes per-patch $k$-NN cosine distance ($k = 3$) and aggregates the Top-$K$ largest patch distances ($K = 20$) into the per-frame raw anomaly score $e_t$, followed by standard offline clip-level Gaussian smoothing ($\sigma = 15$) and per-video min-max normalization.

---

## Key Results on *Drone-Anomaly*

| Model | Clean (7) | Synth. Fog (5) | Gaussian Noise (30%) | Horizontal Blur (30%) | WB-FGSM (30%) | Base-Surr. FGSM (100%) | RobAVG |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ANDT (4-layer) | 54.89 | 39.71 | 55.04 | 54.56 | 36.69 | 42.12 | 45.62 |
| ASTT (4-layer) | 50.42 | 46.40 | 50.47 | 49.79 | 29.19 | 32.70 | 41.71 |
| Base HSTforU (reproduced) | 48.87 | 37.89 | 47.96 | 48.22 | 28.12 | 3.29 | 33.10 |
| LightViT-AD (reproduced) | 75.02 | 53.88 | 72.61 | 70.53 | 7.34 | 68.15 | 54.50 |
| **UAV-Shield (Ours, 24.85M)** | **80.29** | **66.87** | **79.18** | **78.98** | **50.91** | **77.69** | **70.73** |

- **Paired 2D-FFT LPF Ablation (5-scene Synth. Fog)**: `+4.39 pp` already on raw frame scores (`60.04% -> 64.42%`) and `+8.38 pp` after offline post-processing (`58.49% -> 66.87%`).
- **Core GPU Efficiency**: `21.91 ms` / `45.6 core FPS` at batch size 1 on an RTX 3080 Ti (`4.1x` faster than locally reproduced Base HSTforU), with a `37.58 MiB` FP32 prototype bank per scene.

---

## Repository Structure

```text
UAV-Shield/
├── uav_shield/
│   ├── __init__.py
│   ├── spectral_shield.py   # Differentiable 2D-FFT Gaussian low-pass front-end
│   ├── model.py             # Frozen PVT-v2-b2 + position-aware prototype bank + two-level scoring
│   ├── corruptions.py       # Official Noise, 1x9 Horizontal Blur, and bidirectional WB-FGSM operators
│   └── metrics.py           # Offline smoothing/normalization, AUROC, and discrete EER
├── evaluate.py              # Standalone CLI evaluation & paired LPF ablation script
├── assets/
│   └── teaser.png           # Paper overview figure
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation

```bash
git clone https://github.com/<your-username>/UAV-Shield.git
cd UAV-Shield
pip install -r requirements.txt
```

Tested with Python 3.8+, PyTorch 1.12+ / 2.x, and CUDA.

---

## Datasets

Please download the public benchmarks from their official releases:
- **Drone-Anomaly**: [Jin et al., IEEE TGRS 2022](https://doi.org/10.1109/TGRS.2022.3198130)
- **Drone Anomaly Foggy**: [Zenodo Record 14601864](https://doi.org/10.5281/zenodo.14601864)
- **UCSD Ped2**: [Mahadevan et al., CVPR 2010](https://ieeexplore.ieee.org/document/5539872)
- **CUHK Avenue**: [Lu et al., ICCV 2013](https://www.cv-foundation.org/openaccess/content_iccv_2013/html/Lu_Abnormal_Event_Detection_2013_ICCV_paper.html)

Organize each scene folder as:
```text
<data_root>/<scene>/
├── training/frames/<video_id>/*.jpg
├── testing/frames/<video_id>/*.jpg
└── test_frame_mask/<video_id>.npy   # binary labels (0=normal, 1=anomalous)
```

---

## Quick Start

### Evaluate Clean, Noise, Blur, or White-Box FGSM on a Scene
```bash
python evaluate.py \
    --data_root /path/to/drone_anomaly \
    --scene railway \
    --condition clean \
    --cutoff 0.40 \
    --gamma 0.20 \
    --topk 20
```

### Run Paired LPF OFF vs. ON Ablation on Synthetic Fog
```bash
# Build memory on clean training frames and test zero-shot on foggy test frames
python evaluate.py \
    --data_root /path/to/drone_anomaly \
    --test_root /path/to/drone_anomaly_foggy \
    --scene railway \
    --condition clean \
    --cutoff 0.40   # set --cutoff 0.0 to disable LPF
```

### Benchmark Core GPU Latency / FPS (Batch Size 1)
```bash
python evaluate.py --benchmark_fps
```

---

## Acknowledgments

This work was supported by the Department of Education of Liaoning Province under Grant LJ212610167007.

---

## Citation

The paper is currently submitted to *Expert Systems with Applications*. If you find this code useful in your research, please consider citing:

```bibtex
@misc{wang2026uavshield,
  title={UAV-Shield: Aerial Video Anomaly Detection under Corruptions and Adversarial Perturbations via Position-Aware Appearance Memory},
  author={Wang, Hejin and Yan, Lixian and Wang, Jiaxin and Li, Shifeng},
  note={Submitted to Expert Systems with Applications},
  year={2026}
}
```
