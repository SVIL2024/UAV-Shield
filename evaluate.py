"""Standalone CLI evaluation script for UAV-Shield."""

import argparse
import glob
import os
import time
import natsort
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from uav_shield import (
    UAVShield,
    apply_gaussian_noise,
    apply_horizontal_blur,
    bidirectional_wb_fgsm,
    smooth_and_normalize,
    compute_auroc_and_eer,
)
from uav_shield.corruptions import deterministic_30pct_mask


def get_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def collect_sorted_frames(root_dir: str):
    videos = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
    per_video = []
    for v in videos:
        paths = natsort.natsorted(glob.glob(os.path.join(root_dir, v, "*.jpg")))
        if not paths:
            paths = natsort.natsorted(glob.glob(os.path.join(root_dir, v, "*.png")))
        per_video.append((v, paths))
    return per_video


def load_batch(paths, tf):
    return torch.stack([tf(Image.open(p).convert("RGB")) for p in paths], dim=0)


def benchmark_fps(model: UAVShield, device: torch.device):
    if model.memory_bank.numel() == 0:
        model.memory_bank = torch.randn(model.mem_size, 962, device=device)
        model.memory_bank = torch.nn.functional.normalize(model.memory_bank, dim=-1)
    x = torch.randn(1, 3, 256, 256, device=device)
    with torch.no_grad():
        for _ in range(30):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(200):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.time() - t0) / 200.0
    params_m = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    print(f"UAV-Shield | Params: {params_m:.2f}M | Core Latency (B=1): {dt*1000:.2f} ms | Core FPS: {1.0/dt:.1f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate UAV-Shield on aerial or ground VAD benchmarks.")
    parser.add_argument("--data_root", type=str, default=None, help="Root folder containing <scene>/training/frames")
    parser.add_argument("--test_root", type=str, default=None, help="Optional separate test root (e.g., Drone Anomaly Foggy)")
    parser.add_argument("--scene", type=str, default="railway", help="Scene subfolder name")
    parser.add_argument("--condition", type=str, default="clean", choices=["clean", "noise", "blur", "wb_fgsm"])
    parser.add_argument("--cutoff", type=float, default=0.40, help="2D-FFT LPF cutoff c2 (0 disables LPF)")
    parser.add_argument("--gamma", type=float, default=0.20, help="2D spatial coordinate weight")
    parser.add_argument("--n_train", type=int, default=400, help="Max normal training frames sampled per scene")
    parser.add_argument("--mem_size", type=int, default=10240, help="Number of stored normal prototypes")
    parser.add_argument("--k_nn", type=int, default=3, help="Number of nearest normal prototypes per patch")
    parser.add_argument("--topk", type=int, default=20, help="Top-K patch distances averaged per frame")
    parser.add_argument("--sigma", type=float, default=15.0, help="1D Gaussian temporal smoothing sigma")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--weights", type=str, default=None, help="Optional local PVT-v2-b2 checkpoint path")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--benchmark_fps", action="store_true", help="Run batch-size-1 core GPU speed benchmark")
    args = parser.parse_args()

    model = UAVShield(
        cutoff=args.cutoff,
        gamma=args.gamma,
        mem_size=args.mem_size,
        k_nn=args.k_nn,
        topk=args.topk,
        weights_path=args.weights,
        device=args.device,
    )

    if args.benchmark_fps:
        benchmark_fps(model, model.device)
        return

    if args.data_root is None:
        raise ValueError("Please specify --data_root or --benchmark_fps.")

    tf = get_transform()
    train_dir = os.path.join(args.data_root, args.scene, "training", "frames")
    test_base = args.test_root if args.test_root else args.data_root
    test_dir = os.path.join(test_base, args.scene, "testing", "frames")
    mask_dir = os.path.join(args.data_root, args.scene, "test_frame_mask")

    # Phase 1: Build scene-specific normal prototype bank (deterministic stride)
    train_videos = collect_sorted_frames(train_dir)
    all_train = [p for _, paths in train_videos for p in paths]
    stride = max(1, len(all_train) // args.n_train)
    sampled = all_train[::stride][: args.n_train]
    train_batches = [load_batch(sampled[i : i + args.batch_size], tf) for i in range(0, len(sampled), args.batch_size)]
    model.build_memory_bank(train_batches, seed=42)

    # Phase 2: Inference from one-based frame t=5 (zero-based index 4) to align with 4-frame baselines
    test_videos = collect_sorted_frames(test_dir)
    per_vid_raw, per_vid_reg, per_vid_gt = [], [], []
    for v_idx, (v_name, paths) in enumerate(test_videos):
        gt = np.load(os.path.join(mask_dir, f"{v_name}.npy")).astype(int)
        scored_paths = paths[4:]
        scored_gt = gt[4 : 4 + len(scored_paths)]
        raw_scores = []

        for start in range(0, len(scored_paths), args.batch_size):
            batch_paths = scored_paths[start : start + args.batch_size]
            x = load_batch(batch_paths, tf).to(model.device)
            b_gt = torch.tensor(scored_gt[start : start + len(batch_paths)], device=model.device)

            if args.condition == "noise":
                for j in range(x.shape[0]):
                    if deterministic_30pct_mask(v_idx, start + j):
                        x[j : j + 1] = apply_gaussian_noise(x[j : j + 1], sigma=0.20)
            elif args.condition == "blur":
                for j in range(x.shape[0]):
                    if deterministic_30pct_mask(v_idx, start + j):
                        x[j : j + 1] = apply_horizontal_blur(x[j : j + 1], kernel_size=9)
            elif args.condition == "wb_fgsm":
                for j in range(x.shape[0]):
                    if deterministic_30pct_mask(v_idx, 4 + start + j):
                        x[j : j + 1] = bidirectional_wb_fgsm(model, x[j : j + 1], b_gt[j : j + 1], eps_01=4.0 / 255.0)

            with torch.no_grad():
                e_t, _ = model(x)
            raw_scores.extend(e_t.cpu().numpy().tolist())

        raw_arr = np.array(raw_scores, dtype=np.float64)
        per_vid_raw.append(-raw_arr)
        per_vid_reg.append(smooth_and_normalize(raw_arr, sigma=args.sigma))
        per_vid_gt.append(scored_gt)

    raw_auc, _ = compute_auroc_and_eer(per_vid_raw, per_vid_gt)
    auroc, eer = compute_auroc_and_eer(per_vid_reg, per_vid_gt)
    print(
        f"Scene: {args.scene} | Cond: {args.condition} | LPF c2={args.cutoff:.2f} | "
        f"Raw AUROC: {raw_auc:.2f}% | Offline AUROC (sigma={args.sigma:.0f}): {auroc:.2f}% | EER: {eer:.2f}%"
    )


if __name__ == "__main__":
    main()
