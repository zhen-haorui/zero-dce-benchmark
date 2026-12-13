#!/usr/bin/env python3
"""Zero-DCE quantitative benchmark on LOL-v1 Eval15 (15 low/high pairs).

Methods compared against the high (normal-light) reference:
  - input        : the original low-light image
  - gamma_0.4    : Gamma correction I**0.4, I in [0, 1]  (pre-registered main baseline)
  - gamma_0.3/0.5/0.6 : exploratory Gamma sweep (labelled as exploratory)
  - zero_dce     : official Zero-DCE pretrained weights (Epoch99.pth), CPU inference

Metrics: PSNR and SSIM via scikit-image, data_range=1.0, channel_axis=-1,
computed on float arrays in [0, 1] in RGB order.

The DCE-Net architecture below is a clean re-implementation from the paper
(Guo et al., CVPR 2020): seven 3x3 conv layers, 32 channels, symmetric skip
concatenations, tanh output of 24 curve-parameter maps, 8 curve iterations.
Only the official pretrained weights are loaded (weights_only=True).
"""
import argparse
import csv
import json
import platform
import statistics
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parent.parent
EVAL15_FILES = ["1", "22", "23", "55", "79", "111", "146", "179",
                "493", "547", "665", "669", "748", "778", "780"]
DATASET_BASE = "https://huggingface.co/datasets/Erik-369/LOL/resolve/main/eval15"
WEIGHTS_URL = ("https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE/"
               "e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd/"
               "Zero-DCE_code/snapshots/Epoch99.pth")
GAMMAS_MAIN = 0.4
GAMMAS_SWEEP = [0.3, 0.5, 0.6]  # exploratory only


class DCENet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e_conv1 = nn.Conv2d(3, 32, 3, 1, 1)
        self.e_conv2 = nn.Conv2d(32, 32, 3, 1, 1)
        self.e_conv3 = nn.Conv2d(32, 32, 3, 1, 1)
        self.e_conv4 = nn.Conv2d(32, 32, 3, 1, 1)
        self.e_conv5 = nn.Conv2d(64, 32, 3, 1, 1)
        self.e_conv6 = nn.Conv2d(64, 32, 3, 1, 1)
        self.e_conv7 = nn.Conv2d(64, 24, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        # 24 parameter maps = 8 iterations x RGB; curve: I + r * (I^2 - I)
        enhanced = x
        for r in torch.split(x_r, 3, dim=1):
            enhanced = enhanced + r * (torch.pow(enhanced, 2) - enhanced)
        return enhanced


def download(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)


def ensure_assets(data_dir: Path, weights: Path):
    for name in EVAL15_FILES:
        for split in ("low", "high"):
            download(f"{DATASET_BASE}/{split}/{name}.png",
                     data_dir / split / f"{name}.png")
    download(WEIGHTS_URL, weights)


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0


def metrics(pred: np.ndarray, ref: np.ndarray):
    pred = np.clip(pred, 0.0, 1.0)
    psnr = peak_signal_noise_ratio(ref, pred, data_range=1.0)
    ssim = structural_similarity(ref, pred, data_range=1.0, channel_axis=-1)
    return float(psnr), float(ssim)


def summarize(values):
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "median": float(np.median(values)),
        "n": len(values),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "eval15")
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "Epoch99.pth")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--download", action="store_true",
                    help="download Eval15 (HF mirror) and official weights if missing")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0=default)")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.download:
        ensure_assets(args.data_dir, args.weights)

    low_files = sorted((args.data_dir / "low").glob("*.png"),
                       key=lambda p: int(p.stem))
    assert len(low_files) == 15, f"expected 15 low images, got {len(low_files)}"

    model = DCENet()
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    methods = ["input", f"gamma_{GAMMAS_MAIN}"] + \
              [f"gamma_{g}" for g in GAMMAS_SWEEP] + ["zero_dce"]
    rows = []
    timings = []
    examples = {}

    with torch.no_grad():
        # warmup on the first image (not timed)
        first = load_rgb(low_files[0])
        warm = torch.from_numpy(first.transpose(2, 0, 1)[None]).float()
        for _ in range(3):
            model(warm)

        for low_path in low_files:
            high_path = args.data_dir / "high" / low_path.name
            assert high_path.exists(), f"missing pair for {low_path.name}"
            low = load_rgb(low_path)
            high = load_rgb(high_path)
            assert low.shape == high.shape, (low_path.name, low.shape, high.shape)

            tensor = torch.from_numpy(low.transpose(2, 0, 1)[None]).float()
            t0 = time.perf_counter()
            enhanced = model(tensor)[0].numpy().transpose(1, 2, 0).astype(np.float64)
            timings.append(time.perf_counter() - t0)

            outputs = {"input": low, "zero_dce": enhanced}
            for g in [GAMMAS_MAIN] + GAMMAS_SWEEP:
                outputs[f"gamma_{g}"] = np.power(low, g)

            row = {"file": low_path.name, "width": low.shape[1],
                   "height": low.shape[0],
                   "zero_dce_seconds": round(timings[-1], 4)}
            for m in methods:
                psnr, ssim = metrics(outputs[m], high)
                row[f"{m}_psnr"] = round(psnr, 4)
                row[f"{m}_ssim"] = round(ssim, 4)
            rows.append(row)
            if low_path.stem in ("1", "111", "493"):
                examples[low_path.stem] = (low, outputs[f"gamma_{GAMMAS_MAIN}"],
                                           np.clip(enhanced, 0, 1), high)
            print(low_path.name,
                  " ".join(f"{m}={row[f'{m}_psnr']:.2f}/{row[f'{m}_ssim']:.3f}"
                           for m in methods))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "per_image.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "dataset": "LOL-v1 Eval15 (15 low/high pairs, 600x400)",
        "dataset_source": "https://huggingface.co/datasets/Erik-369/LOL/tree/main/eval15",
        "weights_source": WEIGHTS_URL,
        "metrics": "PSNR/SSIM (scikit-image, data_range=1.0, channel_axis=-1, RGB float [0,1])",
        "methods": {m: {"psnr": summarize([r[f"{m}_psnr"] for r in rows]),
                        "ssim": summarize([r[f"{m}_ssim"] for r in rows])}
                    for m in methods},
        "exploratory_gamma_sweep": [f"gamma_{g}" for g in GAMMAS_SWEEP],
        "zero_dce_cpu_timing_seconds_per_image": {
            "mean": float(np.mean(timings)),
            "median": float(statistics.median(timings)),
            "min": float(np.min(timings)), "max": float(np.max(timings)),
            "warmup_runs": 3, "timed_images": len(timings),
            "image_size": "600x400",
            "torch_threads": torch.get_num_threads(),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "cpu_count": __import__("os").cpu_count(),
        },
    }
    with open(args.out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # comparison figure: 3 samples x (low / Gamma 0.4 / Zero-DCE / high)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(examples), 4,
                             figsize=(12, 3.1 * len(examples)))
    titles = ["Low input", "Gamma 0.4", "Zero-DCE", "High reference"]
    for i, (name, imgs) in enumerate(sorted(examples.items(),
                                            key=lambda kv: int(kv[0]))):
        for j, img in enumerate(imgs):
            axes[i][j].imshow(np.clip(img, 0, 1))
            axes[i][j].axis("off")
            if i == 0:
                axes[i][j].set_title(titles[j])
        axes[i][0].set_ylabel(name)
    fig.tight_layout()
    fig.savefig(args.out_dir / "comparison.png", dpi=130)
    print(json.dumps(summary["methods"], indent=2))
    print("timing:", summary["zero_dce_cpu_timing_seconds_per_image"])


if __name__ == "__main__":
    main()
