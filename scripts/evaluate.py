#!/usr/bin/env python3
"""Zero-DCE quantitative benchmark on LOL-v1 Eval15 (15 low/high pairs).

Methods compared against the high (normal-light) reference:
  - input        : the original low-light image
  - gamma_0.4    : Gamma correction I**0.4, I in [0, 1]  (prespecified main baseline)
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
import hashlib
import json
import platform
import statistics
import tempfile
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
DATASET_REVISION = "3bd7873b561a54aaf4cc6d30ff4b0a7f9085461c"
DATASET_BASE = f"https://huggingface.co/datasets/Erik-369/LOL/resolve/{DATASET_REVISION}/eval15"
CHECKPOINT_SHA256 = "a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612"
IMAGE_SIZE = (600, 400)
DATA_MANIFEST = ROOT / "eval15.sha256"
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


def verify_file(path: Path, expected_sha256: str):
    if not path.is_file():
        raise ValueError(f"Missing benchmark asset: {path}; use --download.")
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"SHA256 mismatch for {path}: expected {expected_sha256}, got {actual}."
                         " Move the mismatched file aside, then rerun with --download.")


def ensure_file(path: Path, url: str, checksum: str, allow_download: bool):
    if not path.exists() and allow_download:
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url} -> {path}", flush=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary_path = Path(tmp.name)
        try:
            urllib.request.urlretrieve(url, temporary_path)
            verify_file(temporary_path, checksum)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    verify_file(path, checksum)


def ensure_assets(data_dir: Path, weights: Path, allow_download: bool):
    expected = {f"{split}/{name}.png" for split in ("low", "high") for name in EVAL15_FILES}
    manifest = {name: sha for sha, name in
                (line.split() for line in DATA_MANIFEST.read_text().splitlines() if line.strip())}
    if manifest.keys() != expected:
        raise ValueError("The asset manifest does not match the canonical Eval15 filenames.")
    for name, checksum in manifest.items():
        ensure_file(data_dir / name, f"{DATASET_BASE}/{name}", checksum, allow_download)
    for split in ("low", "high"):
        unexpected = {f"{split}/{p.name}" for p in (data_dir / split).glob("*.png")} - expected
        if unexpected:
            raise ValueError(f"Unexpected PNGs in Eval15: {', '.join(sorted(unexpected))}")
    ensure_file(weights, WEIGHTS_URL, CHECKPOINT_SHA256, allow_download)


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.size != IMAGE_SIZE or image.mode != "RGB":
            raise ValueError(f"Expected {IMAGE_SIZE} RGB at {path}, got {image.size} {image.mode}.")
        return np.asarray(image, dtype=np.float64) / 255.0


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
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "rerun")
    ap.add_argument("--download", action="store_true",
                    help="download Eval15 (HF mirror) and official weights if missing")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads (default: 4)")
    args = ap.parse_args()

    if args.threads < 1:
        ap.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        ensure_assets(args.data_dir, args.weights, args.download)
    except (OSError, ValueError) as error:
        ap.error(str(error))
    low_files = [args.data_dir / "low" / f"{name}.png" for name in EVAL15_FILES]

    model = DCENet()
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    methods = ["input", f"gamma_{GAMMAS_MAIN}"] + \
              [f"gamma_{g}" for g in GAMMAS_SWEEP] + ["zero_dce"]
    rows = []
    timings = []
    forward_timings = []
    scores = {method: {"psnr": [], "ssim": []} for method in methods}
    examples = {}

    with torch.no_grad():
        # warmup on the first image (not timed)
        first = load_rgb(low_files[0])
        warm = torch.from_numpy(first.transpose(2, 0, 1)[None]).float()
        for _ in range(3):
            model(warm)

        for low_path in low_files:
            high_path = args.data_dir / "high" / low_path.name
            low = load_rgb(low_path)
            high = load_rgb(high_path)

            tensor = torch.from_numpy(low.transpose(2, 0, 1)[None]).float()
            t0 = time.perf_counter()
            predicted = model(tensor)
            forward_timings.append(time.perf_counter() - t0)
            enhanced = predicted[0].numpy().transpose(1, 2, 0).astype(np.float64)
            timings.append(time.perf_counter() - t0)

            outputs = {"input": low, "zero_dce": enhanced}
            for g in [GAMMAS_MAIN] + GAMMAS_SWEEP:
                outputs[f"gamma_{g}"] = np.power(low, g)

            row = {"file": low_path.name, "width": low.shape[1],
                   "height": low.shape[0],
                   "zero_dce_seconds": timings[-1],
                   "zero_dce_forward_seconds": forward_timings[-1]}
            for m in methods:
                psnr, ssim = metrics(outputs[m], high)
                scores[m]["psnr"].append(psnr)
                scores[m]["ssim"].append(ssim)
                row[f"{m}_psnr"] = psnr
                row[f"{m}_ssim"] = ssim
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

    paired = {}
    for metric in ("psnr", "ssim"):
        differences = np.array(scores["zero_dce"][metric]) - scores[f"gamma_{GAMMAS_MAIN}"][metric]
        paired[metric] = {"mean_difference": float(differences.mean()),
                          "wins": int(np.count_nonzero(differences > 0)),
                          "losses": int(np.count_nonzero(differences < 0)),
                          "ties": int(np.count_nonzero(differences == 0))}
    summary = {
        "dataset": "LOL-v1 Eval15 (15 low/high pairs, 600x400)",
        "dataset_source": DATASET_BASE,
        "dataset_revision": DATASET_REVISION,
        "weights_source": WEIGHTS_URL,
        "weights_sha256": CHECKPOINT_SHA256,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "metrics": "PSNR/SSIM (scikit-image, data_range=1.0, channel_axis=-1, RGB float [0,1])",
        "methods": {m: {metric: summarize(values) for metric, values in results.items()}
                    for m, results in scores.items()},
        "zero_dce_minus_main_gamma": {"gamma": GAMMAS_MAIN, "metrics": paired},
        "exploratory_gamma_sweep": [f"gamma_{g}" for g in GAMMAS_SWEEP],
        "zero_dce_cpu_timing_seconds_per_image": {
            "scope": "forward and conversion of output to RGB float64 NumPy; excludes input conversion and metrics",
            "forward_only": {**summarize(forward_timings),
                             "min": min(forward_timings), "max": max(forward_timings)},
            "mean": float(np.mean(timings)),
            "median": float(statistics.median(timings)),
            "min": float(np.min(timings)), "max": float(np.max(timings)),
            "warmup_runs": 3, "timed_images": len(timings),
            "image_size": f"{IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}",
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
    plt.close(fig)
    print(json.dumps(summary["methods"], indent=2))
    print("timing:", summary["zero_dce_cpu_timing_seconds_per_image"])


if __name__ == "__main__":
    main()
