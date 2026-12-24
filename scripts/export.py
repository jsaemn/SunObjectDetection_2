"""Export inference assets from a completed checkpoint 3 run. No training here."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from checkpoint3.models import UNet, log_channels

OUT = Path("app/artifacts")
RESULTS = Path("results/checkpoint3")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "run", type=Path, help="directory with the two .pt files and chasm_2024.npz"
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (RESULTS / "split.csv").open() as stream:
        splits = {r["date"]: r["split"] for r in csv.DictReader(stream)}
    with np.load(args.run / "chasm_2024.npz") as data:
        days = data["dates"]
        use = np.array([splits[d] in ("val", "test") for d in days])
        images = data["images"][use]
        np.savez_compressed(
            OUT / "observations.npz",
            dates=days[use],
            split=np.array([splits[d] for d in days[use]]),
            images=images,
            target=data["target"][use],
            disk=data["disk"],
            rho=data["rho"],
        )
        sample = torch.from_numpy(log_channels(images[0], data["disk"])[None])
    for name, method in [("unet", "U-Net"), ("dilated", "U-Net dilated")]:
        path = args.run / f"{method.replace(' ', '_')}_13.pt"
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if (saved["seed"], saved["size"], saved["method"]) != (13, 128, method):
            raise ValueError(f"Unexpected checkpoint: {path}")
        net = UNet(context=name == "dilated")
        net.load_state_dict(saved["weights"])
        model = torch.nn.Sequential(net, torch.nn.Sigmoid()).eval()
        torch.onnx.export(
            model,
            sample,
            OUT / f"{name}.onnx",
            input_names=["aia"],
            output_names=["probability"],
            opset_version=18,
            dynamo=False,
        )
        print(name, saved["cutoff"])


if __name__ == "__main__":
    main()
