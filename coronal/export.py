"""Export the accuracy and low-latency models selected on the validation period."""

import argparse
import json
from pathlib import Path

import torch

from coronal.evaluate import METHODS, load_models

EXPORTS = {"scale": ("scale", [13, 37, 73]), "compact": ("compact", [13])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, default=Path("app/artifacts"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    metadata = json.loads((args.run / "fit.json").read_text())
    torch.set_num_threads(2)
    manifest = {}
    for key, (variant, seeds) in EXPORTS.items():
        model = load_models(args.run, variant, seeds)
        group = [r for r in metadata["runs"] if r["variant"] == variant and r["seed"] in seeds]
        if len(seeds) == 1:
            selected = group[0]
        else:
            selected = next(
                r for r in metadata["ensembles"] if r["variant"] == variant and r["seeds"] == seeds
            )
        name = METHODS[variant] + (" ×3" if len(seeds) > 1 else "")
        manifest[key] = dict(
            method=name,
            seeds=seeds,
            threshold=selected["threshold"],
            params=sum(p.numel() for p in model.parameters()),
            n_train=len(metadata["train"]),
            epochs=[g["epoch"] for g in group],
            augmentation="flips, gain, contrast, zoom",
        )
        torch.onnx.export(
            model,
            torch.zeros((1, 2, 128, 128)),
            args.out / f"{key}.onnx",
            input_names=["aia"],
            output_names=["probability"],
            opset_version=18,
            dynamo=False,
        )
        print(key, manifest[key])
    (args.out / "solar.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
