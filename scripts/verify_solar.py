"""Check archived masks and time a single CPU thread on identical images."""

import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from app.config import ASSETS
from app.services.inference import channels


def main() -> None:
    root = Path("results/solar")
    config = json.loads((ASSETS / "solar.json").read_text())
    with np.load(ASSETS / "observations.npz") as data:
        dates, disk = data["dates"], data["disk"]
        inputs = [channels(image, disk)[None] for image in data["images"]]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    timing = {}
    with np.load(root / "masks.npz") as reference:
        np.testing.assert_array_equal(dates, reference["dates"])
        for name in ("unet", "compact", "scale"):
            session = ort.InferenceSession(
                str(ASSETS / f"{name}.onnx"), options, providers=["CPUExecutionProvider"]
            )
            for _ in range(5):
                session.run(None, {"aia": inputs[0]})
            elapsed = []
            predicted = []
            for image in inputs:
                start = perf_counter_ns()
                scores = session.run(["probability"], {"aia": image})[0][0]
                elapsed.append((perf_counter_ns() - start) / 1e6)
                if name in config:
                    predicted.append((scores >= config[name]["threshold"]) & disk)
            if name in config:
                entry = config[name]
                key = entry["method"]
                if len(entry["seeds"]) == 1:
                    key += f"_{entry['seeds'][0]}"
                np.testing.assert_array_equal(np.stack(predicted), reference[key])
            timing[name] = dict(
                zip(("median", "p95"), np.percentile(elapsed, [50, 95]), strict=True)
            )
            print(name, timing[name])
    report = dict(
        machine=platform.machine(),
        platform=platform.system(),
        onnxruntime=ort.__version__,
        threads=1,
        warmup=5,
        pairs=len(inputs),
        milliseconds=timing,
    )
    (root / "cpu.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
