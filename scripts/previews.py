"""Plot a high-resolution intensity layer from the same AIA observations as CHASM."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image

from checkpoint3.prepare import reproject

OUT = Path("app/static/observations")
SOURCE = "https://jsoc1.stanford.edu/data/aia/synoptic"


def plot(day: str, wave: int, data: bytes, time: str) -> None:
    grid = (np.arange(768) + 0.5 - 384) / (768 * 0.45)
    y, x = np.meshgrid(grid, grid, indexing="ij")
    raw, observed = reproject(data, x, y)
    if abs((observed - datetime.fromisoformat(time)).total_seconds()) > 0.1:
        raise ValueError(f"{day} {wave}: AIA timestamps differ")
    r = np.hypot(x, y)
    median = np.median(raw[r <= 0.93])
    colors = np.log(np.maximum(np.nan_to_num(raw), 0.001) / median)
    level = np.clip((colors + 2.25) / 4.2, 0, 1)
    # The browser applies a separate false-colour palette to each band.
    Image.fromarray(np.uint8(level[::-1] * 255)).save(OUT / f"{day}-{wave}.webp", quality=94)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("days", nargs="+")
    parser.add_argument("--band", type=int, choices=[193, 211], required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    source = json.loads(Path("results/checkpoint3/chasm_2024.json").read_text())
    times = {item["date"]: item["observation_utc"] for item in source["included"]}
    for day in args.days:
        slot = datetime.fromisoformat(times[day][0])
        wave = args.band
        url = f"{SOURCE}/{slot:%Y/%m/%d/H%H00/AIA%Y%m%d_%H%M}_{wave:04}.fits"
        with urlopen(url, timeout=60) as response:
            plot(day, wave, response.read(), times[day][int(wave == 211)])
        print(url, flush=True)


if __name__ == "__main__":
    main()
