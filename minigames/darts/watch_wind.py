"""Snapshot the wind-indicator region while the user plays darts.

Polls the wind region at a low rate; saves a new sample only when the current
crop differs from every previously-saved sample by more than a similarity
threshold. Result: a directory of distinct wind states the user can rename to
labels like none.png, left1.png, right2.png, etc., for later classification.

Runs indefinitely — Ctrl-C to stop. While running, just play darts normally.

Usage:
  uv run darts-watch-wind
  uv run darts-watch-wind --threshold 8    # higher = stricter (more dedup)
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.capture import grab_region
from common.options import argv_value
from common.window import get_bounds, WindowNotFoundError
from minigames.darts.main import WINDOW_TITLE
from minigames.darts.wind import WIND_SAMPLES_DIR, crop_wind, load_wind_samples, wind_diff

POLL_SECONDS = 1.0  # how often to check; wind changes between throws


def run():
    WIND_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    threshold = argv_value("--threshold", 5.0)
    print(f"Watching wind region (Ctrl-C to stop). Dedup threshold={threshold}.")
    print(f"Saving distinct samples to {WIND_SAMPLES_DIR}")
    print("Play normally — every distinct-looking wind state will be captured once.")

    # Seed with any previously-saved samples so reruns build on prior state.
    seen = load_wind_samples()
    if seen:
        print(f"Loaded {len(seen)} existing samples.")

    while True:
        try:
            left, top, width, height = get_bounds(WINDOW_TITLE)
        except WindowNotFoundError as e:
            print(e)
            time.sleep(2)
            continue
        frame = grab_region(left, top, width, height)
        wind = crop_wind(frame)
        if wind is None:
            print("No 'wind' region in regions.json — pick it via darts-pick-wind-region.")
            time.sleep(2)
            continue

        is_new = True
        closest_diff = 999.0
        for _, ref in seen:
            d = wind_diff(wind, ref)
            if d < closest_diff:
                closest_diff = d
            if d < threshold:
                is_new = False
                break

        if is_new:
            stamp = datetime.now().strftime("%H%M%S")
            name = f"sample_{stamp}.png"
            cv2.imwrite(str(WIND_SAMPLES_DIR / name), wind)
            seen.append((name, wind))
            print(f"  + new wind state: {name} (closest existing was {closest_diff:.1f} away). Total samples: {len(seen)}")

        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    run()
