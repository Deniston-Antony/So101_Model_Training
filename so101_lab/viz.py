"""Frame composition for the live views: camera strip with attention overlays, JPEG encoding."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

ARM_RGB = {"left": np.array([40, 140, 255], np.float32), "right": np.array([255, 120, 20], np.float32)}


def overlay(img: np.ndarray, maps: dict | None, cam: str, out_wh: tuple[int, int]) -> np.ndarray:
    """Upscale a policy camera image and tint it with each arm's attention map."""
    base = np.asarray(Image.fromarray(img).resize(out_wh, Image.BILINEAR), np.float32)
    if maps:
        for arm in ("left", "right"):
            m = maps.get((arm, cam))
            if m is None:
                continue
            # show only attention above uniform: an untrained (flat) map leaves the image untouched
            mean = float(m.mean())
            m = np.clip((m - mean) / max(float(m.max()) - mean, 2.0 * mean, 1e-9), 0.0, 1.0)
            mi = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize(out_wh, Image.BILINEAR),
                            np.float32)[..., None] / 255.0
            mi = np.clip(mi * 1.2 - 0.1, 0, 1) * 0.6
            base = base * (1 - mi) + ARM_RGB[arm] * mi
    return np.clip(base, 0, 255).astype(np.uint8)


def camera_strip(obs: dict, maps: dict | None = None, height: int = 192) -> np.ndarray:
    gw = int(height * 4 / 3)
    parts = [overlay(obs["global"], maps, "global", (gw, height)),
             np.full((height, 4, 3), 20, np.uint8),
             overlay(obs["left"], maps, "left", (height, height)),
             np.full((height, 4, 3), 20, np.uint8),
             overlay(obs["right"], maps, "right", (height, height))]
    return np.concatenate(parts, axis=1)


def jpeg_bytes(img: np.ndarray, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def atomic_write(path: Path, data: bytes | str) -> None:
    path = Path(path)
    tmp = path.with_name("." + path.name + ".tmp")
    mode = "wb" if isinstance(data, bytes) else "w"
    with open(tmp, mode) as f:
        f.write(data)
    os.replace(tmp, path)


def write_live(live_dir: Path, display: np.ndarray, strip: np.ndarray, meta: dict) -> None:
    live_dir = Path(live_dir)
    live_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(live_dir / "display.jpg", jpeg_bytes(display))
    atomic_write(live_dir / "strip.jpg", jpeg_bytes(strip))
    atomic_write(live_dir / "meta.json", json.dumps(meta))
