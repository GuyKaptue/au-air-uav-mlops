"""Deterministic SYNTHETIC data in the (unverified) AU-AIR annotation layout.

Purpose: exercise parsing, cropping, splitting, training, export and serving code paths in tests and in clearly
labelled pipeline-validation runs. The images are drawn shapes on noisy backgrounds. They are NOT AU-AIR samples and
any metric computed from them says nothing about AU-AIR performance. Every generated annotation file carries
``info.description`` starting with ``SYNTHETIC`` so provenance cannot be lost.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SYNTHETIC_MARKER = "SYNTHETIC"

# class name -> (RGB colour, shape, (width, height) in px at the default image size)
CLASS_APPEARANCE = {
    "human": ((220, 40, 40), "ellipse", (10, 22)),
    "car": ((40, 60, 220), "rect", (36, 18)),
    "truck": ((40, 180, 60), "rect", (52, 22)),
    "van": ((230, 200, 40), "rect", (42, 24)),
    "motorbike": ((200, 60, 200), "ellipse", (16, 10)),
    "bicycle": ((40, 200, 200), "ellipse", (20, 8)),
    "bus": ((250, 130, 30), "rect", (64, 24)),
    "trailer": ((140, 140, 140), "rect", (30, 30)),
}


@dataclass
class SyntheticInfo:
    root: Path
    images_dir: Path
    annotations_file: Path
    n_frames: int
    n_boxes: int
    n_invalid_boxes: int
    categories_in_file: list[str]
    group_ids: list[str]


def make_synthetic_auair(
    out_dir: str | Path,
    classes: list[str],
    n_videos: int = 8,
    frames_per_video: int = 6,
    image_size: tuple[int, int] = (320, 180),
    boxes_per_frame: int = 4,
    seed: int = 0,
    inject_invalid: bool = False,
    shuffle_categories: bool = True,
    width_key: str = "image_width:",
    as_zip: bool = False,
) -> SyntheticInfo:
    """Write ``images/`` and ``annotations.json`` (or ``annotations.zip``) under ``out_dir``.

    Every video contains every class, so a video-grouped split can satisfy class coverage. ``shuffle_categories``
    stores the file's ``categories`` in a different order than ``classes`` so tests prove mapping is by name.
    """
    unknown = [c for c in classes if c not in CLASS_APPEARANCE]
    if unknown:
        raise ValueError(f"synthetic generator has no appearance for classes: {unknown}")
    rng = np.random.default_rng(seed)
    root = Path(out_dir)
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    file_categories = list(classes)
    if shuffle_categories:
        file_categories = [file_categories[i] for i in rng.permutation(len(file_categories))]
    cat_index = {c: i for i, c in enumerate(file_categories)}
    w_img, h_img = image_size

    annotations: list[dict] = []
    group_ids: list[str] = []
    n_boxes = n_invalid = 0
    for v in range(n_videos):
        group = f"2019{(v % 12) + 1:02d}{(v % 28) + 1:02d}{10 + v:02d}0000"  # 14 digits, distinct per video
        group_ids.append(group)
        for f in range(frames_per_video):
            name = f"{group}_{f:06d}.jpg"
            bg = rng.integers(70, 130, size=(h_img, w_img, 3), dtype=np.uint8)
            img = Image.fromarray(bg)
            draw = ImageDraw.Draw(img)
            boxes: list[dict] = []
            # cycle through classes so each video covers all of them
            for b in range(max(boxes_per_frame, 1)):
                cls = classes[(f * boxes_per_frame + b) % len(classes)]
                colour, shape, (bw0, bh0) = CLASS_APPEARANCE[cls]
                bw = int(bw0 * rng.uniform(0.9, 1.15))
                bh = int(bh0 * rng.uniform(0.9, 1.15))
                left = int(rng.integers(2, max(3, w_img - bw - 2)))
                top = int(rng.integers(2, max(3, h_img - bh - 2)))
                rect = (left, top, left + bw, top + bh)
                if shape == "ellipse":
                    draw.ellipse(rect, fill=colour)
                else:
                    draw.rectangle(rect, fill=colour)
                boxes.append({"left": left, "top": top, "width": bw, "height": bh, "class": cat_index[cls]})
                n_boxes += 1
            if inject_invalid and f == 0:
                boxes.append({"left": 5, "top": 5, "width": 0, "height": 10, "class": 0})
                boxes.append({"left": 5, "top": 5, "width": 10, "height": 10, "class": 99})
                n_boxes += 2
                n_invalid += 2
            img.save(images_dir / name, quality=95)
            annotations.append(
                {
                    "image_name": name,
                    width_key: w_img,
                    "image_height": h_img,
                    "time": f * 200,
                    "altitude_mm": 10000 + 100 * f,
                    "bbox": boxes,
                }
            )

    payload = {
        "info": {"description": f"{SYNTHETIC_MARKER} FIXTURE - not AU-AIR data"},
        "licenses": [{"name": "synthetic, no restrictions"}],
        "categories": file_categories,
        "annotations": annotations,
    }
    ann_path = root / ("annotations.zip" if as_zip else "annotations.json")
    text = json.dumps(payload)
    if as_zip:
        import zipfile

        with zipfile.ZipFile(ann_path, "w") as zf:
            zf.writestr("annotations.json", text)
    else:
        ann_path.write_text(text, encoding="utf-8")
    return SyntheticInfo(
        root=root,
        images_dir=images_dir,
        annotations_file=ann_path,
        n_frames=len(annotations),
        n_boxes=n_boxes,
        n_invalid_boxes=n_invalid,
        categories_in_file=file_categories,
        group_ids=group_ids,
    )
