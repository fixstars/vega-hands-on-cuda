#!/usr/bin/env python3
# Copyright (c) 2026 Fixstars Corporation. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

"""
Compare two result JSON files produced by image_registration.

Each JSON contains per-frame 3x3 homography matrices H mapping points
from image2 coordinates into image1 coordinates. For every frame the
script reprojects a fixed set of representative points through both H
matrices and measures the Euclidean distance between the two projected
positions.

The script reports reprojection difference statistics (max / avg /
per-frame worst points) but does NOT decide pass/fail. Judgement of the
reported values against a threshold is left to the caller.

Usage:
    python3 scripts/compare.py <file_a.json> <file_b.json>

Exit status:
    0  comparison completed successfully (inputs valid)
    1  input error (files missing, incompatible image sizes, ...)
"""

import argparse
import json
import math
import sys


# Representative points are placed 10% inwards from each image edge plus
# the center. These stay clear of the extreme border where homography
# extrapolation is least constrained.
MARGIN_RATIO = 0.1


def load_result(path):
    with open(path, "r") as f:
        data = json.load(f)
    width = int(data.get("width", 0))
    height = int(data.get("height", 0))
    frames = data.get("frames", [])
    if width <= 0 or height <= 0:
        raise ValueError(f"{path}: width/height missing or non-positive")
    return data, width, height, frames


def representative_points(width, height):
    mx = width * MARGIN_RATIO
    my = height * MARGIN_RATIO
    return [
        (mx, my),
        (width - mx, my),
        (mx, height - my),
        (width - mx, height - my),
        (width / 2.0, height / 2.0),
    ]


def reproject(H, x, y):
    """Apply a 3x3 homography to (x, y) and return the projected (x, y)."""
    w = H[2][0] * x + H[2][1] * y + H[2][2]
    if abs(w) < 1e-12:
        return None
    u = (H[0][0] * x + H[0][1] * y + H[0][2]) / w
    v = (H[1][0] * x + H[1][1] * y + H[1][2]) / w
    return (u, v)


def compare(a_path, b_path):
    _, wa, ha, fa = load_result(a_path)
    _, wb, hb, fb = load_result(b_path)
    if wa != wb or ha != hb:
        print(f"error: image size mismatch: {a_path} {wa}x{ha} vs {b_path} {wb}x{hb}",
              file=sys.stderr)
        return 1
    if len(fa) != len(fb):
        print(f"warning: frame count differs ({a_path}={len(fa)}, {b_path}={len(fb)})",
              file=sys.stderr)

    pts = representative_points(wa, ha)

    n = min(len(fa), len(fb))
    max_diff = 0.0
    sum_diff = 0.0
    count = 0
    # Worst per-frame difference and the point index that produced it.
    per_frame_worst = []  # (frame_no, point_idx, diff)

    for i in range(n):
        Ha = fa[i]["H"]
        Hb = fb[i]["H"]
        frame_no = fa[i].get("frame", i + 1)
        frame_max = 0.0
        frame_max_j = -1
        for j, (px, py) in enumerate(pts):
            pa = reproject(Ha, px, py)
            pb = reproject(Hb, px, py)
            if pa is None or pb is None:
                continue
            d = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            sum_diff += d
            count += 1
            if d > max_diff:
                max_diff = d
            if d > frame_max:
                frame_max = d
                frame_max_j = j
        if frame_max_j >= 0:
            per_frame_worst.append((frame_no, frame_max_j, frame_max))

    avg_diff = sum_diff / count if count else 0.0

    print(f"image size:    {wa}x{ha}")
    print(f"frames:        {n}")
    print(f"max diff:      {max_diff:.6f}")
    print(f"avg diff:      {avg_diff:.6f}")
    if per_frame_worst:
        worst = sorted(per_frame_worst, key=lambda t: -t[2])[:10]
        print("worst frames:")
        for frame_no, j, d in worst:
            print(f"  frame {frame_no} point {j}: {d:.6f}")
    return 0


def main():
    p = argparse.ArgumentParser(description="Compare two result JSON files")
    p.add_argument("file_a")
    p.add_argument("file_b")
    args = p.parse_args()
    try:
        return compare(args.file_a, args.file_b)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
