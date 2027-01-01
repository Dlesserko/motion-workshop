"""Check recorded capsule geometry independently of the simulator. Indices start at 0."""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


JOINT_TOL_M = 1e-6
TOL_M = 1e-5


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _point_distance_sq(offset, axis):
    t = np.clip(_dot(offset, axis) / _dot(axis, axis), 0.0, 1.0)
    delta = offset - t[..., None] * axis
    return _dot(delta, delta)


def segment_distance(a, b, c, d):
    """Shortest distance between nonzero segments AB and CD, including parallel ones."""
    u, v, w = b - a, d - c, c - a
    # Each edge of the parameter square fixes one endpoint. These four
    # candidates also solve the parallel and collinear cases exactly.
    best = np.minimum(_point_distance_sq(w, u), _point_distance_sq(d - a, u))
    best = np.minimum(best, _point_distance_sq(-w, v))
    best = np.minimum(best, _point_distance_sq(b - c, v))

    # For skew or crossing lines, also test the common perpendicular.
    normal = np.cross(u, v)
    denom = _dot(normal, normal)
    safe = np.where(denom > 0, denom, 1.0)
    s = _dot(np.cross(w, v), normal) / safe
    t = _dot(np.cross(w, u), normal) / safe
    inside = (denom > 0) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    delta = np.clip(s, 0, 1)[..., None] * u - np.clip(t, 0, 1)[..., None] * v - w
    return np.sqrt(np.where(inside, np.minimum(best, _dot(delta, delta)), best))


def _joint_pairs(frames, i, j):
    # A joint stays attached at the same two endpoints throughout this recording.
    # A chance collision in one frame must not remove a pair from the test.
    shared = np.zeros(len(i), dtype=np.int8)
    for first in (slice(0, 3), slice(3, 6)):
        for second in (slice(0, 3), slice(3, 6)):
            delta = frames[0, i, first] - frames[0, j, second]
            candidates = np.flatnonzero(_dot(delta, delta) <= JOINT_TOL_M**2)
            if len(candidates):
                delta = frames[:, i[candidates], first] - frames[:, j[candidates], second]
                shared[candidates] += np.all(_dot(delta, delta) <= JOINT_TOL_M**2, axis=0)
    return shared == 1


def verify(segments, excluded=None):
    if (segments.ndim != 4 or segments.shape[-1] != 8 or min(segments.shape) < 1
            or segments.dtype.kind not in "iuf"):
        raise ValueError("segments must be a nonempty numeric array [B,F,S,8]")
    data = np.asarray(segments, dtype=np.float64)
    batches, frames, count, _ = data.shape
    for label, bad in (("nonfinite data", ~np.isfinite(data).all(axis=-1)),
                       ("negative radius", data[..., 6] < 0)):
        if bad.any():
            idx = np.unravel_index(bad.argmax(), bad.shape)
            raise ValueError(f"{label} at batch/frame/segment {tuple(map(int, idx))}")

    i, j = np.triu_indices(count, 1)
    if excluded is not None:
        if (excluded.ndim != 2 or excluded.shape[1] != 2 or excluded.dtype.kind not in "iuf"
                or not np.isfinite(excluded).all() or np.any(excluded < 0)
                or np.any(excluded >= count) or np.any(excluded != np.floor(excluded))):
            raise ValueError("excluded must contain valid zero-based index pairs [K,2]")
        left, right = np.sort(excluded.astype(np.intp), axis=1).T
        keep = ~np.isin(i * count + j, left * count + right)
        i, j = i[keep], j[keep]

    axes = data[..., 3:6] - data[..., :3]
    lengths = np.sqrt(_dot(axes, axes))
    if np.any(lengths == 0):
        idx = np.unravel_index(lengths.argmin(), lengths.shape)
        raise ValueError(f"zero length at batch/frame/segment {tuple(map(int, idx))}")
    drift = np.abs(lengths - lengths[:, :1, :])
    b, f, k = map(int, np.unravel_index(drift.argmax(), drift.shape))
    length = dict(batch=b, frame=f, segment=k, max_delta_m=float(drift[b, f, k]),
                  initial_m=float(lengths[b, 0, k]), actual_m=float(lengths[b, f, k]))

    floor = np.minimum(data[..., 2], data[..., 5]) - data[..., 6]
    b, f, k = map(int, np.unravel_index(floor.argmin(), floor.shape))
    ground = dict(batch=b, frame=f, segment=k, gap_m=float(floor[b, f, k]))

    pair = None
    checks = 0
    for b in range(batches):
        active = ~_joint_pairs(data[b], i, j)
        p, q = i[active], j[active]
        if not len(p):
            continue
        checks += frames * len(p)
        # Bound the number of frame/pair combinations held in memory at once.
        step = max(1, 65536 // len(p))
        for start in range(0, frames, step):
            block = data[b, start:start + step]
            x, y = block[:, p], block[:, q]
            gaps = segment_distance(x[..., :3], x[..., 3:6], y[..., :3], y[..., 3:6])
            gaps -= x[..., 6] + y[..., 6]
            f, k = map(int, np.unravel_index(gaps.argmin(), gaps.shape))
            gap = float(gaps[f, k])
            if pair is None or gap < pair["gap_m"]:
                pair = dict(batch=b, frame=start + f, pair=[int(p[k]), int(q[k])], gap_m=gap)

    worst = min(ground["gap_m"], pair["gap_m"]) if pair else ground["gap_m"]
    return dict(ok=worst >= -TOL_M and length["max_delta_m"] <= TOL_M,
                batches=batches, frames_per_batch=frames, segments=count, pair_checks=checks,
                tolerance_m=TOL_M, min_gap_m=worst, capsules=pair, floor=ground, length=length)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="NPZ with segments and optional excluded")
    args = parser.parse_args()
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            with np.load(args.recording, allow_pickle=False) as archive:
                report = verify(archive["segments"], archive.get("excluded"))
        print(json.dumps(report, allow_nan=False))
        return 0 if report["ok"] else 1
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, FloatingPointError, EOFError) as exc:
        print(json.dumps(dict(ok=False, error=str(exc))))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
