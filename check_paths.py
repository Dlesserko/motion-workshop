"""Validate recorded geometry and replay the first run from its saved weights."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from arm import Arm, MAX, MIN, PAIRS, TIP
from check import as_sticks
from paths import EXAMPLES, HZ, METHODS, MODES, SEEDS, STRIDE, TEST, TOLERANCE, ReachPolicy, replay
from verify_geometry import verify


SOURCE = Path(__file__).resolve().parent / "results" / "paths.js"
FRAME_COUNT = HZ + 1


def load():
    text = SOURCE.read_text(encoding="utf-8-sig").strip()
    prefix = "window.PATHS="
    if not text.startswith(prefix):
        raise ValueError(f"Expected {prefix} in {SOURCE.name}")
    data = json.loads(text[len(prefix):].removesuffix(";"))
    if data["tolerance"] != TOLERANCE or data["summary"]["testCount"] != TEST:
        raise ValueError("The test size or hit tolerance differs from the original experiment")
    if data["hz"] != HZ or data["stride"] != STRIDE:
        raise ValueError("The recorded physics or control rate differs from the replay settings")
    for key in METHODS:
        row = data["summary"][key]
        if not (0 <= row["success"] <= 1 and np.isfinite(row["mae"]) and row["mae"] >= 0):
            raise ValueError(f"Invalid summary for {key}")
    if len(data["examples"]) != EXAMPLES or any(len(e["modes"]) != MODES for e in data["examples"]):
        raise ValueError(f"Expected {EXAMPLES} examples with {MODES} modes each")
    return data


def check_targets(arm, targets, base):
    if targets.shape != (len(targets), 3) or not np.isfinite(targets).all():
        raise ValueError("Expected finite 3D targets")
    # Necessary geometric bounds only. Checking membership in the generated
    # test set is separate, and a model miss is not evidence of unreachability.
    radius = float(arm.lengths.sum() + arm.roots[1].norm() + arm.fingers[1].sum())
    outside = ((np.linalg.norm(targets - base, axis=1) > radius + 1e-5)
               | (targets[:, 2] < float(arm.rad[TIP]) - 1e-5))
    if outside.any():
        raise ValueError(f"Target {outside.argmax()+1} lies outside the arm's reach bounds")
    print("All recorded targets pass the reach and floor bounds.")


def check_geometry(arm, trials, starts, targets):
    q = np.asarray([t["q"] for t in trials], dtype=np.float64)
    if q.shape != (len(trials), FRAME_COUNT, len(MIN)) or not np.isfinite(q).all():
        raise ValueError("Each path must contain 121 frames of 11 finite joint coordinates")
    if any(type(t["blocked"]) is not bool for t in trials):
        raise ValueError("Each path needs a Boolean collision flag")
    for i, (start, end) in enumerate(zip(starts, starts[1:] + [len(trials)]), 1):
        if np.max(np.abs(q[start:end, 0] - q[start, 0])) > 1e-4:
            raise ValueError(f"Different starting poses for target {i}")
    outside = (q < np.asarray(MIN) - 1e-4) | (q > np.asarray(MAX) + 1e-4)
    if outside.any():
        path, frame, axis = np.argwhere(outside)[0] + 1
        raise ValueError(f"Joint {axis} exceeds its limits in path {path}, frame {frame}")

    segments = as_sticks(arm, torch.from_numpy(q))
    check_targets(arm, targets, segments[starts, 0, 0, :3])
    result = verify(segments)
    checks = len(trials) * FRAME_COUNT * len(PAIRS)
    if not result["ok"] or result["pair_checks"] != checks:
        raise ValueError(f"Geometry check failed: {result}")
    print(f"Geometry OK for {len(q):,} paths, {len(q)*FRAME_COUNT:,} frames and "
          f"{checks:,} capsule pairs. Minimum clearance {result['min_gap_m']*1000:.3f} mm.")
    return segments[:, -1, TIP, 3:6], q[:, :, 2], q[:, :, 5:10]


def describe(label, errors):
    distance = np.asarray(errors)
    print(f"{label:<24} {np.mean(distance <= TOLERANCE):6.1%} hits, "
          f"mean error {100*distance.mean():.2f} cm, max {100*distance.max():.2f} cm")


@torch.no_grad()
def check_replay(data):
    saved = torch.load(SOURCE.with_suffix(".pt"), map_location="cpu", weights_only=True)
    if saved["seed"] != SEEDS[0] or saved["seed"] != data["runs"][0]["seed"]:
        raise ValueError("The weights do not belong to the first run")
    for key, shape in (("start", (TEST, 5)), ("targets", (TEST, 3)), ("centers", (MODES, 2))):
        if tuple(saved[key].shape) != shape or not torch.isfinite(saved[key]).all():
            raise ValueError(f"Invalid {key} in paths.pt")
    examples = data["examples"]
    np.testing.assert_allclose([e["target"] for e in examples], saved["targets"][:EXAMPLES].numpy(),
                               atol=1e-7, rtol=0, err_msg="Recorded targets differ from the checkpoint")
    arm = Arm("cuda" if torch.cuda.is_available() else "cpu")
    start, target = (saved[k].to(arm.device) for k in ("start", "targets"))
    print(f"Replaying seed {saved['seed']} on {arm.device} for all {TEST} targets.")
    for method in (*METHODS, "direct"):
        multi = method == "multi"
        policy = ReachPolicy(MODES if multi else 1).to(arm.device)
        policy.load_state_dict(saved["endpoint" if method == "direct" else method], strict=True)
        policy.eval()
        scores = {}
        max_delta = 0.0
        # Match the original batch size, including all six modes in the same forward pass.
        for offset in range(0, TEST, 32):
            batch = start[offset:offset+32]
            row, q, stopped, prob = replay(arm, policy, batch, target[offset:offset+32],
                                          variants=multi, feedback=method != "direct")
            for name, value in row.items():
                scores[name] = scores.get(name, 0.0) + value * len(batch) / TEST
            # Only the single and multi trajectories were exported to the viewer.
            if method in ("direct", "endpoint") or offset >= EXAMPLES:
                continue
            saved_rows = [e["modes"] if multi else [e["single"]]
                          for e in examples[offset:offset+len(batch)]]
            n = len(saved_rows)
            actual = q[:n].cpu().numpy()
            expected = np.asarray([[t["q"] for t in group] for group in saved_rows])
            # Recorded coordinates have five decimal places. CPU and CUDA kernels
            # can also accumulate small differences across the 12 control updates.
            np.testing.assert_allclose(actual, expected, rtol=0, atol=0.002,
                                       err_msg=f"{method}: trajectory mismatch")
            max_delta = max(max_delta, float(np.max(np.abs(actual - expected))))
            np.testing.assert_array_equal(stopped[:n].cpu().numpy(),
                                          [[t["blocked"] for t in group] for group in saved_rows],
                                          err_msg=f"{method}: collision flag mismatch")
            np.testing.assert_allclose(prob[:n].cpu().numpy(),
                                       [[t["prob"] for t in group] for group in saved_rows],
                                       rtol=0, atol=2e-6, err_msg=f"{method}: probability mismatch")
        for name, value in scores.items():
            # Hit, contact and distinct-mode rates count discrete outcomes. A single
            # changed outcome must not pass as floating-point noise.
            tolerance = 0.001 if name == "mae" else 1e-7
            for section in (data["summary"], data["runs"][0]):
                np.testing.assert_allclose(value, section[method][name], rtol=0, atol=tolerance,
                                           err_msg=f"{method}: {name} mismatch")
        extra = (f", distinct alternatives {scores['distinct']:.1%}" if multi else "")
        if method in ("single", "multi"):
            extra += f", max recorded joint difference {max_delta:.6f}"
        print(f"{method}: {scores['success']:.1%} hits, mean error {scores['mae']:.3f} cm, "
              f"blocked {scores['blocked']:.1%}{extra}")


def main():
    torch.set_num_threads(2)
    data = load()
    arm = Arm()
    examples = data["examples"]
    targets = np.asarray([e["target"] for e in examples], dtype=np.float64)
    trials = []
    starts = []
    for number, example in enumerate(examples, 1):
        modes = example["modes"]
        probs = np.asarray([m["prob"] for m in modes], dtype=np.float64)
        if (not modes or not np.all((0 <= probs) & (probs <= 1))
                or abs(probs.sum() - 1) > 1e-5 or (np.diff(probs) > 0).any()):
            raise ValueError(f"Invalid mode probabilities for target {number}")
        starts.append(len(trials))
        trials.extend([example["single"], *modes])
    tips, elbows, curls = check_geometry(arm, trials, starts, targets)

    errors = {}
    multiple = 0
    distinct, separations = [], []
    for index, (example, start) in enumerate(zip(examples, starts, strict=True)):
        modes = example["modes"]
        end = start + 1 + len(modes)
        distance = np.linalg.norm(tips[start:end] - targets[index], axis=-1)
        errors.setdefault("Single", []).append(distance[0])
        for k, error in enumerate(distance[1:], 1):
            label = "Mode 1 (most probable)" if k == 1 else f"Mode {k}"
            errors.setdefault(label, []).append(error)
        hits = np.flatnonzero(distance[1:] <= TOLERANCE) + start + 1
        multiple += len(hits) >= 2
        different = False
        for a, b in combinations(hits, 2):
            elbow = np.abs(elbows[a] - elbows[b]).max()
            curl = np.abs(curls[a] - curls[b]).max()
            separations.append((elbow, curl))
            if not different and (elbow >= 10 or curl >= 15):
                distinct.append(f"target {index+1} (modes {a-start} and {b-start})")
                different = True

    count = len(examples)
    print(f"Recorded examples: {count} of {TEST} test targets. Hit radius {100*TOLERANCE:g} cm.")
    for label, values in errors.items():
        describe(label, values)
    print(f"Two or more successful modes: {multiple}/{count} ({multiple/count:.1%}).")
    print(f"Targets with two hits differing by at least 10 degrees at the elbow or "
          f"15 percentage points of finger curl at the same instant: "
          f"{len(distinct)}/{count} ({len(distinct)/count:.1%}).")
    if distinct:
        print("Examples to inspect: " + ", ".join(distinct[:3]))
    if separations:
        gaps = np.asarray(separations)
        median = np.median(gaps, axis=0)
        peak = gaps.max(axis=0)
        print(f"Across {len(gaps)} successful pairs, median and largest peak differences "
              f"were {median[0]:.2f} and {peak[0]:.2f} degrees at the elbow, "
              f"and {median[1]:.2f} and {peak[1]:.2f} percentage points of finger curl.")
    check_replay(data)


if __name__ == "__main__":
    main()
