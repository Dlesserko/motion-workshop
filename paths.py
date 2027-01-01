"""Train goal-conditioned reach policies on recorded portions of the same arm motions."""
from pathlib import Path
from time import perf_counter
import json
import math
import statistics
import torch
from torch import nn
from torch.nn import functional as F
from arm import Arm, TIP

OUT = Path(__file__).resolve().parent / "results"
HZ, STRIDE = 120, 10
TRAIN, TEST, EXAMPLES = 8192, 256, 12
STEPS, BATCH, MODES = 3600, 768, 6
SEEDS = (11, 23, 37, 47, 59)
METHODS = ("endpoint", "single", "multi")
TOLERANCE = 0.05


def collect(arm, count, seed, *, full):
    """Sample start and end commands. Keep measured motion only up to the first contact."""
    gen = torch.Generator().manual_seed(seed)
    qrows, tips, ends = [], [], []
    phase = arm.phases(HZ)
    remaining = count
    while remaining:
        commands = torch.rand(48, 2, 5, generator=gen).mul_(1.68).sub_(0.84).to(arm.device)
        a, b = commands.unbind(1)
        _, _, points, stop = arm.path(arm.controls(a), arm.controls(b), HZ)
        ok = stop == HZ if full else stop > 0
        take = ok.nonzero().flatten()[:remaining]
        qrows.append(torch.lerp(a[take, None], b[take, None], phase))
        tips.append(points[take, :, TIP].contiguous())
        ends.append(stop[take])
        remaining -= len(take)
    return torch.cat(qrows), torch.cat(tips), torch.cat(ends)


def features(q, tip, target, horizon):
    # Express the movement in a frame turning with the base. All positions are in metres.
    x, y, z = (target - tip).unbind(-1)
    angle = q[..., 0] * (math.pi / 2)
    c, s = angle.cos(), angle.sin()
    local = torch.stack((x*c + y*s, y*c - x*s, z), -1)
    return torch.cat((q, 2*local, 2*target, horizon[..., None]), -1)


def sample(data, rng, endpoint):
    q, tip, stop = data
    rows = torch.randint(len(q), (BATCH,), device=q.device, generator=rng)
    last = stop[rows]
    # Draw two distinct times in the same recorded motion, without listing every pair.
    u, v, mix = torch.rand(3, BATCH, device=q.device, generator=rng)
    a, b = (u*(last+1)).long(), (v*last).long()
    b = b + (b >= a)
    i, j = torch.minimum(a, b), torch.maximum(a, b)
    if endpoint:
        i, j = torch.zeros_like(last), last
    else:
        whole = mix < 0.25
        i = torch.where(whole, 0, i)
        j = torch.where(whole, last, j)
    start, end = q[rows, i], q[rows, j]
    x = features(start, tip[rows, i], tip[rows, j], (j-i) / HZ)
    return x, end


def codebook(data):
    # Use the two redundant controls to give the alternatives stable identities.
    q, _, last = data
    wrist_curl = q[torch.arange(len(q), device=q.device), last, 3:]
    centers = wrist_curl[:MODES].clone()
    for _ in range(24):
        d = (wrist_curl[:, None] - centers).square().sum(-1)
        assignment = F.one_hot(d.argmin(-1), MODES).float()
        centers = (assignment.T @ wrist_curl) / assignment.sum(0)[:, None].clamp_min(1)
    return centers


class ReachPolicy(nn.Module):
    """One shared network predicts a displacement and a probability per motion mode."""
    def __init__(self, modes):
        super().__init__()
        self.modes = modes
        self.trunk = nn.Sequential(nn.Linear(12, 192), nn.SiLU(),
                                   nn.Linear(192, 192), nn.SiLU(),
                                   nn.Linear(192, 192), nn.SiLU())
        self.out = nn.Linear(192, modes * 6)

    def forward(self, x):
        out = self.out(self.trunk(x)).view(-1, self.modes, 6)
        return x[:, None, :5] + out[..., :5], out[..., 5]


def fit(data, centers, method, seed):
    torch.manual_seed(seed)
    device = data[0].device
    rng = torch.Generator(device=device).manual_seed(7171 + seed)
    model = ReachPolicy(MODES if method == "multi" else 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=0.00012)
    indices = torch.arange(BATCH, device=device)
    torch.cuda.synchronize()
    begin = perf_counter()
    for _ in range(STEPS):
        x, y = sample(data, rng, method == "endpoint")
        poses, logits = model(x)
        if method == "multi":
            label = (y[:, None, 3:] - centers).square().sum(-1).argmin(-1)
            pred = poses[indices, label]
            selection = 0.02 * F.cross_entropy(logits, label)
        else:
            pred, selection = poses[:, 0], 0.
        loss = (pred - y).square().sum(-1).mean() + selection
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    torch.cuda.synchronize()
    return model.eval(), perf_counter() - begin


@torch.no_grad()
def replay(arm, model, start, target, *, variants=False, feedback=True):
    """Pick a mode once, then read the current arm state at every control interval."""
    n = len(start)
    device = arm.device
    x = features(start, arm.fk(arm.controls(start))[1][:, TIP], target,
                 torch.ones(n, device=device))
    first, logits = model(x)
    order = logits.argsort(dim=1, descending=True)
    order = order if variants else order[:, :1]
    k = order.shape[1]
    prob = logits.softmax(-1).gather(1, order)
    modes = order.flatten()
    ids = torch.arange(n*k, device=device)
    goal = target.repeat_interleave(k, dim=0)
    q = start.repeat_interleave(k, dim=0)
    frames = [arm.controls(q)[:, None]]
    blocked = torch.zeros(n*k, dtype=torch.bool, device=device)
    curve = arm.phases(HZ)[0, :, 0]
    for t in range(0, HZ, STRIDE):
        if t and feedback:
            tip = arm.fk(arm.controls(q))[1][:, TIP]
            x = features(q, tip, goal, q.new_full((len(q),), (HZ-t)/HZ))
            poses, _ = model(x)
        else:
            poses = first.repeat_interleave(k, dim=0)
        command = poses[ids, modes].clamp(-1, 1)
        # Each interval follows the remaining portion of the original cubic servo law.
        progress = (curve[t+1:t+STRIDE+1] - curve[t]) / (1 - curve[t])
        move = torch.lerp(q[:, None], command[:, None], progress[None, :, None])
        a, b = arm.fk(arm.controls(move))
        hit = arm.blocked(a, b) | blocked[:, None]
        stop = (~hit).long().cumprod(1).sum(1)
        blocked |= stop < STRIDE
        path = torch.cat((q[:, None], move), 1)
        index = torch.arange(1, STRIDE+1, device=device).minimum(stop[:, None])
        actual = path[ids[:, None], index]
        frames.append(arm.controls(actual))
        q = actual[:, -1]
    distance = torch.linalg.vector_norm(arm.fk(arm.controls(q))[1][:, TIP] - goal, dim=-1)
    hit = (distance <= TOLERANCE).view(n, k)
    metrics = dict(success=hit[:, 0].float().mean().item(),
                   mae=100*distance.view(n, k)[:, 0].mean().item(),
                   blocked=blocked.view(n, k)[:, 0].float().mean().item())
    path = torch.cat(frames, dim=1).view(n, k, HZ+1, 11)
    if variants and k>1:
        motions = path[..., [2, 5]]
        gap = (motions[:, 0:1] - motions).abs().amax(dim=2)
        different = (gap[..., 0] >= 10) | (gap[..., 1] >= 15)
        metrics["distinct"] = ((hit & different).any(1) & hit[:, 0]).float().mean().item()
    return metrics, path, blocked.view(n, k), prob


def evaluate(arm, policy, test, variants, *, feedback=True):
    q, tip, _ = test
    batches = []
    metrics = {}
    for start, target in zip(q[:, 0].split(32), tip[:, -1].split(32)):
        scores, path, blocked, prob = replay(arm, policy, start, target, variants=variants, feedback=feedback)
        for key, value in scores.items():
            metrics[key] = metrics.get(key, 0.) + value * len(start) / len(q)
        batches.append((path, blocked, prob))
    return metrics, tuple(torch.cat(t).cpu() for t in zip(*batches))


def example(outputs, i, j):
    path, blocked, prob = outputs
    return dict(q=path[i, j].double().mul(1e5).round().div(1e5).tolist(),
                blocked=bool(blocked[i, j]), prob=float(prob[i, j]))


def main():
    if not torch.cuda.is_available():
        raise SystemExit("Training requires PyTorch with CUDA.")
    arm = Arm("cuda")
    begin = perf_counter()
    train = collect(arm, TRAIN, 173, full=False)
    test = collect(arm, TEST, 997, full=True)
    centers = codebook(train)
    last = train[2]
    pairs = int((last*(last+1)//2).sum())
    elapsed = perf_counter() - begin
    print(f"Recorded {TRAIN} motions, {pairs:,} possible pairs in {elapsed:.2f} s", flush=True)
    info = dict(tolerance=TOLERANCE, trainCount=TRAIN, possiblePairs=pairs, hz=HZ,
                stride=STRIDE, steps=STEPS, batch=BATCH, summary=dict(testCount=TEST),
                runs=[], examples=[], device=torch.cuda.get_device_name())
    OUT.mkdir(exist_ok=True)
    weights = dict(seed=SEEDS[0], centers=centers.cpu(), start=test[0][:, 0].cpu(),
                   targets=test[1][:, -1].cpu())
    for seed in SEEDS:
        run = dict(seed=seed)
        for method in METHODS:
            model, seconds = fit(train, centers, method, seed)
            results, playback = evaluate(arm, model, test, method == "multi")
            print(seed, method, f"{seconds:.2f} s", results, flush=True)
            run[method] = dict(seconds=seconds, **results)
            if method == "endpoint":
                # Also evaluate the exact same weights with one full-duration command.
                direct, _ = evaluate(arm, model, test, False, feedback=False)
                run["direct"] = dict(seconds=seconds, **direct)
                print(seed, "direct", direct, flush=True)
                if seed == SEEDS[0]:
                    info["summary"]["direct"] = direct
            if seed == SEEDS[0]:
                weights[method] = {k: v.cpu() for k, v in model.state_dict().items()}
                info["summary"][method] = results
                if method == "single":
                    for i in range(EXAMPLES):
                        info["examples"].append(dict(target=weights["targets"][i].tolist(),
                                                     single=example(playback, i, 0)))
                if method == "multi":
                    for i, record in enumerate(info["examples"]):
                        record["modes"] = [example(playback, i, j) for j in range(MODES)]
        info["runs"].append(run)
    info["median"] = {m: {k: statistics.median(row[m][k] for row in info["runs"])
                          for k in info["runs"][0][m]} for m in (*METHODS, "direct")}
    print(json.dumps(info["median"], indent=2))
    torch.save(weights, OUT / "paths.pt")
    raw = json.dumps(info, allow_nan=False, separators=(",", ":"))
    (OUT / "paths.js").write_text("window.PATHS=" + raw + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
