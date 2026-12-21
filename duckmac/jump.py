"""Simulation-only Happy Hop evaluation and cross-entropy policy tuning."""

import argparse
import json
from pathlib import Path

import numpy as np

from duckmac.onnx_mlp import NumpyOnnxMLP
from tools.fetch_happy_hop import DEFAULT, SHA256, verify

WALK = DEFAULT.with_name("walk_flat_10k.onnx")
# Group the left and right sagittal joints. Scale offsets, never HOME itself.
GROUPS = ("hip_pitch", "knee", "ankle")
LIMIT = 0.12
STAND, HOP, RECOVER = 50, 150, 50


def adjust(actions, gains):
    out = actions.copy()
    for start in (2, 11):
        out[:, start:start + 3] *= gains
    return out


def outcomes(contact, feet, root, upright, speed, done):
    """Arrays are time-major. Reject resets, initial drops and unsupported landings."""
    ready = contact[STAND-5:STAND].all(axis=(0, 2)) & (upright[STAND-5:STAND].min(0) > 0.94)
    valid = ready & ~done.any(0) & (upright.min(0) > 0.7)
    window = slice(STAND, STAND + HOP)
    lift = feet[window] - feet[STAND-5:STAND].mean(0)
    rise = root[window, :, 2] - root[STAND-5:STAND, :, 2].mean(0)
    flight = ~contact[window].any(2) & (rise > 0.005)
    # Require two consecutive samples off the ground, not a contact flicker.
    sustained = flight[1:] & flight[:-1]
    peak = np.where(sustained, lift[1:].min(2), 0).max(0).clip(0)
    drift = np.linalg.norm(root[-1, :, :2] - root[STAND-1, :, :2], axis=1)
    landed = (contact[-10:].all((0, 2)) & (upright[-10:].min(0) > 0.94)
              & (speed[-10:].max(0) < 0.15) & (drift < 0.10))
    stable = valid & landed
    success = stable & (peak >= 0.030)
    score = np.where(stable, 1 + np.minimum(peak / 0.035, 1) + success * 6 - drift, -2.)
    return dict(score=score, success=success, stable=stable, reset=done.any(0),
                ready=ready, peak_mm=np.where(valid, 1000 * peak, 0))


def rollout(env, walk, hop, gains):
    obs, _ = env.reset()
    samples = []
    # Hand back after the first landing to avoid turning a jump into a series of bounds.
    airborne = np.zeros(env.num_envs, dtype=int)
    launched = np.zeros(env.num_envs, dtype=bool)
    finished = launched.copy()
    for step in range(STAND + HOP + RECOVER):
        action = walk(obs)
        if STAND <= step < STAND + HOP and not finished.all():
            active = ~finished
            action[active] = adjust(hop(obs[active]), np.broadcast_to(gains, (env.num_envs, 3))[active])
        (obs, _), _, done, _ = env.step(action)
        a = env.A
        if STAND - 5 <= step < STAND:
            finished |= ~(a["S_feet_found"] > 0).all(1)
            finished |= (a["S_root_quat"][:, 1:3] ** 2).sum(1) >= 0.03
        if step == STAND - 1:
            start_z = a["S_root_pos"][:, 2].copy()
        if step >= STAND:
            support = a["S_feet_found"] > 0
            airborne = np.where(support.any(1), 0, airborne + 1)
            launched |= (airborne >= 2) & (a["S_root_pos"][:, 2] > start_z + 0.005)
            finished |= launched & support.all(1)
        finished |= done
        q = a["S_root_quat"]
        samples.append((a["S_feet_found"] > 0, a["S_foot_pos"][:, :, 2].copy(),
                        a["S_root_pos"].copy(), 1 - 2 * (q[:, 1:3] ** 2).sum(1),
                        np.linalg.norm(a["S_root_linvel_w"], axis=1), done))
    return outcomes(*(np.stack(values) for values in zip(*samples)))


def simulate(n, seed, threads):
    from duckmac.env import EnvCfg, MicroduckEnv
    return MicroduckEnv(EnvCfg(num_envs=n, seed=seed, num_threads=threads,
                               flat_terrain=True, fixed_command=(0., 0., 0.),
                               zero_head_body=True, disable_pushes=True,
                               curriculum_step_override=1000000))


def train(args, walk, hop):
    rng = np.random.default_rng(args.seed)
    env = simulate(args.population * args.trials, args.seed, args.threads)
    mean, std = np.ones(3), np.full(3, 0.06)
    for generation in range(args.generations):
        gains = rng.normal(mean, std, (args.population, 3)).clip(1 - LIMIT, 1 + LIMIT)
        gains[0] = mean
        result = rollout(env, walk, hop, gains.repeat(args.trials, axis=0))
        scores = result["score"].reshape(args.population, args.trials).mean(1)
        elite = gains[scores.argsort()[-max(2, args.population // 4):]]
        mean, std = elite.mean(0), elite.std(0).clip(0.01)
        print(generation + 1, "best mean score", scores.max(), "next gains", mean, flush=True)
    return mean


def evaluate(args, walk, hop, gains):
    data = rollout(simulate(args.validation, args.seed + 1, args.threads), walk, hop, gains)
    return {key: float(values.mean()) for key, values in data.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--validation", type=int, default=64)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--trials", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generations", type=int, default=0)
    mode.add_argument("--load", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.threads, args.validation, args.trials) < 1 or args.population < 4 or args.generations < 0:
        parser.error("use positive counts, population >= 4 and generations >= 0")
    verify(DEFAULT)
    walk, hop = NumpyOnnxMLP(WALK), NumpyOnnxMLP(DEFAULT)
    report = {"sha256": SHA256, "args": vars(args), "baseline": evaluate(args, walk, hop, np.ones(3))}
    print("baseline", report["baseline"], flush=True)
    if args.load:
        saved = json.loads(args.load.read_text())
        gains = np.array([saved["gains"][k] for k in GROUPS], dtype=float)
        if (saved["sha256"] != SHA256 or gains.shape != (3,) or
                not np.all((gains >= 1 - LIMIT) & (gains <= 1 + LIMIT))):
            parser.error("incompatible policy or invalid gains")
    elif args.generations:
        gains = train(args, walk, hop)
    else:
        gains = None
    if gains is not None:
        report["gains"] = dict(zip(GROUPS, gains.tolist()))
        report["candidate"] = evaluate(args, walk, hop, gains)
        print("candidate", report["candidate"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, default=str, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
