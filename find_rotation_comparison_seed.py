"""Find showcase seed for DQN with rotating final enemies."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    from stable_baselines3 import DQN
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Finding DQN comparison seeds requires Stable-Baselines3 and PyTorch. "
        "Install dependencies with: pip install -r requirements.txt"
    ) from exc

from zombie_upgrade_runner.experiment import make_env, reset_low_health


def run_episode(agent: str, seed: int, model: DQN | None) -> dict:
    env = make_env(seed)
    action_rng = np.random.default_rng(seed + 999)
    obs, _ = reset_low_health(env, seed)
    done = False
    total_reward = 0.0
    info = {}
    while not done:
        if agent == "dqn":
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
        else:
            action = int(action_rng.integers(0, env.action_space.n))
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    return {
        "reward": total_reward,
        "steps": info["step_count"],
        "gates": info["passed_gates"],
        "final_enemies": info["final_enemies_passed"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/dqn_strategy_bold.zip"))
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=600)
    args = parser.parse_args()
    model = DQN.load(args.model)
    best = None
    for seed in range(args.start, args.end + 1):
        random_result = run_episode("random", seed, None)
        dqn_result = run_episode("dqn", seed, model)
        score = (
            dqn_result["final_enemies"] - random_result["final_enemies"],
            dqn_result["gates"] - random_result["gates"],
            dqn_result["reward"] - random_result["reward"],
        )
        if best is None or score > best[0]:
            best = (score, seed, random_result, dqn_result)
    score, seed, random_result, dqn_result = best
    print(f"best_seed: {seed}")
    print(f"score: {score}")
    print(f"random: {random_result}")
    print(f"dqn: {dqn_result}")


if __name__ == "__main__":
    main()
