"""Record DQN videos for rotating final enemies."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from zombie_upgrade_runner.experiment import make_env, reset_low_health
from zombie_upgrade_runner.rendering import render_frame


def load_dqn_model(model_path: Path):
    try:
        from stable_baselines3 import DQN
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Recording a DQN agent requires the training dependencies. "
            "Install them with: pip install -r requirements.txt"
        ) from exc
    return DQN.load(model_path)


def record(agent: str, model_path: Path, seed: int, output: Path, duration_ms: int = 80) -> dict:
    env = make_env(seed)
    obs, _ = reset_low_health(env, seed)
    action_rng = np.random.default_rng(seed + 999)
    model = load_dqn_model(model_path) if agent == "dqn" else None
    title = "DQN Rotation Agent" if agent == "dqn" else "Random Rotation Agent"
    frames = [render_frame(env, title=title)]
    done = False
    info = {}
    while not done:
        if agent == "dqn":
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
        else:
            action = int(action_rng.integers(0, env.action_space.n))
        obs, _, terminated, truncated, info = env.step(action)
        frames.append(render_frame(env, title=title))
        done = terminated or truncated
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)
    return {
        "output_path": str(output),
        "frames": len(frames),
        "passed_gates": info.get("passed_gates", 0),
        "final_enemies_passed": info.get("final_enemies_passed", 0),
        "total_reward": env.total_reward,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["random", "dqn"], default="random")
    parser.add_argument("--model", type=Path, default=Path("models/dqn_strategy_bold.zip"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = record(args.agent, args.model, args.seed, args.output)
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
