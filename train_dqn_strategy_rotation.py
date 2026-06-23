"""Train DQN after final enemy rotation update."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Training requires Stable-Baselines3 and PyTorch. "
        "Install dependencies with: pip install -r requirements.txt"
    ) from exc

from zombie_upgrade_runner.experiment import make_env, reset_low_health


def evaluate_model(model: DQN, episodes: int = 20, seed: int = 0) -> dict:
    env = make_env(seed)
    rewards, lengths, gates, enemies = [], [], [], []
    for episode in range(episodes):
        obs, _ = reset_low_health(env, seed + episode)
        done = False
        total_reward = 0.0
        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            total_reward += reward
            done = terminated or truncated
        rewards.append(total_reward)
        lengths.append(info["step_count"])
        gates.append(info["passed_gates"])
        enemies.append(info["final_enemies_passed"])
    return {
        "eval_reward": float(np.mean(rewards)),
        "eval_length": float(np.mean(lengths)),
        "eval_passed_gates": float(np.mean(gates)),
        "eval_final_enemies": float(np.mean(enemies)),
        "success_rate": float(np.mean([length >= 450 for length in lengths])),
    }


class EvalCallback(BaseCallback):
    def __init__(self, eval_freq: int, eval_episodes: int, output_csv: Path, best_model_path: Path) -> None:
        super().__init__()
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.output_csv = output_csv
        self.best_model_path = best_model_path
        self.best_score = -float("inf")
        self.rows: list[dict] = []

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq != 0:
            return True
        metrics = evaluate_model(self.model, self.eval_episodes, seed=18000 + self.num_timesteps)
        row = {"steps": self.num_timesteps, **metrics}
        score = row["eval_reward"] + 2.0 * row["eval_final_enemies"]
        if score > self.best_score:
            self.best_score = score
            self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(self.best_model_path)
            row["saved_best"] = 1
        else:
            row["saved_best"] = 0
        self.rows.append(row)
        self._save()
        print(
            f"steps={row['steps']} reward={row['eval_reward']:.3f} gates={row['eval_passed_gates']:.2f} "
            f"enemies={row['eval_final_enemies']:.1f} len={row['eval_length']:.1f}"
        )
        return True

    def _save(self) -> None:
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with self.output_csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(self.rows[0].keys()))
            writer.writeheader()
            writer.writerows(self.rows)


def plot_curve(csv_path: Path, output_path: Path) -> None:
    steps, rewards, enemies = [], [], []
    with csv_path.open("r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            steps.append(int(row["steps"]))
            rewards.append(float(row["eval_reward"]))
            enemies.append(float(row["eval_final_enemies"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1000, 560
    margin = 70
    plot_w = width - 2 * margin
    plot_h = height - 2 * margin
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((margin, margin, margin + plot_w, margin + plot_h), outline=(40, 40, 40), width=2)
    if not steps:
        image.save(output_path)
        return

    def scale_points(values):
        x_min, x_max = min(steps), max(steps)
        y_min, y_max = min(values), max(values)
        if y_min == y_max:
            y_min -= 1
            y_max += 1
        pts = []
        for x, y in zip(steps, values):
            px = margin + (x - x_min) / max(x_max - x_min, 1) * plot_w
            py = margin + plot_h - (y - y_min) / (y_max - y_min) * plot_h
            pts.append((px, py))
        return pts, y_min, y_max

    reward_pts, r_min, r_max = scale_points(rewards)
    enemy_pts, e_min, e_max = scale_points(enemies)
    if len(reward_pts) > 1:
        draw.line(reward_pts, fill=(194, 24, 91), width=3)
        draw.line(enemy_pts, fill=(0, 105, 92), width=3)
    for px, py in reward_pts:
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(194, 24, 91))
    for px, py in enemy_pts:
        draw.rectangle((px - 4, py - 4, px + 4, py + 4), fill=(0, 105, 92))
    draw.text((margin, 28), "DQN Rotating Final-Enemy Training Curve", fill=(20, 20, 20))
    draw.text((margin, height - 42), f"steps {min(steps)} to {max(steps)}", fill=(20, 20, 20))
    draw.text((margin + 520, 28), f"reward range {r_min:.1f}..{r_max:.1f}", fill=(194, 24, 91))
    draw.text((margin + 520, 50), f"enemy range {e_min:.1f}..{e_max:.1f}", fill=(0, 105, 92))
    image.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=800000)
    parser.add_argument("--eval-freq", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=2101)
    parser.add_argument("--model", type=Path, default=Path("models/dqn_strategy_bold"))
    parser.add_argument("--history", type=Path, default=Path("results/dqn_strategy_bold_training.csv"))
    parser.add_argument("--curve", type=Path, default=Path("results/dqn_strategy_bold_training_curve.png"))
    args = parser.parse_args()

    env = Monitor(make_env(args.seed))
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=7e-4,
        buffer_size=150000,
        learning_starts=6000,
        batch_size=128,
        gamma=0.995,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=2000,
        exploration_fraction=0.45,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.04,
        policy_kwargs={"net_arch": [192, 192]},
        verbose=0,
        seed=args.seed,
    )
    callback = EvalCallback(args.eval_freq, 20, args.history, args.model)
    model.learn(total_timesteps=args.total_steps, callback=callback)
    if callback.rows:
        plot_curve(args.history, args.curve)
    best_model = DQN.load(args.model)
    metrics = evaluate_model(best_model, episodes=50, seed=args.seed + 5000)
    print("Best rotating-enemy DQN checkpoint evaluation")
    for key, value in metrics.items():
        print(f"{key}: {value:.3f}")


if __name__ == "__main__":
    main()
