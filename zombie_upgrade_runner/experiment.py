"""Shared experiment configuration for the final DQN version."""

from __future__ import annotations

from typing import Optional

from zombie_upgrade_runner.env import (
    HEALTH_GATE,
    POWER_GATE,
    SQUAD_GATE,
    ZombieUpgradeRunnerEnv,
)

FINAL_GATE_SCHEDULE = (
    {"step": 45, "type": POWER_GATE, "threshold": 8},
    {"step": 110, "type": HEALTH_GATE, "threshold": 11},
    {"step": 175, "type": SQUAD_GATE, "threshold": 6},
    {"step": 240, "type": POWER_GATE, "threshold": 10},
)


def make_env(seed: Optional[int] = None) -> ZombieUpgradeRunnerEnv:
    """Create the final strategic environment used for DQN training/evaluation."""

    return ZombieUpgradeRunnerEnv(
        width=6,
        height=8,
        max_steps=450,
        spawn_probability=0.5,
        gate_schedule=FINAL_GATE_SCHEDULE,
        reward_shaping=True,
        target_item_bias=True,
        strategic_mode=True,
        choice_interval=12,
        final_challenge=True,
        final_challenge_start=300,
        final_challenge_length=150,
        harmful_damage=2,
        harmful_penalty=-3.0,
        gate_fail_penalty=-20.0,
        idle_penalty_after=8,
        idle_penalty=-0.12,
        positive_item_reward=1.4,
        tradeoff_item_reward=1.8,
        multiplier_item_reward=2.0,
        seed=seed,
    )


def reset_low_health(env: ZombieUpgradeRunnerEnv, seed: Optional[int] = None) -> tuple:
    """Reset an environment using the final experiment's starting attributes.

    The final project used a lower initial health budget than the toy milestone
    environment so the agent had to actively collect health instead of simply
    waiting out early gates.
    """

    obs, info = env.reset(seed=seed)
    env.health = 4
    obs = env._get_observation()
    info = env._get_info()
    return obs, info
