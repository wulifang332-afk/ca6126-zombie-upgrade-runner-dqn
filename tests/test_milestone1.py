"""Automated acceptance tests for Milestone 1."""

from __future__ import annotations

import numpy as np

from env import (
    EMPTY,
    HARMFUL_ITEM,
    HEALTH_BONUS,
    POWER_BONUS,
    SQUAD_BONUS,
    ZombieUpgradeRunnerEnv,
)


def test_reset_initial_state() -> None:
    env = ZombieUpgradeRunnerEnv(seed=1)
    obs, info = env.reset()

    assert obs.shape == env.observation_space.shape
    assert env.observation_space.contains(obs)
    assert obs.shape == (56,)
    assert env.grid.shape == (8, 6)
    assert np.all(env.grid == EMPTY)
    assert info["player_x"] == 3
    assert info["power"] == 0
    assert info["health"] == 5
    assert info["squad"] == 1
    assert info["step_count"] == 0


def test_player_movement_and_boundaries() -> None:
    env = ZombieUpgradeRunnerEnv(seed=1, spawn_probability=0.0)
    env.reset()
    start_x = env.player_x

    env.step(env.ACTION_LEFT)
    assert env.player_x == start_x - 1

    env.step(env.ACTION_LEFT)
    env.step(env.ACTION_LEFT)
    env.step(env.ACTION_LEFT)
    assert env.player_x == 0

    env.step(env.ACTION_RIGHT)
    assert env.player_x == 1

    for _ in range(10):
        env.step(env.ACTION_RIGHT)
    assert env.player_x == env.width - 1


def test_items_fall_down() -> None:
    env = ZombieUpgradeRunnerEnv(seed=1, spawn_probability=0.0)
    env.reset()
    env.grid[0, 1] = POWER_BONUS

    env.step(env.ACTION_STAY)
    assert env.grid[1, 1] == POWER_BONUS
    assert env.grid[0, 1] == EMPTY


def test_collect_positive_items() -> None:
    env = ZombieUpgradeRunnerEnv(seed=1, spawn_probability=0.0)
    env.reset()
    env.grid[env.player_row - 1, env.player_x] = POWER_BONUS

    _, reward, _, _, info = env.step(env.ACTION_STAY)
    assert env.power == 1
    assert info["collected_item"] == POWER_BONUS
    assert reward == 1.45

    env.grid[env.player_row - 1, env.player_x] = HEALTH_BONUS
    _, reward, _, _, info = env.step(env.ACTION_STAY)
    assert env.health == 6
    assert info["collected_item"] == HEALTH_BONUS
    assert reward == 1.45

    env.grid[env.player_row - 1, env.player_x] = SQUAD_BONUS
    _, reward, _, _, info = env.step(env.ACTION_STAY)
    assert env.squad == 2
    assert info["collected_item"] == SQUAD_BONUS
    assert reward == 1.45


def test_collect_harmful_item_and_death() -> None:
    env = ZombieUpgradeRunnerEnv(seed=1, spawn_probability=0.0)
    env.reset()
    env.health = 1
    env.grid[env.player_row - 1, env.player_x] = HARMFUL_ITEM

    _, reward, terminated, truncated, info = env.step(env.ACTION_STAY)
    assert env.health == 0
    assert terminated is True
    assert truncated is False
    assert info["collected_item"] == HARMFUL_ITEM
    assert reward == -5.95


def test_episode_truncates_at_max_steps() -> None:
    env = ZombieUpgradeRunnerEnv(seed=1, max_steps=3, spawn_probability=0.0)
    env.reset()

    assert env.step(env.ACTION_STAY)[2:4] == (False, False)
    assert env.step(env.ACTION_STAY)[2:4] == (False, False)
    assert env.step(env.ACTION_STAY)[2:4] == (False, True)


def test_invalid_action_raises() -> None:
    env = ZombieUpgradeRunnerEnv(seed=1)
    env.reset()

    try:
        env.step(99)
    except ValueError:
        return
    raise AssertionError("Invalid action should raise ValueError")


def run_all_tests() -> None:
    tests = [
        test_reset_initial_state,
        test_player_movement_and_boundaries,
        test_items_fall_down,
        test_collect_positive_items,
        test_collect_harmful_item_and_death,
        test_episode_truncates_at_max_steps,
        test_invalid_action_raises,
    ]

    for test in tests:
        test()
        print(f"PASS {test.__name__}")


if __name__ == "__main__":
    run_all_tests()
