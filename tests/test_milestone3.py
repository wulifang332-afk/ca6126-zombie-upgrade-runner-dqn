"""Automated acceptance tests for Milestone 3 Gymnasium-style API."""

from __future__ import annotations

import numpy as np

from env import ZombieUpgradeRunnerEnv


def test_spaces_exist_and_match_observation() -> None:
    env = ZombieUpgradeRunnerEnv(seed=1)
    obs, info = env.reset()

    assert env.action_space.n == 3
    assert obs.dtype == np.float32
    assert obs.shape == env.observation_space.shape
    assert env.observation_space.contains(obs)
    assert isinstance(info, dict)


def test_step_returns_gymnasium_five_tuple() -> None:
    env = ZombieUpgradeRunnerEnv(seed=1, spawn_probability=0.0)
    env.reset()

    result = env.step(env.action_space.sample())

    assert isinstance(result, tuple)
    assert len(result) == 5
    obs, reward, terminated, truncated, info = result
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)


def test_terminated_and_truncated_are_separate() -> None:
    truncated_env = ZombieUpgradeRunnerEnv(seed=1, max_steps=1, spawn_probability=0.0)
    truncated_env.reset()
    _, _, terminated, truncated, _ = truncated_env.step(truncated_env.ACTION_STAY)
    assert terminated is False
    assert truncated is True

    terminated_env = ZombieUpgradeRunnerEnv(seed=1, spawn_probability=0.0)
    terminated_env.reset()
    terminated_env.health = 0
    _, _, terminated, truncated, _ = terminated_env.step(terminated_env.ACTION_STAY)
    assert terminated is True
    assert truncated is False


def test_can_run_multiple_episodes_with_sampled_actions() -> None:
    env = ZombieUpgradeRunnerEnv(seed=3, max_steps=5)

    for _ in range(3):
        obs, _ = env.reset()
        assert env.observation_space.contains(obs)
        done = False
        while not done:
            obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs)
            done = terminated or truncated


def run_all_tests() -> None:
    tests = [
        test_spaces_exist_and_match_observation,
        test_step_returns_gymnasium_five_tuple,
        test_terminated_and_truncated_are_separate,
        test_can_run_multiple_episodes_with_sampled_actions,
    ]

    for test in tests:
        test()
        print(f"PASS {test.__name__}")


if __name__ == "__main__":
    run_all_tests()
