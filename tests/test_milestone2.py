"""Automated acceptance tests for Milestone 2 gate mechanics."""

from __future__ import annotations

import numpy as np

from env import (
    EMPTY,
    HEALTH_GATE,
    POWER_GATE,
    SQUAD_GATE,
    ZombieUpgradeRunnerEnv,
)


def make_env(gate_schedule):
    env = ZombieUpgradeRunnerEnv(
        seed=1,
        spawn_probability=0.0,
        max_steps=50,
        gate_schedule=gate_schedule,
    )
    env.reset()
    return env


def test_observation_contains_next_gate() -> None:
    env = make_env([{"step": 3, "type": POWER_GATE, "threshold": 2}])
    _, info = env.reset()

    assert info["next_gate_type"] == POWER_GATE
    assert info["next_gate_threshold"] == 2
    assert info["passed_gates"] == 0


def test_gate_spawns_as_full_row_checkpoint() -> None:
    env = make_env([{"step": 0, "type": POWER_GATE, "threshold": 1}])

    env.step(env.ACTION_STAY)

    assert np.all(env.grid[0, :] == POWER_GATE)


def test_power_gate_passes_when_threshold_met() -> None:
    env = make_env([{"step": 0, "type": POWER_GATE, "threshold": 1}])
    env.power = 1
    env.grid[env.player_row - 1, :] = POWER_GATE

    _, reward, terminated, truncated, info = env.step(env.ACTION_STAY)

    assert terminated is False
    assert truncated is False
    assert info["gate_event"] == {
        "gate_type": POWER_GATE,
        "threshold": 1,
        "value": 1,
        "passed": True,
    }
    assert info["passed_gates"] == 1
    assert reward == 5.05
    assert np.all(env.grid[env.player_row, :] == EMPTY)


def test_power_gate_fails_when_threshold_not_met() -> None:
    env = make_env([{"step": 0, "type": POWER_GATE, "threshold": 2}])
    env.power = 1
    env.grid[env.player_row - 1, :] = POWER_GATE

    _, reward, terminated, truncated, info = env.step(env.ACTION_STAY)

    assert terminated is True
    assert truncated is False
    assert info["gate_event"]["passed"] is False
    assert info["gate_event"]["value"] == 1
    assert info["gate_event"]["threshold"] == 2
    assert reward == -9.95


def test_health_and_squad_gates_use_correct_attributes() -> None:
    health_env = make_env([{"step": 0, "type": HEALTH_GATE, "threshold": 5}])
    health_env.health = 5
    health_env.grid[health_env.player_row - 1, :] = HEALTH_GATE
    *_, health_info = health_env.step(health_env.ACTION_STAY)
    assert health_info["gate_event"]["passed"] is True
    assert health_info["gate_event"]["value"] == 5

    squad_env = make_env([{"step": 0, "type": SQUAD_GATE, "threshold": 2}])
    squad_env.squad = 1
    squad_env.grid[squad_env.player_row - 1, :] = SQUAD_GATE
    *_, squad_info = squad_env.step(squad_env.ACTION_STAY)
    assert squad_info["gate_event"]["passed"] is False
    assert squad_info["gate_event"]["value"] == 1


def test_next_gate_advances_after_schedule_step() -> None:
    env = make_env(
        [
            {"step": 0, "type": POWER_GATE, "threshold": 1},
            {"step": 3, "type": HEALTH_GATE, "threshold": 6},
        ]
    )

    assert env.get_next_gate()["type"] == POWER_GATE
    env.step(env.ACTION_STAY)
    assert env.get_next_gate()["type"] == HEALTH_GATE


def run_all_tests() -> None:
    tests = [
        test_observation_contains_next_gate,
        test_gate_spawns_as_full_row_checkpoint,
        test_power_gate_passes_when_threshold_met,
        test_power_gate_fails_when_threshold_not_met,
        test_health_and_squad_gates_use_correct_attributes,
        test_next_gate_advances_after_schedule_step,
    ]

    for test in tests:
        test()
        print(f"PASS {test.__name__}")


if __name__ == "__main__":
    run_all_tests()
