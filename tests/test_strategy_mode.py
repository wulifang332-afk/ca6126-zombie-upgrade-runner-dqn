"""Acceptance tests for the strategic mechanics update."""

from __future__ import annotations

import numpy as np

from env import (
    HEALTH_BONUS,
    POWER_GATE,
    RECRUIT_BONUS,
    RISKY_POWER_BONUS,
    POWER_MULTIPLIER,
    HEALTH_MULTIPLIER,
    SQUAD_MULTIPLIER,
    SQUAD_GATE,
    ZombieUpgradeRunnerEnv,
)


def test_risky_power_has_side_effect_and_caps() -> None:
    env = ZombieUpgradeRunnerEnv(seed=1, spawn_probability=0.0, strategic_mode=True)
    env.reset()
    env.power = 9
    env.health = 5
    env.grid[env.player_row - 1, env.player_x] = RISKY_POWER_BONUS

    env.step(env.ACTION_STAY)

    assert env.power == env.max_power
    assert env.health == 4


def test_recruit_bonus_trades_power_for_squad() -> None:
    env = ZombieUpgradeRunnerEnv(seed=1, spawn_probability=0.0, strategic_mode=True)
    env.reset()
    env.power = 2
    env.squad = 1
    env.grid[env.player_row - 1, env.player_x] = RECRUIT_BONUS

    env.step(env.ACTION_STAY)

    assert env.power == 1
    assert env.squad == 3


def test_two_choice_row_spawns_as_full_left_right_doors() -> None:
    env = ZombieUpgradeRunnerEnv(seed=2, strategic_mode=True, choice_interval=1)
    env.reset()

    env.step(env.ACTION_STAY)
    env.step(env.ACTION_STAY)

    assert 0 in env.choice_rows
    left_item, right_item = env.choice_rows[0]
    split = env.width // 2
    assert np.all(env.grid[0, :split] == left_item)
    assert np.all(env.grid[0, split:] == right_item)
    assert split == env.width - split
    assert np.count_nonzero(env.grid[0, :]) == env.width


def test_full_choice_row_forces_left_or_right_selection() -> None:
    env = ZombieUpgradeRunnerEnv(seed=1, spawn_probability=0.0, strategic_mode=True)
    env.reset()
    env.choice_rows[env.player_row - 1] = (RISKY_POWER_BONUS, RECRUIT_BONUS)
    split = env.width // 2
    env.grid[env.player_row - 1, :split] = RISKY_POWER_BONUS
    env.grid[env.player_row - 1, split:] = RECRUIT_BONUS
    env.player_x = 0

    _, _, _, _, info = env.step(env.ACTION_STAY)

    assert info["collected_item"] == RISKY_POWER_BONUS
    assert env.power == 3
    assert env.health == 4


def test_small_drops_still_spawn_between_choice_rows() -> None:
    env = ZombieUpgradeRunnerEnv(
        seed=4,
        strategic_mode=True,
        choice_interval=99,
        spawn_probability=1.0,
    )
    env.reset()

    env.step(env.ACTION_STAY)

    assert 0 not in env.choice_rows
    assert np.count_nonzero(env.grid[0, :]) == 1


def test_choice_rows_are_lower_frequency_than_small_drops() -> None:
    env = ZombieUpgradeRunnerEnv(
        seed=5,
        strategic_mode=True,
        choice_interval=4,
        spawn_probability=1.0,
    )
    env.reset()

    for _ in range(4):
        env.step(env.ACTION_STAY)
    assert 0 not in env.choice_rows

    env.step(env.ACTION_STAY)
    assert 0 in env.choice_rows


def test_gate_pass_consumes_resource() -> None:
    env = ZombieUpgradeRunnerEnv(
        seed=1,
        spawn_probability=0.0,
        strategic_mode=True,
        gate_schedule=[{"step": 0, "type": POWER_GATE, "threshold": 3}],
    )
    env.reset()
    env.power = 4
    env.grid[env.player_row - 1, :] = POWER_GATE

    _, reward, terminated, _, info = env.step(env.ACTION_STAY)

    assert terminated is False
    assert info["gate_event"]["passed"] is True
    assert env.power == 3
    assert reward == 4.55


def test_health_and_squad_caps_hold_after_items() -> None:
    env = ZombieUpgradeRunnerEnv(seed=1, spawn_probability=0.0, strategic_mode=True)
    env.reset()
    env.health = env.max_health
    env.grid[env.player_row - 1, env.player_x] = HEALTH_BONUS
    env.step(env.ACTION_STAY)
    assert env.health == env.max_health

    env.squad = env.max_squad - 1
    env.power = 0
    env.grid[env.player_row - 1, env.player_x] = RECRUIT_BONUS
    env.step(env.ACTION_STAY)
    assert env.squad == env.max_squad
    assert env.power == 0


def test_squad_gate_consumes_squad() -> None:
    env = ZombieUpgradeRunnerEnv(
        seed=1,
        spawn_probability=0.0,
        strategic_mode=True,
        gate_schedule=[{"step": 0, "type": SQUAD_GATE, "threshold": 3}],
    )
    env.reset()
    env.squad = 4
    env.grid[env.player_row - 1, :] = SQUAD_GATE

    env.step(env.ACTION_STAY)

    assert env.squad == 3


def test_multiplier_items_apply_and_clamp() -> None:
    env = ZombieUpgradeRunnerEnv(seed=1, spawn_probability=0.0, strategic_mode=True)
    env.reset()
    env.power = 3
    env.grid[env.player_row - 1, env.player_x] = POWER_MULTIPLIER
    env.step(env.ACTION_STAY)
    assert env.power == 6

    env.health = 8
    env.grid[env.player_row - 1, env.player_x] = HEALTH_MULTIPLIER
    env.step(env.ACTION_STAY)
    assert env.health == 12

    env.squad = 5
    env.grid[env.player_row - 1, env.player_x] = SQUAD_MULTIPLIER
    env.step(env.ACTION_STAY)
    assert env.squad == env.max_squad


def run_all_tests() -> None:
    tests = [
        test_risky_power_has_side_effect_and_caps,
        test_recruit_bonus_trades_power_for_squad,
        test_two_choice_row_spawns_as_full_left_right_doors,
        test_full_choice_row_forces_left_or_right_selection,
        test_small_drops_still_spawn_between_choice_rows,
        test_choice_rows_are_lower_frequency_than_small_drops,
        test_gate_pass_consumes_resource,
        test_health_and_squad_caps_hold_after_items,
        test_squad_gate_consumes_squad,
        test_multiplier_items_apply_and_clamp,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")


if __name__ == "__main__":
    run_all_tests()
