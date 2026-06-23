"""Tests for the post-300 final enemy challenge."""

from __future__ import annotations

from env import HEALTH_BONUS, POWER_BONUS, ZombieUpgradeRunnerEnv


def make_env() -> ZombieUpgradeRunnerEnv:
    env = ZombieUpgradeRunnerEnv(
        max_steps=300,
        strategic_mode=True,
        final_challenge=True,
        final_challenge_start=300,
        final_challenge_length=20,
        spawn_probability=0.0,
        seed=1,
    )
    env.reset()
    return env


def test_final_challenge_starts_after_step_300() -> None:
    env = make_env()
    env.step_count = 299
    assert env._in_final_challenge() is False
    env.step(env.ACTION_STAY)
    assert env.step_count == 300
    assert env._in_final_challenge() is True


def test_final_challenge_clears_remaining_board_blocks() -> None:
    env = make_env()
    env.step_count = 300
    env.power = 99
    env.squad = 99
    env.grid[0, 0] = POWER_BONUS
    env.grid[3, 2] = HEALTH_BONUS
    env.choice_rows[2] = (POWER_BONUS, HEALTH_BONUS)

    env.step(env.ACTION_STAY)

    assert env.grid.sum() == 0
    assert env.choice_rows == {}
    assert env.final_challenge_started is True


def test_passing_final_enemy_increments_score() -> None:
    env = make_env()
    env.step_count = 300
    env.power = 4
    env.squad = 2

    _, reward, terminated, truncated, info = env.step(env.ACTION_STAY)

    assert terminated is False
    assert truncated is False
    assert reward > 2.0
    assert info["final_enemies_passed"] == 1


def test_combat_enemy_checks_power_plus_squad() -> None:
    env = make_env()
    env.step_count = 300
    env.power = 3
    env.squad = 2
    env.health = 5

    env.step(env.ACTION_STAY)

    assert env.final_enemies_passed == 1


def test_poison_enemy_checks_health() -> None:
    env = make_env()
    env.step_count = 301
    env.power = 99
    env.squad = 99
    env.health = 4

    _, reward, terminated, _, info = env.step(env.ACTION_STAY)

    assert reward < 0
    assert env.health == 3
    assert terminated is False
    assert info["final_enemies_passed"] == 0


def test_crowd_enemy_checks_squad() -> None:
    env = make_env()
    env.step_count = 302
    env.power = 99
    env.squad = 5
    env.health = 5

    env.step(env.ACTION_STAY)

    assert env.final_enemies_passed == 1


def test_failing_final_enemy_damages_health() -> None:
    env = make_env()
    env.step_count = 300
    env.power = 0
    env.squad = 1
    env.health = 5

    _, reward, terminated, _, info = env.step(env.ACTION_STAY)

    assert reward < 0
    assert env.health == 1
    assert terminated is False
    assert info["final_enemies_passed"] == 0


def test_mild_idle_penalty_after_repeated_same_lane() -> None:
    env = ZombieUpgradeRunnerEnv(
        max_steps=20,
        strategic_mode=True,
        spawn_probability=0.0,
        idle_penalty_after=2,
        idle_penalty=-0.05,
        seed=1,
    )
    env.reset()

    _, reward1, _, _, _ = env.step(env.ACTION_STAY)
    _, reward2, _, _, _ = env.step(env.ACTION_STAY)

    assert reward1 == 0.05
    assert reward2 == 0.0


def test_final_challenge_terminates_when_health_zero() -> None:
    env = make_env()
    env.step_count = 300
    env.power = 0
    env.squad = 0
    env.health = 1

    _, _, terminated, _, _ = env.step(env.ACTION_STAY)

    assert terminated is True


def test_final_challenge_truncates_after_length() -> None:
    env = make_env()
    env.step_count = 319
    env.power = 99
    env.squad = 99

    _, _, _, truncated, _ = env.step(env.ACTION_STAY)

    assert truncated is True


def run_all_tests() -> None:
    tests = [
        test_final_challenge_starts_after_step_300,
        test_final_challenge_clears_remaining_board_blocks,
        test_passing_final_enemy_increments_score,
        test_combat_enemy_checks_power_plus_squad,
        test_poison_enemy_checks_health,
        test_crowd_enemy_checks_squad,
        test_failing_final_enemy_damages_health,
        test_mild_idle_penalty_after_repeated_same_lane,
        test_final_challenge_terminates_when_health_zero,
        test_final_challenge_truncates_after_length,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")


if __name__ == "__main__":
    run_all_tests()
