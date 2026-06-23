"""Zombie Upgrade Runner environment through Milestone 3.

The environment follows the Gymnasium reset/step contract. If Gymnasium is not
installed, small fallback spaces are used so local acceptance tests can still
run without extra dependencies.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ModuleNotFoundError:  # pragma: no cover - exercised when dependency is missing.
    gym = None

    class _Discrete:
        def __init__(self, n: int) -> None:
            self.n = n
            self.rng = np.random.default_rng()

        def sample(self) -> int:
            return int(self.rng.integers(0, self.n))

        def contains(self, x: object) -> bool:
            return isinstance(x, (int, np.integer)) and 0 <= int(x) < self.n

    class _Box:
        def __init__(self, low: float, high: float, shape: tuple[int, ...], dtype) -> None:
            self.low = low
            self.high = high
            self.shape = shape
            self.dtype = dtype

        def contains(self, x: object) -> bool:
            arr = np.asarray(x)
            return arr.shape == self.shape

    class _Spaces:
        Discrete = _Discrete
        Box = _Box

    spaces = _Spaces()


EMPTY = 0
POWER_BONUS = 1
HEALTH_BONUS = 2
SQUAD_BONUS = 3
HARMFUL_ITEM = 4
POWER_GATE = 5
HEALTH_GATE = 6
SQUAD_GATE = 7
RISKY_POWER_BONUS = 8
RECRUIT_BONUS = 9
POWER_MULTIPLIER = 10
HEALTH_MULTIPLIER = 11
SQUAD_MULTIPLIER = 12


ITEM_NAMES = {
    EMPTY: ".",
    POWER_BONUS: "+P",
    HEALTH_BONUS: "+H",
    SQUAD_BONUS: "+S",
    HARMFUL_ITEM: "-H",
    POWER_GATE: "GP",
    HEALTH_GATE: "GH",
    SQUAD_GATE: "GS",
    RISKY_POWER_BONUS: "RP",
    RECRUIT_BONUS: "RC",
    POWER_MULTIPLIER: "xP",
    HEALTH_MULTIPLIER: "xH",
    SQUAD_MULTIPLIER: "xS",
}


GATE_TO_ATTRIBUTE = {
    POWER_GATE: "power",
    HEALTH_GATE: "health",
    SQUAD_GATE: "squad",
}

GATE_TYPES = (POWER_GATE, HEALTH_GATE, SQUAD_GATE)


DEFAULT_GATE_SCHEDULE = (
    {"step": 25, "type": POWER_GATE, "threshold": 3},
    {"step": 50, "type": HEALTH_GATE, "threshold": 8},
    {"step": 75, "type": SQUAD_GATE, "threshold": 3},
)


class ZombieUpgradeRunnerEnv(gym.Env if gym is not None else object):
    """A small lane-based survival runner environment.

    Current scope:
    - Discrete grid.
    - Player moves left, stays, or moves right.
    - Items fall from top to bottom.
    - Player collects items on the player row.
    - Gates fall as full-row checkpoints.
    - Gate checks use power, health, or squad thresholds.
    - Attributes and rewards update.
    - Episode ends on failed gate, zero health, or max steps.
    """

    ACTION_LEFT = 0
    ACTION_STAY = 1
    ACTION_RIGHT = 2

    def __init__(
        self,
        width: int = 6,
        height: int = 8,
        max_steps: int = 100,
        spawn_probability: float = 0.5,
        gate_schedule: Optional[list[dict] | tuple[dict, ...]] = None,
        reward_shaping: bool = False,
        target_item_bias: bool = False,
        strategic_mode: bool = False,
        choice_interval: int = 8,
        final_challenge: bool = False,
        final_challenge_start: int = 300,
        final_challenge_length: int = 150,
        harmful_damage: int = 1,
        harmful_penalty: float = -1.0,
        gate_fail_penalty: float = -10.0,
        idle_penalty_after: int = 8,
        idle_penalty: float = -0.12,
        positive_item_reward: float = 1.4,
        tradeoff_item_reward: float = 1.8,
        multiplier_item_reward: float = 2.0,
        seed: Optional[int] = None,
    ) -> None:
        if width < 3:
            raise ValueError("width must be at least 3")
        if height < 3:
            raise ValueError("height must be at least 3")
        if not 0.0 <= spawn_probability <= 1.0:
            raise ValueError("spawn_probability must be in [0, 1]")

        self.width = width
        self.height = height
        self.player_row = height - 1
        self.max_steps = max_steps
        self.spawn_probability = spawn_probability
        self.gate_schedule = list(gate_schedule or DEFAULT_GATE_SCHEDULE)
        self.reward_shaping = reward_shaping
        self.target_item_bias = target_item_bias
        self.strategic_mode = strategic_mode
        self.choice_interval = choice_interval
        self.final_challenge = final_challenge
        self.final_challenge_start = final_challenge_start
        self.final_challenge_length = final_challenge_length
        self.harmful_damage = harmful_damage
        self.harmful_penalty = harmful_penalty
        self.gate_fail_penalty = gate_fail_penalty
        self.idle_penalty_after = idle_penalty_after
        self.idle_penalty = idle_penalty
        self.positive_item_reward = positive_item_reward
        self.tradeoff_item_reward = tradeoff_item_reward
        self.multiplier_item_reward = multiplier_item_reward
        self.rng = np.random.default_rng(seed)
        self.render_mode = None

        self.action_space = spaces.Discrete(3)
        self.obs_dim = self.height * self.width + 8
        self.observation_space = spaces.Box(
            low=0.0,
            high=100.0,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )

        self.grid = np.zeros((self.height, self.width), dtype=np.int32)
        self.choice_rows: dict[int, tuple[int, int]] = {}
        self.player_x = self.width // 2
        self.power = 0
        self.health = 5
        self.squad = 1
        self.max_power = 10
        self.max_health = 12
        self.max_squad = 8
        self.step_count = 0
        self.total_reward = 0.0
        self.passed_gates = 0
        self.final_enemies_passed = 0
        self.final_challenge_started = False
        self.same_lane_steps = 0
        self.last_player_x = self.player_x
        self.done = False

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> tuple[np.ndarray, dict]:
        del options
        if gym is not None:
            super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.grid.fill(EMPTY)
        self.choice_rows = {}
        self.player_x = self.width // 2
        self.power = 0
        self.health = 5
        self.squad = 1
        self.step_count = 0
        self.total_reward = 0.0
        self.passed_gates = 0
        self.final_enemies_passed = 0
        self.final_challenge_started = False
        self.same_lane_steps = 0
        self.last_player_x = self.player_x
        self.done = False
        return self._get_observation(), self._get_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self.done:
            raise RuntimeError("Episode is done. Call reset() before step().")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        action = int(action)

        reward = 0.05
        collected_item = EMPTY
        gate_event = None

        in_final_challenge = self._in_final_challenge()
        if in_final_challenge:
            if not self.final_challenge_started:
                self._start_final_challenge()
            reward += self._resolve_final_enemy()
        else:
            previous_x = self.player_x
            self._move_player(action)
            if self.player_x == previous_x:
                self.same_lane_steps += 1
            else:
                self.same_lane_steps = 0
            if self.strategic_mode and self.same_lane_steps >= self.idle_penalty_after:
                reward += self.idle_penalty
            self._move_items_down()
            self._move_choice_rows_down()
            collected_item = self._collect_player_cell()
            reward += self._reward_and_apply_item(collected_item)
            gate_reward, gate_event = self._check_player_row_gate()
            reward += gate_reward
            self._spawn_item()
            self._spawn_gate_if_due()

        self.step_count += 1
        terminated = False
        truncated = False
        if self.health <= 0:
            reward -= 5.0
            terminated = True
        elif gate_event is not None and not gate_event["passed"]:
            terminated = True
        elif self.final_challenge and self.step_count >= self.final_challenge_start + self.final_challenge_length:
            truncated = True
        elif not self.final_challenge and self.step_count >= self.max_steps:
            truncated = True

        self.done = terminated or truncated

        self.total_reward += reward
        info = self._get_info()
        info.update(
            {
                "collected_item": collected_item,
                "gate_event": gate_event,
            }
        )
        return self._get_observation(), float(reward), terminated, truncated, info

    def render(self) -> str:
        rows = []
        for row_idx in range(self.height):
            cells = []
            for col_idx in range(self.width):
                if row_idx == self.player_row and col_idx == self.player_x:
                    cells.append("A ")
                else:
                    cells.append(f"{ITEM_NAMES[int(self.grid[row_idx, col_idx])]:>2}")
            rows.append(" ".join(cells))
        stats = (
            f"step={self.step_count} "
            f"power={self.power} health={self.health} squad={self.squad} "
            f"next_gate={self._format_next_gate()} passed_gates={self.passed_gates} "
            f"reward={self.total_reward:.2f}"
        )
        return "\n".join(rows + ["-" * (self.width * 3), stats])

    def _move_player(self, action: int) -> None:
        if action == self.ACTION_LEFT:
            self.player_x = max(0, self.player_x - 1)
        elif action == self.ACTION_RIGHT:
            self.player_x = min(self.width - 1, self.player_x + 1)

    def _move_items_down(self) -> None:
        self.grid[1:, :] = self.grid[:-1, :]
        self.grid[0, :] = EMPTY

    def _collect_player_cell(self) -> int:
        if self.player_row in self.choice_rows:
            left_item, right_item = self.choice_rows.pop(self.player_row)
            item = left_item if self.player_x < self.width // 2 else right_item
            self.grid[self.player_row, :] = EMPTY
            return int(item)
        item = int(self.grid[self.player_row, self.player_x])
        self.grid[self.player_row, self.player_x] = EMPTY
        return item

    def _reward_and_apply_item(self, item: int) -> float:
        reward = 0.0
        if item == POWER_BONUS:
            self.power += 1
            reward = self.positive_item_reward
        if item == HEALTH_BONUS:
            self.health += 1
            reward = self.positive_item_reward
        if item == SQUAD_BONUS:
            self.squad += 1
            reward = self.positive_item_reward
        if item == RISKY_POWER_BONUS:
            self.power += 3
            self.health -= 1
            reward = self.tradeoff_item_reward
        if item == RECRUIT_BONUS:
            self.squad += 2
            self.power -= 1
            reward = self.tradeoff_item_reward
        if item == POWER_MULTIPLIER:
            self.power = max(self.power + 1, self.power * 2)
            reward = self.multiplier_item_reward
        if item == HEALTH_MULTIPLIER:
            self.health = max(self.health + 1, int(np.ceil(self.health * 1.5)))
            reward = self.multiplier_item_reward
        if item == SQUAD_MULTIPLIER:
            self.squad = max(self.squad + 1, self.squad * 2)
            reward = self.multiplier_item_reward
        if item == HARMFUL_ITEM:
            self.health -= self.harmful_damage
            self._clamp_attributes()
            return self.harmful_penalty
        self._clamp_attributes()
        if self.reward_shaping and item in (
            POWER_BONUS,
            HEALTH_BONUS,
            SQUAD_BONUS,
            RISKY_POWER_BONUS,
            RECRUIT_BONUS,
            POWER_MULTIPLIER,
            HEALTH_MULTIPLIER,
            SQUAD_MULTIPLIER,
        ):
            next_gate = self.get_next_gate()
            if next_gate is None:
                return 0.5
            useful = (
                (item in (POWER_BONUS, RISKY_POWER_BONUS, POWER_MULTIPLIER) and int(next_gate["type"]) == POWER_GATE)
                or (item in (HEALTH_BONUS, HEALTH_MULTIPLIER) and int(next_gate["type"]) == HEALTH_GATE)
                or (item in (SQUAD_BONUS, RECRUIT_BONUS, SQUAD_MULTIPLIER) and int(next_gate["type"]) == SQUAD_GATE)
            )
            return reward + (0.7 if useful else 0.1)
        return reward

    def _spawn_item(self) -> None:
        if np.any(np.isin(self.grid[0, :], GATE_TYPES)):
            return
        if self.strategic_mode:
            if self._should_spawn_choice_row():
                self._spawn_two_choice_items()
                return
            self._spawn_small_drop()
            return
        self._spawn_small_drop()

    def _spawn_small_drop(self) -> None:
        if self.rng.random() > self.spawn_probability:
            return
        lane = int(self.rng.integers(0, self.width))
        item_types = [POWER_BONUS, HEALTH_BONUS, SQUAD_BONUS, HARMFUL_ITEM]
        probabilities = [0.3, 0.3, 0.25, 0.15]
        if self.target_item_bias:
            probabilities = self._target_biased_item_probabilities()
        item = int(self.rng.choice(item_types, p=probabilities))
        self.grid[0, lane] = item

    def _should_spawn_choice_row(self) -> bool:
        return self.choice_interval > 0 and self.step_count > 0 and self.step_count % self.choice_interval == 0

    def _spawn_two_choice_items(self) -> None:
        left_item, right_item = self._strategic_item_pair()
        self.choice_rows[0] = (left_item, right_item)
        split = self.width // 2
        self.grid[0, :split] = left_item
        self.grid[0, split:] = right_item

    def _move_choice_rows_down(self) -> None:
        if not self.choice_rows:
            return
        moved_rows: dict[int, tuple[int, int]] = {}
        for row, choice in self.choice_rows.items():
            new_row = row + 1
            if new_row < self.height:
                moved_rows[new_row] = choice
        self.choice_rows = moved_rows

    def _strategic_item_pair(self) -> tuple[int, int]:
        next_gate = self.get_next_gate()
        gate_type = EMPTY if next_gate is None else int(next_gate["type"])
        if gate_type == POWER_GATE:
            pool = [RISKY_POWER_BONUS, POWER_BONUS, POWER_MULTIPLIER, HEALTH_BONUS, HARMFUL_ITEM]
            probs = [0.35, 0.25, 0.15, 0.15, 0.10]
        elif gate_type == HEALTH_GATE:
            pool = [HEALTH_BONUS, HEALTH_MULTIPLIER, POWER_BONUS, SQUAD_BONUS, HARMFUL_ITEM]
            probs = [0.40, 0.20, 0.15, 0.15, 0.10]
        elif gate_type == SQUAD_GATE:
            pool = [RECRUIT_BONUS, SQUAD_BONUS, SQUAD_MULTIPLIER, HEALTH_BONUS, HARMFUL_ITEM]
            probs = [0.35, 0.25, 0.15, 0.15, 0.10]
        else:
            pool = [POWER_BONUS, HEALTH_BONUS, SQUAD_BONUS, HARMFUL_ITEM]
            probs = [0.30, 0.30, 0.25, 0.15]
        first = int(self.rng.choice(pool, p=probs))
        second = int(self.rng.choice(pool, p=probs))
        if first == second and first != HARMFUL_ITEM:
            alternatives = [item for item in pool if item != first]
            second = int(self.rng.choice(alternatives))
        return first, second

    def _target_biased_item_probabilities(self) -> list[float]:
        next_gate = self.get_next_gate()
        if next_gate is None:
            return [0.3, 0.3, 0.25, 0.15]
        gate_type = int(next_gate["type"])
        if gate_type == POWER_GATE:
            return [0.55, 0.15, 0.15, 0.15]
        if gate_type == HEALTH_GATE:
            return [0.15, 0.55, 0.15, 0.15]
        if gate_type == SQUAD_GATE:
            return [0.15, 0.15, 0.55, 0.15]
        return [0.3, 0.3, 0.25, 0.15]

    def _spawn_gate_if_due(self) -> None:
        schedule_entry = self._gate_entry_for_step(self.step_count)
        if schedule_entry is None:
            return
        gate_type = int(schedule_entry["type"])
        self.grid[0, :] = gate_type

    def _gate_entry_for_step(self, step: int) -> Optional[dict]:
        for entry in self.gate_schedule:
            if int(entry["step"]) == step:
                return entry
        return None

    def _check_player_row_gate(self) -> tuple[float, Optional[dict]]:
        gate_cells = self.grid[self.player_row, np.isin(self.grid[self.player_row, :], GATE_TYPES)]
        if gate_cells.size == 0:
            return 0.0, None

        gate_type = int(gate_cells[0])
        threshold = self._threshold_for_gate_on_player_row(gate_type)
        value = self._attribute_value_for_gate(gate_type)
        passed = value >= threshold

        self.grid[self.player_row, self.grid[self.player_row, :] == gate_type] = EMPTY
        if passed:
            self.passed_gates += 1
            reward = 5.0
            if self.strategic_mode:
                reward += self._consume_gate_resource(gate_type, threshold)
        else:
            reward = self.gate_fail_penalty

        return reward, {
            "gate_type": gate_type,
            "threshold": threshold,
            "value": value,
            "passed": passed,
        }

    def _threshold_for_gate_on_player_row(self, gate_type: int) -> int:
        active_steps = [
            int(entry["step"])
            for entry in self.gate_schedule
            if int(entry["type"]) == gate_type
        ]
        expected_spawn_step = self.step_count - self.player_row
        if expected_spawn_step in active_steps:
            for entry in self.gate_schedule:
                if int(entry["step"]) == expected_spawn_step and int(entry["type"]) == gate_type:
                    return int(entry["threshold"])

        for entry in self.gate_schedule:
            if int(entry["type"]) == gate_type:
                return int(entry["threshold"])
        raise ValueError(f"No threshold found for gate type {gate_type}")

    def _attribute_value_for_gate(self, gate_type: int) -> int:
        if gate_type == POWER_GATE:
            return self.power
        if gate_type == HEALTH_GATE:
            return self.health
        if gate_type == SQUAD_GATE:
            return self.squad
        raise ValueError(f"Unknown gate type: {gate_type}")

    def _consume_gate_resource(self, gate_type: int, threshold: int) -> float:
        if gate_type == POWER_GATE:
            self.power -= max(1, threshold // 2)
        elif gate_type == HEALTH_GATE:
            self.health -= 2
        elif gate_type == SQUAD_GATE:
            self.squad -= 1
        self._clamp_attributes()
        return -0.5

    def _clamp_attributes(self) -> None:
        self.power = int(np.clip(self.power, 0, self.max_power))
        self.health = int(np.clip(self.health, 0, self.max_health))
        self.squad = int(np.clip(self.squad, 0, self.max_squad))

    def get_next_gate(self) -> Optional[dict]:
        for entry in self.gate_schedule:
            if int(entry["step"]) >= self.step_count:
                return dict(entry)
        return None

    def _format_next_gate(self) -> str:
        next_gate = self.get_next_gate()
        if next_gate is None:
            return "none"
        gate_name = ITEM_NAMES[int(next_gate["type"])]
        return f"{gate_name}>={int(next_gate['threshold'])}@{int(next_gate['step'])}"

    def _get_observation(self) -> np.ndarray:
        next_gate = self.get_next_gate()
        stats = np.array(
            [
                self.player_x,
                self.power,
                self.health,
                self.squad,
                self.step_count,
                EMPTY if next_gate is None else int(next_gate["type"]),
                0 if next_gate is None else int(next_gate["threshold"]),
                self.passed_gates,
            ],
            dtype=np.float32,
        )
        return np.concatenate([self.grid.astype(np.float32).ravel(), stats]).astype(np.float32)

    def _get_info(self) -> dict:
        next_gate = self.get_next_gate()
        return {
            "player_x": self.player_x,
            "power": self.power,
            "health": self.health,
            "squad": self.squad,
            "step_count": self.step_count,
            "next_gate": None if next_gate is None else dict(next_gate),
            "next_gate_type": EMPTY if next_gate is None else int(next_gate["type"]),
            "next_gate_threshold": 0 if next_gate is None else int(next_gate["threshold"]),
            "passed_gates": self.passed_gates,
            "final_enemies_passed": self.final_enemies_passed,
            "total_reward": self.total_reward,
        }

    def _in_final_challenge(self) -> bool:
        return self.final_challenge and self.step_count >= self.final_challenge_start

    def _start_final_challenge(self) -> None:
        self.grid.fill(EMPTY)
        self.choice_rows = {}
        self.final_challenge_started = True

    def _current_enemy_strength(self) -> int:
        enemy_index = self.step_count - self.final_challenge_start
        return 5 + enemy_index // 10

    def _current_enemy_type(self) -> str:
        enemy_index = self.step_count - self.final_challenge_start
        return ("combat", "poison", "crowd")[enemy_index % 3]

    def _current_enemy_check_value(self) -> int:
        enemy_type = self._current_enemy_type()
        if enemy_type == "combat":
            return self.power + self.squad
        if enemy_type == "poison":
            return self.health
        if enemy_type == "crowd":
            return self.squad
        raise ValueError(f"Unknown enemy type: {enemy_type}")

    def _resolve_final_enemy(self) -> float:
        strength = self._current_enemy_strength()
        check_value = self._current_enemy_check_value()
        if check_value >= strength:
            self.final_enemies_passed += 1
            return 2.0 + 0.1 * strength
        damage = max(1, strength - check_value)
        self.health -= damage
        self._clamp_attributes()
        return -2.0 * damage


if __name__ == "__main__":
    env = ZombieUpgradeRunnerEnv(seed=7)
    env.reset()
    print(env.render())
    while not env.done:
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        print()
        print(env.render())
        if terminated or truncated:
            break
