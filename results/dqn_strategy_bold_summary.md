# DQN Bold-Incentive Summary

## Reward Changes

To encourage the agent to collect more bonuses and avoid passive corner camping:

```text
positive_item_reward: 1.0 -> 1.4
tradeoff_item_reward: 1.2 -> 1.8
multiplier_item_reward: 1.4 -> 2.0
useful item shaping bonus: +0.7
non-useful positive item shaping bonus: +0.1
idle_penalty: -0.05 -> -0.12
idle_penalty_after: 8 steps in the same lane
```

The final challenge still rotates enemy checks:

```text
Combat: Power + Squad
Poison: Health
Crowd: Squad
```

## Training

```text
algorithm = Stable-Baselines3 DQN
total_steps = 800000
seed = 2101
model = models/dqn_strategy_bold.zip
```

## Evaluation

Compared with the previous rotating-enemy DQN, the stronger collection incentives improved aggregate performance:

```text
Previous DQN rotation:
eval_reward = 48.099
eval_length = 188.500
eval_passed_gates = 1.600
eval_final_enemies = 15.640

Bold DQN:
eval_reward = 142.799
eval_length = 259.540
eval_passed_gates = 2.160
eval_final_enemies = 30.540
```

## Fair Showcase Seed

```text
seed = 540
```

Showcase:

```text
Random: gates = 0, final_enemies = 0, reward = -12.35, steps = 53
DQN:    gates = 3, final_enemies = 49, reward = 244.42, steps = 356
```

Recommended videos:

```text
videos/random_agent_bold_seed540.gif
videos/dqn_agent_bold_seed540.gif
```

