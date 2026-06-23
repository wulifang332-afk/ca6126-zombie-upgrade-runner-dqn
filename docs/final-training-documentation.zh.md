# Zombie Upgrade Runner 最终版训练文档

本文档记录最终采用版本的游戏规则、奖励惩罚设计、训练方式、实验结果和文件说明，供组员继续开发、写报告或制作展示材料使用。

## 1. 最终采用版本

最终采用版本为：

```text
DQN Bold Incentive Version
```

该版本包含以下核心机制：

```text
1. 6-lane 横向移动
2. 小加成块和敌人随机掉落
3. 低频左右二选一升级门
4. 属性上限和属性副作用
5. 中间 gate 检查点
6. 300 步后进入最终挑战
7. 最终挑战中敌人类型轮换
8. 终局开始时清空屏幕残留方块
9. 轻微不动惩罚
10. 提高吃球/升级奖励，鼓励主动收集
```

## 2. 游戏规则设计

### 2.1 基础移动

玩家控制幸存者在 x 轴上移动。

```text
地图宽度: 6 lanes
动作空间:
0 = left
1 = stay
2 = right
```

玩家不能越界。如果已经在最左或最右，继续向外移动会停在原地。

### 2.2 属性系统

玩家有三个核心属性：

```text
Power  战斗力
Health 生命值
Squad  队伍人数
```

属性上限：

```text
Power max = 10
Health max = 12
Squad max = 8
```

设置上限的目的是避免 agent 只无脑堆单一属性。

### 2.3 小加成块和敌人

游戏过程中会随机掉落小方块：

```text
+P: Power +1
+H: Health +1
+S: Squad +1
-H: harmful enemy / damage item
```

最终版中，小加成仍然存在，目的是让 agent 需要持续移动、主动吃球、躲避伤害。

### 2.4 左右二选一升级门

除了随机掉落的小球，游戏还会低频出现左右二选一升级门。

地图宽度为 6，所以左右门完全等宽：

```text
左门: lanes 0, 1, 2
右门: lanes 3, 4, 5
```

玩家到达该行时一定会进入左门或右门，不存在“没选到”的情况。

升级门可能包含：

```text
Risky Power: Power +3, Health -1
Recruit: Squad +2, Power -1
Power x2
Health x1.5
Squad x2
普通属性加成
harmful item
```

这使得选择不再只是“吃正向道具”，而是需要考虑属性 trade-off。

## 3. 中间检查点设计

最终版使用严格中间 gate 设置：

```text
step 45:  Power >= 8
step 110: Health >= 11
step 175: Squad >= 6
step 240: Power >= 10
```

通过 gate 后会消耗资源：

```text
Power gate: Power -= max(1, threshold // 2)
Health gate: Health -= 2
Squad gate: Squad -= 1
```

如果 gate 检查失败：

```text
gate_fail_penalty = -20
episode ends
```

这个设计会迫使 agent 在前期认真积累属性，而不是只靠运气混到终局。

## 4. 终局挑战设计

### 4.1 进入终局

当 step 达到 300 后，进入 final challenge。

进入终局时会执行：

```text
清空屏幕上所有残留小球、敌人和选择门
清空 choice_rows
开始最终敌人检验
```

这样终局阶段只展示和计算最终挑战，不受前一阶段残留方块影响。

### 4.2 最终挑战长度

```text
final_challenge_start = 300
final_challenge_length = 150
```

也就是说，理论最大 episode 长度为：

```text
450 steps
```

### 4.3 敌人类型轮换

最终挑战中，每一步是一排敌人。敌人类型循环出现：

```text
Combat enemy: check Power + Squad
Poison enemy: check Health
Crowd enemy:  check Squad
```

敌人强度：

```text
strength starts at 5
strength increases by 1 every 10 enemy rows
```

通过逻辑：

```text
如果 check_value >= enemy_strength:
    final_enemies_passed += 1
    reward += 2.0 + 0.1 * strength
否则:
    Health -= max(1, enemy_strength - check_value)
    reward -= 2.0 * damage
```

最终核心指标：

```text
final_enemies_passed
```

这个指标比单纯 reward 更能说明最终 build 的强度。

## 5. 奖励和惩罚设计

### 5.1 基础存活奖励

每步基础奖励：

```text
+0.05
```

### 5.2 吃球奖励

为了鼓励 agent 更主动吃球，最终版提高了吃球奖励：

```text
positive_item_reward = 1.4
tradeoff_item_reward = 1.8
multiplier_item_reward = 2.0
```

解释：

```text
普通 +P/+H/+S: 1.4
带副作用升级，例如 RP/RC: 1.8
乘算升级，例如 Power x2: 2.0
```

### 5.3 Reward shaping

如果当前吃到的属性对下一个 gate 有用，会额外加分：

```text
useful item shaping bonus = +0.7
non-useful positive item shaping bonus = +0.1
```

例如下一个 gate 是 Power gate，则 Power 相关道具更有价值。

### 5.4 敌人/有害物惩罚

最终版加重了 harmful item 的代价：

```text
harmful_damage = 2
harmful_penalty = -3
```

这样 agent 如果不躲避敌人，会更快失败。

### 5.5 保守惩罚

为了防止 agent 长时间缩在角落不动，加入轻微 idle penalty：

```text
idle_penalty_after = 8
idle_penalty = -0.12
```

也就是说，连续 8 步留在同一 lane 后，每步扣 `0.12`。

该惩罚不算很大，目的是轻微鼓励移动，而不是强迫 agent 乱动。

## 6. 训练方式

最终采用算法：

```text
Stable-Baselines3 DQN
```

选择 DQN 的原因：

```text
1. 动作空间很小，只有 left/stay/right
2. 动作是离散的
3. DQN 在前面多轮实验中明显比 PPO 更稳定
4. PPO 在长时序和随机环境下曲线波动较大
```

训练脚本：

```text
train_dqn_strategy_rotation.py
```

最终训练命令：

```bash
python train_dqn_strategy_rotation.py ^
  --total-steps 800000 ^
  --eval-freq 20000 ^
  --seed 2101 ^
  --model models/dqn_strategy_bold ^
  --history results/dqn_strategy_bold_training.csv ^
  --curve results/dqn_strategy_bold_training_curve.png
```

主要 DQN 参数：

```text
learning_rate = 7e-4
buffer_size = 150000
learning_starts = 6000
batch_size = 128
gamma = 0.995
train_freq = 4
gradient_steps = 1
target_update_interval = 2000
exploration_fraction = 0.45
exploration_initial_eps = 1.0
exploration_final_eps = 0.04
network architecture = [192, 192]
```

训练步数：

```text
800,000 environment steps
```

评估频率：

```text
每 20,000 steps 评估一次
```

## 7. 实验结果

最终模型：

```text
models/dqn_strategy_bold.zip
```

训练结果：

```text
eval_reward = 142.799
eval_length = 259.540
eval_passed_gates = 2.160
eval_final_enemies = 30.540
```

相比之前未增强吃球奖励的 DQN：

```text
Previous DQN rotation:
eval_reward = 48.099
eval_length = 188.500
eval_passed_gates = 1.600
eval_final_enemies = 15.640

Final DQN bold:
eval_reward = 142.799
eval_length = 259.540
eval_passed_gates = 2.160
eval_final_enemies = 30.540
```

结论：

```text
提高吃球奖励和轻微加大不动惩罚后，agent 更愿意主动收集资源，
整体存活更久，通过更多 gate，并在最终挑战中通过更多敌人。
```

## 8. 展示视频

最终展示 seed：

```text
seed = 540
```

公平对比结果：

```text
Random:
gates = 0
final_enemies = 0
reward = -12.35
steps = 53

DQN:
gates = 3
final_enemies = 49
reward = 244.42
steps = 356
```

推荐视频：

```text
videos/random_agent_bold_seed540.gif
videos/dqn_agent_bold_seed540.gif
```

训练曲线：

```text
results/dqn_strategy_bold_training_curve.png
```

训练记录：

```text
results/dqn_strategy_bold_training.csv
```

## 9. 组员复现实验步骤

### 9.1 安装依赖

```bash
pip install stable-baselines3 gymnasium torch pillow pandas numpy
```

### 9.2 运行测试

```bash
python test_milestone1.py
python test_milestone2.py
python test_milestone3.py
python test_strategy_mode.py
python test_final_challenge.py
```

### 9.3 重新训练最终 DQN

```bash
python train_dqn_strategy_rotation.py --total-steps 800000 --eval-freq 20000 --seed 2101 --model models/dqn_strategy_bold --history results/dqn_strategy_bold_training.csv --curve results/dqn_strategy_bold_training_curve.png
```

### 9.4 录制最终展示视频

```bash
python record_rotation_video.py --agent random --seed 540 --output videos/random_agent_bold_seed540.gif
python record_rotation_video.py --agent dqn --model models/dqn_strategy_bold.zip --seed 540 --output videos/dqn_agent_bold_seed540.gif
```

## 10. 报告写法建议

可以在报告中这样描述最终任务：

```text
We formulate a zombie-themed runner environment where the agent must collect resources,
choose between upgrade gates, pass mid-game attribute checkpoints, and finally survive
a rotating enemy challenge. The final challenge tests different attributes, forcing the
agent to maintain a balanced build rather than optimizing only one stat.
```

中文解释：

```text
该任务不是单纯吃球，而是一个带资源构筑、属性冲突、路径选择和终局压力测试的序列决策问题。
agent 需要在前期主动收集资源并做出升级选择，才能在最终多类型敌人检验中获得高分。
```

