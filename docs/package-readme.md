# Final DQN Bold Package

This package contains only the final selected version of the project.

## Main Documentation

Read first:

```text
FINAL_DQN_BOLD_TRAINING_DOCUMENTATION.md
```

## Final Model

```text
models/dqn_strategy_bold.zip
```

## Final Training Results

```text
results/dqn_strategy_bold_training.csv
results/dqn_strategy_bold_training_curve.png
results/dqn_strategy_bold_summary.md
```

## Final Videos

```text
videos/random_agent_bold_seed540.gif
videos/dqn_agent_bold_seed540.gif
```

## Re-train

```bash
python train_dqn_strategy_rotation.py --total-steps 800000 --eval-freq 20000 --seed 2101 --model models/dqn_strategy_bold --history results/dqn_strategy_bold_training.csv --curve results/dqn_strategy_bold_training_curve.png
```

## Re-record Videos

```bash
python record_rotation_video.py --agent random --seed 540 --output videos/random_agent_bold_seed540.gif
python record_rotation_video.py --agent dqn --model models/dqn_strategy_bold.zip --seed 540 --output videos/dqn_agent_bold_seed540.gif
```

