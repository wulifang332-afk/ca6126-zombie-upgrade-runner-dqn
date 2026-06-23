# Zombie Upgrade Runner DQN

A custom reinforcement-learning environment for a zombie-themed runner game. The
agent moves across six lanes, collects resources, chooses trade-off upgrades,
passes attribute gates, and then survives a rotating final enemy challenge.

This repository is a cleaned and reproducible personal-project version of the
CA6126 Reinforcement Learning final project.

![DQN agent gameplay](videos/dqn_agent_bold_seed540.gif)

## Highlights

- Custom Gymnasium-compatible environment with a lightweight fallback when
  Gymnasium is not installed.
- Strategic mechanics: attribute caps, risky upgrades, resource-consuming gates,
  useful-item reward shaping, and idle penalties.
- Final DQN model checkpoint and training metrics included.
- Reproducible random-vs-DQN showcase seed.
- Unit tests for the milestone environment, strategic mode, and final challenge.

## Final Result

The final model uses Stable-Baselines3 DQN with stronger collection incentives.
On the selected showcase seed (`540`):

| Agent | Gates passed | Final enemies passed | Reward | Steps |
| --- | ---: | ---: | ---: | ---: |
| Random | 0 | 0 | -12.35 | 53 |
| DQN | 3 | 49 | 244.42 | 356 |

## Gameplay Showcase

| Random baseline | Trained DQN agent |
| --- | --- |
| ![Random baseline gameplay](videos/random_agent_bold_seed540.gif) | ![DQN agent gameplay](videos/dqn_agent_bold_seed540.gif) |

High-resolution MP4 exports:
[random baseline](media/random_agent_bold_seed540.mp4) and
[trained DQN agent](media/dqn_agent_bold_seed540.mp4).

![Training curve](results/dqn_strategy_bold_training_curve.png)

## Project Structure

```text
zombie_upgrade_runner/       Environment, final experiment config, rendering
tests/                       Milestone, strategy, and final-challenge tests
models/                      Final trained DQN checkpoint
results/                     Training CSV, curve, and summary
videos/                      GIF demonstrations and preview image
media/                       MP4 demo exports
docs/                        Report, slides, and detailed training notes
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For lightweight environment tests only:

```bash
pip install -e ".[test]"
```

## Run Tests

```bash
python -m pytest -q
```

## Replay The Showcase

Record the random baseline:

```bash
python record_rotation_video.py \
  --agent random \
  --seed 540 \
  --output videos/random_agent_bold_seed540.gif
```

Record the trained DQN agent:

```bash
python record_rotation_video.py \
  --agent dqn \
  --model models/dqn_strategy_bold.zip \
  --seed 540 \
  --output videos/dqn_agent_bold_seed540.gif
```

## Re-train DQN

```bash
python train_dqn_strategy_rotation.py \
  --total-steps 800000 \
  --eval-freq 20000 \
  --seed 2101 \
  --model models/dqn_strategy_bold \
  --history results/dqn_strategy_bold_training.csv \
  --curve results/dqn_strategy_bold_training_curve.png
```

The shared final environment configuration lives in
`zombie_upgrade_runner/experiment.py`.

## Documentation

- Detailed Chinese training documentation:
  `docs/final-training-documentation.zh.md`
- Original course report:
  `docs/CA6126-final-project-report.pdf`
- Presentation deck:
  `docs/zombie-upgrade-runner-ca6126-final-project.pptx`

## Notes

The model checkpoint is included because it is small enough for GitHub and makes
the project immediately reproducible. The original macOS resource-fork files,
temporary zips, and duplicate submission packages were intentionally omitted.
