# Deadlock win probability

How much is a 10,000-soul lead worth at 10 minutes? What about at 30 minutes?
We estimate each team's chance of winning at any point in a Deadlock replay.

[Boon](https://github.com/pnxenopoulos/boon) turns a `.dem` file into a series of
game states. This repository trains and compares three models on those states.
To explore a replay in your browser, visit [deadlock.nyc](https://deadlock.nyc).

## Supported models

| Model | How it reads the game | When to use it |
| --- | --- | --- |
| [GLM](docs/guide.md#in-play-replay-glm) | Logistic regression on the draft and team differences in souls, living heroes, objectives, buffs and zipline control. | See how much each advantage contributes to a prediction. |
| [Graph transformer](docs/guide.md#graph-transformer) | Models players, objectives and ziplines through their positions, teams and connections. | Capture spatial relationships that team totals leave out. |
| [KumoTabular](docs/guide.md#kumotabular) | Uses one row of team stats per tick and examples from training matches. | Test how much hero lineups and items add to team stats. |

## How to read a prediction

- **Predict without hindsight.** Models see both teams’ recorded state through
  the sampled tick. We use the eventual winner to train and evaluate them.
- **Check calibration on unseen matches.** When a model gives Archmother a 70%
  chance, we want Archmother to win about 7 in 10 such games. We keep all
  snapshots from a match in the same training, validation or test split.
- **Interpret swings in context.** A jump from 55% to 65% after a Walker falls
  reflects everything that changed between snapshots. The fight may also have
  cost the defending team three heroes.

## Score a replay

Save the files from a [replay-trained release](https://github.com/pnxenopoulos/deadlock-win-prob/releases)
in `model/` and choose an unpaused tick from your replay. From the repository
root, run `uv run --locked python` with Python 3.14+ and paste the example.
For Kumo, use `uv run --locked --extra tabular python`.

```python
from boon import Demo
from dwp import WinProbabilityModel

demo = Demo("match.dem", preload=False)
model = WinProbabilityModel.load("model")
state = model.state_from_demo(demo, tick=40960)
print(model.predict(state))
```

All three models return a Polars DataFrame with one row per game state and
two probabilities, `hidden_king` and `archmother`, that sum to one.

See the [model guide](docs/guide.md) for replay preparation, training and evaluation,
or [release a model with GitHub Actions](docs/guide.md#release-a-model-on-github-actions).

## Lobby rank filters

The [release workflows](docs/guide.md#rank-selection) filter matches by the lobby’s
`average_badge`. Set `min_rank` and `max_rank` to a rank name or an exact badge ID.
Both bounds are inclusive. For example, `Phantom` through `Ascendant` selects
Phantom I (`91`) through Ascendant VI (`106`).

| Tier | Rank | I | II | III | IV | V | VI |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Obscurus (badge `0`) | — | — | — | — | — | — |
| 1 | Initiate | 11 | 12 | 13 | 14 | 15 | 16 |
| 2 | Seeker | 21 | 22 | 23 | 24 | 25 | 26 |
| 3 | Acolyte | 31 | 32 | 33 | 34 | 35 | 36 |
| 4 | Sentinel | 41 | 42 | 43 | 44 | 45 | 46 |
| 5 | Mystic | 51 | 52 | 53 | 54 | 55 | 56 |
| 6 | Ritualist | 61 | 62 | 63 | 64 | 65 | 66 |
| 7 | Emissary | 71 | 72 | 73 | 74 | 75 | 76 |
| 8 | Oracle | 81 | 82 | 83 | 84 | 85 | 86 |
| 9 | Phantom | 91 | 92 | 93 | 94 | 95 | 96 |
| 10 | Ascendant | 101 | 102 | 103 | 104 | 105 | 106 |
| 11 | Eternus | 111 | 112 | 113 | 114 | 115 | 116 |

Leave both fields blank to skip rank filtering, including lobbies with missing
badges. Use `0`–`116` for all known badges, `11`–`116` for ranked badges only,
or `0`–`0` for Obscurus (unranked) only. The match mode filter still applies.
