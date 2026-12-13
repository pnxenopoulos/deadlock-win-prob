# Deadlock win probability with hero drafts

The event-based GLM is the more promising research model for interpreting the value of an extra living hero. It estimates P(Archmother wins) from the twelve draft picks and the current differences between the teams in living heroes, net worth, mean level, surviving Walkers, and surviving Shrines.

## How the model works

- A ridge-logistic draft model learns 44 hero weights jointly from 9,613 completed ranked Normal training matches in the event-based experiment. Each match supplies one row and its winner. A hero's column is +1 for an Archmother pick, −1 for a Hidden King pick, and 0 otherwise. The draft contribution is the sum of Archmother's six hero weights minus the sum of Hidden King's six. Centering the weights sets the average hero to zero and preserves every six-against-six comparison. All twelve picks remain fixed through deaths and respawns. An unseen hero has weight zero. An incomplete draft contributes zero.
- Both fits fix the side intercept at zero during training. Equal state and draft strength give exactly 50% at any game time. Swapping both lineups and all team statistics reverses the log-odds and exchanges the two teams' probabilities.
- The match-state GLM uses the draft contribution as a fixed offset. State effects add to log-odds. Each state coefficient is bounded below by zero. The early and late coefficients for net worth and living heroes blend linearly between game minutes 10 and 30. Equal and opposite changes to either side have equal and opposite log-odds effects.
- Hero coefficients capture associations in the sampled matches. The fit includes neither player skill nor hero-pair interactions. For example, substituting Abrams for Mo & Krill in an otherwise legal Archmother lineup moves a 50% estimate to 53.35% in this fit.

## Event-based experiment

The public match-player data contains timestamped player stats, deaths, respawns, and objective events. We reconstructed player state at the shared pre-victory stat times. Death duration is used only to determine whether a respawn had already happened at the snapshot. The feature vector contains the living count. Future countdowns and final match duration are excluded. Elapsed time in this experiment is game time.

The sample contains 13,734 ranked matches from November 30 through December 3, 2026, after requiring a complete draft and twelve player stat lines per retained snapshot. Starting times determine the chronological partition of 9,613 training matches, 2,060 validation matches, and 2,061 test matches. Every match has equal total weight within fitting and scoring. Both the draft and state coefficients use only training matches. Regularization and the time dependence of the state effects were selected on validation matches.

| Model | Test log loss | Brier score | 10-bin calibration error |
| --- | ---: | ---: | ---: |
| Draft and game state | 0.5444 | 0.1865 | 0.0148 |
| Refit without hero picks | 0.5612 | 0.1935 | 0.0154 |
| Refit without living counts | 0.5464 | 0.1872 | 0.0153 |

The test set contains 17,910 snapshots. The earlier fit estimated a side intercept of −0.0540 and scored 0.5454 log loss on these same matches. With the neutral map constraint it scored 0.5444. In paired match bootstraps, the 95% interval for the reduction in log loss was 0.0097–0.0235 from including the draft and 0.0011–0.0028 from including living counts. Keeping the full model’s time parameters and regularization for both ablations gave log losses of 0.5612 and 0.5464.

| Archmother improvement from a 50% estimate | Minute 8 | Minute 20 | Minute 35 |
| --- | ---: | ---: | ---: |
| One additional living hero | 50.00% | 52.03% | 54.04% |
| 5,000 more team net worth | 52.63% | 53.16% | 53.70% |

These are single-feature changes with the draft and all other inputs held fixed. The early living-count coefficient reached its lower bound. Median recorded death duration was 11 seconds before minute 10 and 84 seconds from minute 30 onward. At the sampled timestamps, the teams differed in living count 29% of the time before minute 10 and 74% from minute 30 onward. The historical stat cadence is three to five minutes, so it covers only a fraction of brief early fights. Sweeps over all 119,164 snapshots verified the signed direction of every constrained input for both sides.

## Replay comparison

The first prototype used the 2,048 snapshots distributed with Kumo v1.2.0. Only 988 rows contained six observed picks for both sides. We used an independent set of 38,378 full historical drafts to fit the draft contribution. A further 24 December ranked replays served for model selection, and 32 additional replays supplied 512 test snapshots. Full drafts for these replays came from match rosters. The test games all used build 10932. [Kumo v1.2.0 release](https://github.com/pnxenopoulos/deadlock-win-prob/releases/tag/model/kumo-win/v1.2.0)

| Model on the same 32 replays | Log loss | Brier score |
| --- | ---: | ---: |
| Replay-trained GLM with drafts | 0.5125 | 0.1722 |
| Replay-trained GLM without drafts | 0.5276 | 0.1775 |
| Released Kumo | 0.5242 | 0.1752 |
| Kumo supplied with full rosters | 0.5241 | 0.1752 |
| Event-trained GLM applied to replay features | 0.5573 | 0.1826 |

The replay-trained GLM gave living count zero direct weight at all times. In a tied five-alive state with a real draft, a full-health respawn increased its forecast from 41.91% to 42.17% through team health alone. The event-trained GLM has a larger late-game response. Its transfer to the replay pipeline needs more validation. Replay features use active recording time and observed player aggregates, while the historical model uses game time and event-reconstructed living counts. On these 32 matches the paired 95% log-loss difference interval against Kumo includes zero for both GLMs. A head-to-head evaluation with matched clocks, death events, and complete rosters would be the next test before deployment.

## Local files and reproduction

The portable event-based model is in [models/glm-win/v1.0.0](../models/glm-win/v1.0.0). The [training and release instructions](../README.md#in-play-replay-glm) describe its input schema and versioned assets. To repeat the research comparisons with the original study cache in `runs/glm-investigation/`, run the following commands from the repository root.

```sh
uv run --locked --extra glm python experiments/investigate_manpower.py runs/glm-investigation
uv run --locked --extra glm --extra tabular python experiments/investigate_glm.py runs/glm-investigation
```

To inspect an event-based prediction, provide one row per state with game-clock `elapsed_seconds`, fixed `archmother_lineup` and `hidden_king_lineup` lists of six hero IDs, and each side’s `alive`, `gold_net_worth`, `mean_level`, `walker_standing`, and `shrine_standing` columns prefixed with its team name.

```python
import json
from pathlib import Path
from dwp.ml.glm import WinGLM

model = WinGLM(**json.loads(Path("runs/glm-investigation/event-glm-model.json").read_text()))
probabilities = model.predict(states)
log_odds_by_feature = model.contributions(states)
```
