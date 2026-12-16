# Deadlock win probability guide

Run the examples from the repository root with Python 3.14+ and uv.
See the [project overview](../README.md) for a comparison of the models.

- [Predict from a Boon replay](#predict-from-a-boon-replay)
- [Prepare replays](#prepare-replays)
- [GLM](#in-play-replay-glm)
- [Graph transformer](#graph-transformer)
- [KumoTabular](#kumotabular)
- [Evaluate calibration](#evaluate-calibration)
- [Release a model on GitHub Actions](#release-a-model-on-github-actions)
- [Export a graph model to ONNX](#onnx-export-and-model-releases)

## Predict from a Boon replay

The three replay model families share one Python interface. Pass a local
release directory to `WinProbabilityModel.load`. A graph training directory
or a standalone `.pt` checkpoint also works. Install the `tabular` extra for
Kumo. The GLM only needs the `glm` extra for training.

```python
from boon import Demo
from dwp import GameState, WinProbabilityModel

demo = Demo("match.dem", preload=False)
model = WinProbabilityModel.load("replay-glm")
state = GameState.from_demo(demo, tick=40960)
print(model.predict(state))  # One Polars row with hidden_king and archmother.
```

`GameState.from_demo` samples an exact tick, raising `ValueError` if the tick
is unavailable or paused. It includes wave and GLM features by default, so
Boon may fetch catalogs. The same state can be passed to multiple models.
For a graph trained with catalog features, supply the matching `data_version`.
`GraphSnapshot` remains an alias of `GameState`.

Use `model.state_from_demo(demo, tick=40960)` to extract only the inputs
needed by the loaded model. For multiple ticks, sample once and pass an
iterable to `predict`. Output rows follow input order.

```python
end = demo.game_over_tick
states = model.iter_states(demo, every=4096, end_tick=end - 1 if end else None)
scores = model.predict((s for s in states if s.players.height), batch_size=4)
```

The [event-trained GLM v1.0.0](../models/glm-win/v1.0.0) uses a different
clock and input schema. Use `load_glm_model` with game-clock rows for that release.

## Prepare replays

Manifest requests and replay downloads identify this project
with `User-Agent: deadlock-win-prob (+https://github.com/pnxenopoulos/deadlock-win-prob)`.

`dwp.data.deadlock_api` loads data from deadlock-api:

- `load_latest_match_salts()` loads the current match salts Parquet snapshot.
- `load_recent_matches(days=7)` returns unique `match_id`, `winning_team` pairs for
  TeamWin outcomes, defaulting to Ranked and Normal. Mode filters accept enum names.
  The day window uses file build times in UTC; files may contain older matches.
- Optional `min_rank` and `max_rank` are inclusive lobby badge IDs. For example,
  `load_recent_matches(days=7, min_rank=91, max_rank=106)` selects Phantom I
  through Ascendant VI before applying the candidate limit.

`dwp.data.replays` constructs replay URLs, selects matches, and downloads replays:

```python
from dwp.data.deadlock_api import load_latest_match_salts, load_recent_matches
from dwp.data.replays import add_replay_urls, select_replays

matches = load_recent_matches(days=7)
replays = add_replay_urls(load_latest_match_salts())
selected = select_replays(
    replays,
    match_ids=matches["match_id"].to_list(),
    sample_size=100,
    seed=42,
)
```

`selected` contains only `match_id` and `replay_url`, with one known URL per match.
Omit `sample_size` to select every matching replay. Sampling uses at most the number
of available matches, without replacement; `seed` makes the sample reproducible.

Use `dwp.data.replays.download_replay(replay_url, session=None)` to download and decompress a replay into bytes. Pass a `requests.Session` to reuse connections; the default uses `requests.get`.

Missing cluster IDs or replay salts produce null URLs. Source winner labels are
preserved, including occasional Spectator values on TeamWin rows.

Parse a replay URL with [Boon](https://boon.readthedocs.io/en/latest/api.html) using
an automatically cleaned temporary `.dem` file:

```python
from dwp.data.replays import load_replay

demo = load_replay(selected["replay_url"][0])
demo.load("kills", "damage")
kills = demo.kills  # Polars DataFrame.
```

`load_replay(url, session=None, preload=False)` returns a `boon.Demo`. Pass a
`requests.Session` to reuse connections or `preload=True` to load combat datasets
immediately. Boon retains the file's memory mapping for later dataset loads.

### Sample game states

`dwp.graphs.snapshots` samples a Boon `Demo` into `GameState` objects.

```python
from dwp.graphs.snapshots import iter_graphs

graphs = iter_graphs(demo, every=128, start_tick=1000, end_tick=20000)
graph = next(graphs)
players = graph.players
nodes = graph.nodes
edges = graph.edges
```

Each graph retains separate Polars feature tables:

| Table | Features |
| --- | --- |
| `global_info` | Pause-adjusted recording time, observed mid-boss alive state, recorded next-mid-boss timer. |
| `players` | Account/hero/team, XYZ, health/max health/barrier, alive/respawn state, level, souls/economy, recorded cooldown fields, and current upgrade tokens. |
| `objectives` | Type, lane, team, health/max health, XYZ, patron phase, destruction flag, and entity lifetime. |
| `ziplines` | Full node handle, lane, XYZ, control team, connections, capturability, and recorded cumulative distance. |

`nodes` provides the shared node index. `edges` materializes every directed pair
except self-loops, with source/target types and teams, team-relation labels, and
3D distance. Global-node distances are null. Complete edge tables grow as
N * (N - 1), so consume the iterator and edge tables one graph at a time.
Zipline connections remain available as features alongside the complete edges.

Sampling follows Boon's tick stride, anchored to the first recorded tick; windows
are inclusive. Paused ticks and ticks without known pause state are skipped
before graph construction and optional stat enrichment; `is_paused` is not a
model input. Objectives use backward as-of observations, retaining destroyed
objectives and distinguishing reused entity slots by serial. Zipline presence and
control use Boon's causal snapshots. Final winners and future event state are
excluded from features. Each player carries `team_num`: 2 is Hidden King and
3 is Archmother; missing teams stay null. Teams enter the model through a separate
categorical embedding and its team-aware attention/readout, rather than the numeric
feature list. Unknown or ambiguous player accounts receive frame-local node IDs rather than false
cross-tick identities.

Pass an explicit matching boon-data `data_version` to classify `item_ids` and add
per-player `baseline_stats`; `baseline_stats=()` selects item classification only.
These queries can download that catalog. Without a version, both columns are null
and the original `upgrade_ids` remain available: these tokens mix items and
abilities. Calculated stats retain their units, status, and diagnostics; unresolved
values stay null. Boon's baseline includes owned passive items and permanent
bonuses, rather than only untouched hero stats.

`respawn_time` and `next_midboss` preserve Boon's raw recorded timers, without
assuming they are countdowns. `elapsed_seconds` uses only the tick rate and pauses
before the current tick, without dividing by final match duration. Boon's
`match_time_seconds` reconstructs a pregame offset using game-over information,
so it is excluded from graph/model features and sampling decisions. It is used
only for post-inference display labels in the prediction table, where unavailable
match clocks stay null. An unobserved mid-boss state stays null.

For direct snapshot and encoder calls, set `wave_pressure=True` in
`iter_graphs()` and `GraphEncoder.fit()` to use team and lane wave features.
Useful next features include ability and item cooldowns, urn and Rift state,
and team-specific visibility. Player
level/economy/barriers and objective phase/max health are already retained. These
graphs describe the recorded replay state; a team-view model would also need
explicit observation masks.

### Select matches and label snapshots

`dwp.data.preparation` loads recent candidates and salts, then constructs URLs
only for those candidates. It collects at most `--candidate-limit`
distinct candidates (default `max(100, 20 * matches)`), visiting newer Parquet
files first, and shuffles the eligible replay URLs. This bounds data collection;
it is not uniform random sampling over the entire data lake. As in the data API,
`--days` refers to file build age, not match start time. Increase the candidate
limit when too few usable replays are found.

Replay downloads reuse a requests session and detect bzip2 or Zstandard by file
contents, including current Zstandard replays whose URL still ends in `.bz2`.
Expired downloads, parse errors, mismatched match IDs, missing game-over events,
and unsupported winners are logged and replaced with other candidates. It uses
up to `--matches` successful replays and requires at least three. Boon's native
winner supplies the label, and snapshots stop strictly before `game_over_tick`.
Each match retains a reproducible random subset of at most `--max-snapshots`.

Create binary labels with `winner_label(demo.winning_team_num)` for known team
wins: native Boon team 3 (Archmother) becomes 1, team 2 (Hidden King) becomes 0.
Unknown winners and other outcomes must be excluded. This helper deliberately
rejects other team numbers; deadlock-api's Team0/Team1 strings require their own
explicit mapping. Give every pre-outcome snapshot the match's label, keeping the
label outside its graph features. Exclude snapshots at/after the victory event.

### Prepare replays in parallel

For parallel preparation, `dwp-prepare` separates source discovery from parsing:

```bash
uv run --locked dwp-prepare plan --days 1 --matches 20 --workers 4 \
  --max-parallel 2 --every 4096 --max-snapshots 16 --output runs/plan.json
uv run --locked dwp-prepare shard --plan runs/plan.json --shard-id 0 \
  --output runs/prepared/shard-0
# Run shard 1, 2, and 3 independently with their own output directories.
uv run --locked dwp-train --prepared-data runs/prepared --plan runs/plan.json \
  --epochs 10 --output runs/model
```

The plan is a fingerprinted manifest of disjoint candidate URL pools, per-worker
match quotas, sampling settings, and source parameters. `--matches` is a global
maximum, not a per-worker count. The planner queries recent matches and salts
once, then assigns both primary and replacement candidates. The actual worker
count is at most the requested workers, target matches, and eligible URL count;
workers may produce zero, one, or more usable matches. At least three usable
matches are required across the combined dataset.

Each worker saves `matches.parquet` and four raw feature tables:
`global_info.parquet`, `players.parquet`, `objectives.parquet`, and
`ziplines.parquet`. Nested inventories/baselines, nulls, node order, and graph
identities survive the Parquet handoff. `dataset.json` is written last as the
completion marker. Workers never fit feature encoders or train a model.
`dwp.graphs.parquet.load_graph_shards` combines all planned workers, rejecting missing
shards, mixed plans, duplicate match IDs, unassigned matches, and post-game states.
The loader converts one raw shard table at a time to temporary uncompressed IPC
files, then reads only requested snapshot row ranges. Each match's `graphs` is a
lazy sequence: indexing, iteration, and `random.choice` work without retaining
all snapshot DataFrames. Keep the returned matches alive while training; their
temporary files are removed when released. This needs extra local temporary disk
space for the uncompressed tables, but does not cache encoded features.
The final trainer reads these files without downloading or reparsing replays,
splits whole matches, and fits its encoder on training matches only. It saves
the same best-validation checkpoint, test metrics, and plots as the local pipeline.

## In-play replay GLM

Select **Actions → Release GLM model → Run workflow** and enter
an unused model version. The preparation workers download the selected demos
and parse them with Boon. They sample every `every` ticks, exclude pauses and
ticks at or after victory, and retain up to `max_snapshots` observations per
match. For example:

```bash
gh workflow run release-glm.yml --repo pnxenopoulos/deadlock-win-prob --ref main \
  -f release_name=phantom-plus -f model_version=1.0 -f min_rank=Phantom \
  -f matches=1000 -f days=7
```

The input is one game state and the fixed draft. Each state feature is
Archmother's value minus Hidden King's. The GLM uses team net worth per
10,000 souls (including spent souls), living hero count, mean level and
health fraction, Walker, Barracks and Shrine counts and health fractions,
and remaining Patron health bars across both phases.

New replay fits also use the following team differences.

| Feature | Measurement through the sampled tick |
| --- | --- |
| `zipline_control` | Fraction of capturable zipline nodes owned, averaged equally across observed lanes. Neutral nodes count in the denominator. Fixed nodes and unknown owners or lanes are excluded. With no usable nodes the comparison contributes zero. |
| `guardian_standing` | Living lane Guardians (first-tier towers). Ordinary troopers are excluded. |
| `mid_boss_captures` | Cumulative Mid Boss rewards secured. The first Rejuvenator credit grant to a team after each kill counts once, even when six heroes receive it. The kill itself belongs to the neutral boss. |
| `rejuvenators` | Heroes currently holding a Rejuvenator credit. Consumed or expired credits drop out. |
| `bridge_buffs` | Active gun, movement, casting and survival powerups. Proximity effects and refresh events add no extra count. |
| `urn_returns` | Confirmed Golden Idol (Soul Urn) deliveries, credited to the returning hero's team. |
| `permanent_buff_gains` | Number of times a hero's permanent stat total exceeds its previous high. Boon combines urn and breakable rewards. This proxy counts observed gains across stats, so a single delivery can produce multiple gains and a combined increase to one stat counts once. |

The state fit constrains every coefficient to be nonnegative. Holding other
inputs fixed, an increase in any of these advantages can improve the team's
forecast or leave it unchanged. The map intercept is zero. Hero draft weights
can have either sign. The manifest lists the fitted terms under
`fit.state_features`.

Only the net worth and living hero differences can have time-varying effects.
For each difference `x`, the trainer compares a single coefficient with a pair
of coefficients fitted jointly on `x * (1 - w)` and `x * w`. The late weight
`w = clip((active_minutes - 10) / 20, 0, 1)` is fixed. At minute 20, the
effective coefficient is the average of the two estimates on the log-odds
scale. Both estimates are nonnegative and either can be larger. The trainer
chooses between the constant and varying fits using validation log loss with
equal weight per match. The manifest records this choice in `fit.time_varying`.
Zipline control has one coefficient throughout the match.

Local `dwp-train --model glm` and the GLM workflow enable this extraction
automatically. For separate preparation, pass `--glm-features` to
`dwp-prepare plan`. Boon may download its catalogs on first use. Coverage of
urn events and permanent bonuses depends on the replay and catalog version.
Existing replay shards already contain zipline nodes, so retraining can use
zipline control immediately. Prepare fresh shards with `--glm-features` for
Guardian and pickup histories.

Score a tick with a replay-trained bundle:

```python
from pathlib import Path
from boon import Demo
from dwp.graphs.snapshots import iter_graphs
from dwp.ml.glm_release import load_glm_model

model = load_glm_model(Path("replay-glm"))
demo = Demo("match.dem", preload=False)
snapshot = next(iter_graphs(demo, ticks=[40960], glm_features=True))
probabilities = model.predict(snapshot)           # hidden_king and archmother
log_odds_by_feature = model.contributions(snapshot)
```

Boon can omit a player whose pawn is unavailable. Their draft pick stays in
the snapshot. When either team lacks a complete observation of a player
statistic, that comparison contributes zero. Observed dead heroes count as
zero health and retain their recorded net worth. Objective health of zero
records a destroyed structure. Unobserved objective types remain unknown.

For a local fit, run:

```bash
uv run --locked --extra glm dwp-train --model glm --days 7 --matches 100 \
  --every 4096 --max-snapshots 16 --model-version 2.0 --output replay-glm
```

The trainer holds out whole matches using the seed (70% train, 15% validation,
15% test by default). Only the training split fits the draft and state effects.
Validation selects the fit by match-weighted log loss. The release includes
`model.json`, `metrics.json`, and a manifest with the match IDs in each split,
replay builds, sampling settings, clock convention, and asset checksums.

The published [v1.0.0 model](https://github.com/pnxenopoulos/deadlock-win-prob/releases/tag/model/glm-win/v1.0.0)
was trained from match-player events. It accepts game-clock state rows via
`model.predict(states)`. See the [evaluation metrics](../models/glm-win/v1.0.0/metrics.json)
for validation and test scores. Existing release tags continue
to identify their original assets.

Download a published model by its full tag, for example:

```bash
gh release download model/glm-win/2.0 --repo pnxenopoulos/deadlock-win-prob --dir replay-glm
```

## Graph transformer

Run the full data-to-training pipeline with the installed command (also available
as `python -m dwp.cli.train` or `deadlock-win-prob`):

```bash
uv run --locked dwp-train --days 1 --matches 50 --epochs 20 \
  --every 4096 --max-snapshots 16 --batch-size 4 --output runs/example
```

`--match-modes` defaults to `Ranked`, and `--game-modes` to `Normal`; both accept
multiple enum names. Other options include `--seed`, `--learning-rate`,
`--hidden-dim`, `--num-heads`, `--num-layers`, `--dropout`, `--bins`,
`--train-fraction`, `--validation-fraction`, `--threads`, `--device` (auto/cpu/cuda),
and an optional matching catalog `--data-version`. Use `--help` for all defaults.
The output directory must be new; its default is a timestamped directory in
`runs/`. Training outputs are ignored by Git.

`dwp.ml.training` splits whole matches, fits feature encoding on the training split,
and samples one snapshot per training match each epoch. Validation uses all
retained validation snapshots with equal total weight per match. The checkpoint
with the lowest validation log loss is restored before the final test evaluation.
The test set never participates in fitting or checkpoint selection. Small runs
are useful pipeline checks; use substantially more matches for meaningful scores.

Each completed run saves:

- `model.pt`: weights, architecture settings, feature schema, normalization and
  vocabularies; restored with `weights_only=True` by `dwp.ml.checkpoints.load_model`.
- `metrics.json`: validation/test log loss, ECE, Brier score, sample counts, and
  the selected epoch; `summary.md` provides a readable table for CI.
- `validation_calibration.png` and `test_calibration.png`, plus calibration-bin
  tables and per-snapshot predictions as CSV files for each split.
- `matches.csv`: match IDs, labels, replay URLs, builds, game-over cutoffs, split
  membership, and snapshot counts. `run.json` records settings and package versions;
  `history.json` records training loss and validation scores per epoch.

Checkpoints require the same feature schema as the code; retrain after changing
the feature list. Regenerate parsed graph shards when snapshot-sampling rules change.

Load the saved model and fitted encoder for inference:

```python
import torch
from pathlib import Path
from dwp.ml.checkpoints import load_model

model, encoder = load_model(Path("runs/example/model.pt"), device="cpu")
with torch.inference_mode():
    probability = model(encoder.transform(graph)).sigmoid().item()
```

### Encode and batch graphs

The graph pipeline uses the following modules.

- `dwp.ml.features`: `GraphEncoder.fit(training_graphs)` learns numerical scaling
  and categorical vocabularies from training graphs only. `transform(graph)`
  returns `GraphTensors`, with missing-value masks and no predictive identifiers.
- `dwp.ml.batching`: `GraphBatch.from_graphs(graphs)` pads each node type and
  upgrade-token list into a tensor batch. `.to(device)` transfers the collated
  batch; its validity mask excludes padding from attention and pooling.
- `dwp.ml.model`: `HeterogeneousGraphTransformer(encoder)` defaults to three layers,
  128 hidden dimensions, four attention heads, and dropout 0.1. It uses separate
  node-type encoders and Q/K/V projections, pooled upgrade-token embeddings,
  team/type/geometry/connectivity attention biases, and separate readout buckets
  for each node type and team. `model(graphs)` returns one **logit** per graph;
  `model(graphs).sigmoid()` returns P(Archmother wins).
- `dwp.data.datasets`: `split_matches(rows)` partitions whole match IDs into roughly
  80% training, 10% validation, and 10% test. All rows and columns are retained,
  including repeated snapshots. Each split has at least one distinct match.
  Set `seed` for reproducible shuffling, or `order_by="start_time"` to split
  chronologically using an actual match timestamp, constant within each match.
- `dwp.ml.metrics`: `probability_metrics(labels, probabilities, bins=10)` returns
  log loss, ECE, Brier score, and a calibration-bin table.
  `plot_calibration(result)` returns a Matplotlib figure with a reliability
  diagram and the prediction distribution; export it with `figure.savefig(...)`.

Reuse the fitted encoder unchanged for validation, test, and inference, and save
it alongside the model checkpoint. Numeric features use signed `log1p` followed
by training-set standardization. Missing values receive zero with an observed
mask; unseen categories use an unknown token. Current `upgrade_ids` pool items
and abilities without requiring a catalog; optional classified item counts and
the six baseline stats are included when supplied by the representations module.
Positions are also supplied as relative coordinates and distances, scaled by
10,000 game units. Missing geometry is masked, and zipline connectivity preserves
known-empty versus unknown connection lists. Raw recorded timers stay raw.

Attention is dense within each graph and excludes self-edges; residual connections
retain each node's own state. Graphs share batched projections, attention, and
readout, with each graph in its own batch entry. Node types and upgrade lists are
padded independently; masks exclude padded nodes from attention and pooling.
Cost is proportional to batch size times the squared padded node count, so start
with small batches. Existing model checkpoints retain the same weights and schema.

`--batch-size` controls actual tensor batching for training, validation, and test
evaluation. Training still selects one random snapshot per match per epoch;
evaluation still scores every retained snapshot with equal total weight per match.
Features are encoded on demand for each bounded batch, without a feature cache.
The same setting is exposed as `batch_size` in the manual GitHub Actions workflow.
Batching throughput depends on the device: benchmark the intended runner before
increasing batch size. Larger batches can be slower on small CPU runners; the
local CUDA benchmark benefits more. `--batch-size 1` remains supported.

`model(graph)` and `model([graph_a, graph_b])` collate automatically. To collate on
CPU before transferring a whole batch to a GPU:

```python
from itertools import islice
from dwp.ml.batching import GraphBatch

batch = GraphBatch.from_graphs(
    [encoder.transform(g) for g in islice(graphs, 4)]
).to(device)
logits = model.to(device)(batch)
```

### Plot win probability over time

`dwp.ml.plots` can plot a demo's win probabilities every 10 seconds:

```python
from pathlib import Path
from boon import Demo
from dwp.ml.checkpoints import load_model
from dwp.ml.plots import plot_win_probability

model, encoder = load_model(Path("runs/example/model.pt"))
demo = Demo("match.dem")
figure = plot_win_probability(demo, model, encoder)
figure.savefig("win_probability.png", dpi=150)
```

The figure shows Archmother and Hidden King probabilities against match time in
minutes, with recording time as a fallback for partial/older demos. Sampling uses
Boon's pause-adjusted recording clock and explicit active ticks, starting at the
first known active recorded tick. A target coinciding with a pause uses the first
resumed tick. It stops before game over, or at recording end if no game-over event
is present. Empty player states are skipped, and no winner endpoint is added.
Match time is reconstructed after prediction solely for plot/CSV labels; changing
that future-derived offset cannot change sampled ticks or model predictions.
Change the default with `interval_seconds=5`, for example. Use the same optional
`data_version` as training when baseline/catalog features were enabled. Inference
reuses the fitted encoder, runs without gradients, and restores the model's mode.

`predict_win_probabilities(demo, model, encoder)` from the same module returns a
Polars table with `tick`, `elapsed_seconds`, nullable `match_time_seconds`,
`archmother_win_probability`, and `hidden_king_win_probability` for CSV export or
custom plots. Both functions accept the same interval and catalog options.

### Compare graph models with and without trooper wave pressure

```bash
dwp-prepare plan --matches 120 --workers 1 --output wave-plan.json
dwp-prepare shard --plan wave-plan.json --shard-id 0 --output prepared-waves
dwp-train --plan wave-plan.json --prepared-data prepared-waves --seed 42 --no-wave-pressure --output runs/graph-base
dwp-train --plan wave-plan.json --prepared-data prepared-waves --seed 42 --output runs/graph-waves
```

Graph training uses wave pressure by default in the CLI and GitHub Actions.
Use `--no-wave-pressure` for a baseline run or to reuse a plan without wave data.
The example runs use the same match split and snapshot ticks. Read the test
scores in each run's `metrics.json`. The wave run adds three values per team and lane to
the global node. These values are live trooper count, total wave health, and the
distance from the closest trooper to the enemy Patron in the horizontal plane.
An empty wave has zero count and health and a missing distance. The distance
uses an observed Patron position and gives a measure of advance toward the base.

Use `predict_win_probabilities()` with the saved encoder to read the required
features automatically, including wave data for models that use it.

## KumoTabular

```bash
uv run --locked --extra tabular dwp-train \
  --model kumo --model-version 1.3 --days 1 --matches 50 \
  --data-version 6861 --output runs/kumo-1.3
```

Use `--prepared-data prepared --plan plan.json` to reuse an existing set of
shards. In GitHub Actions, select **Release Kumo model**, enter a model version such as `1.3`,
and set `data_version` to the boon-data client version for those replays.
The release tag for that model version is `model/kumo-win/1.3`. The release contains the compact
context, its manifest, and held-out scores. The preparation shards stay in
the workflow artifacts.

KumoTabular small predicts whether Hidden King or Archmother wins. It uses
one row per sampled tick. Features include each team's current and spent
souls, gold net worth, living heroes, mean health fraction and level, and
the health and standing counts of walkers, barracks, shrines, and patrons.
Patron phase, mid-boss state, and elapsed active replay time also enter the
model. Boon can reconstruct the HUD clock using the final game state, so
Kumo uses pause-adjusted time from recording start.

The replay pipeline drops paused and post-victory ticks and matches without
a valid team winner. Kumo samples a context of up to 2,048 rows from training
matches and uses eight ensemble estimators by default. Set `context_rows` and
`num_estimators` in Actions, or use `--context-rows` and `--num-estimators`
locally. Validation and test matches are separate. Use at least four matches
and include both winning sides in the training split.

The default, `heroes-items`, adds hero lineups and current item counts per side,
shop category, and tier to the baseline. It requires `--data-version` with the
boon-data client version that matches the replays. A missing or unclassified
inventory leaves the team's item counts null.

Use `--features` or the Actions `features` input to select another feature set.

- `baseline` uses the team economy, health, time, and objective features above.
- `heroes` adds one presence column per hero and side. Training matches set the hero vocabulary.

To compare feature sets, reuse the same `--prepared-data`, `--plan`, seed, and
split fractions. Use a different output directory for each run. Each summary
reports full-match scores and scores for ticks before 10 minutes of active
recording time. Within each score, all represented matches have equal weight.

For example, add lineups and item counts to an existing set of shards:

```bash
uv run --locked --extra tabular dwp-train \
  --model kumo --model-version 1.3 \
  --data-version 6861 --prepared-data prepared --plan plan.json \
  --output runs/kumo-1.3
```

Use the manifest and context from the same bundle. The manifest records the
feature order, hero vocabulary, and the version and checksum of the item
catalog. Loading the model can download NVIDIA's pretrained weights.

```python
from pathlib import Path

from boon import Demo

from dwp.graphs.snapshots import iter_graphs
from dwp.ml.tabular import feature_columns, predict_probabilities, tabular_features
from dwp.ml.tabular_training import load_tabular_features, load_tabular_model

demo = Demo("match.dem", preload=False)
bundle = Path("runs/kumo-1.3")
lineups = load_tabular_features(bundle)
model = load_tabular_model(bundle)
end = demo.game_over_tick
graphs = [g for g in iter_graphs(demo, every=4096, end_tick=end - 1 if end else None)
          if g.players.height]
states = tabular_features(graphs, lineups)
scores = predict_probabilities(model, states, columns=feature_columns(lineups))
print(states.select("tick").hstack(scores))
```

## Evaluate calibration

ECE uses equal-width bins and compares **mean P(Archmother wins)** with the
**observed Archmother win rate**, weighted by bin mass. Bins are left-closed and
right-open, except the final bin includes 1. Empty/zero-weight bins have null
means and contribute nothing to ECE. Log loss clips endpoints only for numerical
stability. Scores default to equal snapshot weighting; supply weights as above
to prevent longer matches from dominating. ECE depends on binning and sample
size; also examine reliability plots and scores by game time. These are
calibration diagnostics; they do not fit a probability calibration transform.

## Release a model on GitHub Actions

Choose a release workflow under **Actions** and select **Run workflow**.
Enter an unused `model_version` such as `1.10` in the first field. The version
is required for every run and is validated before replay selection.
The three forms call the shared `.github/workflows/train.yml` workflow for
preparation, evaluation, verification and publication.

| Workflow | Model-specific controls |
| --- | --- |
| [release-glm.yml](../.github/workflows/release-glm.yml) | Draft ridge penalty, optional state ridge penalty and constant, varying or automatically selected time effects |
| [release-graph.yml](../.github/workflows/release-graph.yml) | Epochs, batch size, learning rate and wave pressure. |
| [release-kumo.yml](../.github/workflows/release-kumo.yml) | Feature set, boon-data version, context rows and number of estimators |

All forms share the release name and version, lookback window (`days`),
match count, rank bounds, match and game modes, worker count, parallelism,
tick stride, snapshot cap and seed. Each successful run publishes a release.

### Versioned win-probability models

Set `release_name` to a series such as `phantom-plus` and `model_version` to
`1.0`. This creates `model/glm-win-phantom-plus/v1.0` for GLM, with the same
convention for `graph-win` and `kumo-win`. Enter the version without the
`v` prefix. Names use lowercase letters and digits separated by single
hyphens. Each series has independent versions. Leaving the name blank keeps
the original tag format, for example `model/glm-win/1.0`. Local training uses
`--release-name` and `--model-version`.
The GitHub release notes and Actions summary show the UTC date when training
finished. Retrying publication preserves that date.

Deadlock-API supplies candidate match IDs and replay salts. The preparation
workers use them to download Valve demos, parse the recorded state with Boon,
and save pre-victory snapshots. The selected trainer fits on training matches
and evaluates on held-out matches. The publish job verifies the model manifest
and assets, then creates the Git tag and GitHub Release at the training revision.

| Model | Input at one point in play | Released predictor |
| --- | --- | --- |
| Graph | Encoded player, objective, zipline, and global state from a `GraphSnapshot` | ONNX model and graph encoder |
| Kumo | One row of team features from `tabular_features`, including the configured lineup and inventory fields | Kumo context and feature manifest |
| GLM | One `GraphSnapshot` or its projected team-state row | Logistic coefficients and draft weights |

### Rank selection

`min_rank` and `max_rank` filter the [Deadlock API data lake](https://deadlock-api.com/data-dumps)
`match_player.average_badge` field for the whole lobby. Each bound accepts
a [tier name](https://api.deadlock-api.com/v1/assets/ranks) or an [exact badge ID](../README.md#lobby-rank-filters)
(`tier * 10 + subrank`, subrank 1–6). A name includes the full tier. For
example, `Phantom` as the minimum means 91 and `Ascendant` as the maximum means
106. Leave both bounds blank to skip the badge filter, including for lobbies
with missing badges.

Obscurus has badge ID `0` and no subranks. The CLI and Actions accept `0`,
`Obscurus` or `Unranked` for either bound. A filtered range excludes missing
badges and includes Obscurus only if a bound explicitly selects it. For example,
set `min_rank=0` and `max_rank=116` for all known badges, or set both to `0`
for Obscurus alone. The match mode is a separate filter that defaults to `Ranked`.

Locally, pass `--min-rank Phantom --max-rank 106` to `dwp-train` for live
discovery or to `dwp-prepare plan` before creating shards. Prepared data uses
the plan's bounds. The resolved IDs are recorded in the plan and model manifest.

### Replay workers

All three models use replay preparation workers (`workers`, default 4). The
workflow runs a planner, then a preparation matrix capped by `max_parallel`,
then one training/evaluation job after every preparation job succeeds. It uses
CPU runners. Data-source failures are logged and replaced within each worker's
assigned pool; a worker may finish below its quota, and the actual counts are
recorded in its artifact and the final training manifest.

Preparation jobs upload uniquely named Parquet artifacts. Artifact names include
the plan fingerprint, so the final job cannot accidentally mix plans on reruns;
retries can replace only their own shard artifacts. Shards are downloaded into
separate directories. Missing/failed jobs prevent final training, and the loader
also verifies plan completeness. The workflow retains the plan, parsed graphs,
worker logs, and final model/report artifacts for 14 days, and reports held-out
log loss and ECE in the final job summary. Training is only triggered manually.
No repository secrets are needed for the public data source.

The training job logs shard indexing, feature fitting, and training/evaluation
progress, plus memory, CPU, and disk usage every minute. Resource logs and peak
process memory from `/usr/bin/time` are included with the final artifact when
upload can run. Exit code 143 means SIGTERM; a runner-shutdown message does not
by itself establish an out-of-memory kill. Keep `batch_size` at 1 or 2 for these
CPU runners before increasing it: dense attention memory scales with batch size
and the square of the largest padded graph. Increasing preparation workers does
not reduce memory used by a training batch.

## ONNX export and model releases

Export an existing best-validation checkpoint without retraining:

```bash
uv run --locked --extra export dwp-export runs/example/model.pt \
  --output runs/example/onnx --model-version model/graph-win/2.0
```

ONNX tooling is an optional `export` extra; normal inference, training, and
preparation do not require it. `dwp.ml.export.export_onnx(checkpoint, output,
model_version=...)` provides the same operation in Python. The output directory
must be new. Export loads the checkpoint on CPU, checks the ONNX graph, and
compares ONNX Runtime probabilities against PyTorch across different batch,
node, and inventory sizes, including masked/global-only cases. A failure prevents
release publication. Export always uses the saved checkpoint selected by
validation loss; it does not select weights using the test set.

The output contains:

- `model.onnx`: a single-file ONNX model, opset 18, with embedded weights.
- `encoder.json`: ordered numeric/categorical features, fitted means/scales,
  vocabularies, team mappings, missing-value rules, derived features, geometry,
  inventory, padding, and time-sampling conventions.
- `manifest.json`: model version, input names/dtypes/shapes, dimension rules,
  output labels, model settings, optional catalog version, software versions,
  parity results, and SHA-256 digests.
- `model.pt`: the original PyTorch checkpoint, byte for byte.
- `parity.json`, `SHA256SUMS`, and available `run.json`, `metrics.json`,
  `summary.md`: validation and training provenance.
- `win-probability-model.zip`: the complete, flat bundle of those files.

The ONNX model returns one `float32` P(Archmother wins) per graph. Hidden King's
probability is its complement. Inputs are encoded tensors; raw replay parsing and
encoder preprocessing remain the caller's responsibility. Float inputs are
`float32`, category/team/token inputs are `int64`, and masks/connections are
boolean.

Numeric node tensors concatenate standardized features followed by observed
masks, in the exact order in `encoder.json`. Nodes are concatenated as global,
player, objective, zipline. All node-axis tensors use
`N = 1 + P + O + Z`; connection tensors have shape `[B, N, N]`. Every node type
has at least one slot, even when absent, and every player has at least one token
slot. Zero-filled placeholder nodes must have `valid=false`. Padding positions
are not real entities, and changing graph sizes must not truncate entities.
`dwp.ml.export.onnx_inputs(encoded_graphs)` produces this contract from Python
`GraphTensors`, including padding empty types. Model-internal relations,
attention, pooling, and sigmoid are included in the ONNX graph.

Each successful manual graph training run exports the ONNX bundle and adds
it to the usual Actions artifact. A separate release job checks its checksums,
uploads the individual bundle files and ZIP, then publishes the GitHub release
`model/graph-win/2.0` (for version `2.0`) and marks it latest. Only that job receives
`contents: write`; preparation/training retain read-only repository permissions.
The release is created as a draft until asset upload succeeds. Retries can repair
a partial draft; already-published versions are left unchanged. Release assets
persist independently of the Actions artifacts' 14-day retention.

To run all export tests locally:

```bash
uv run --locked --extra export pytest
```

## Package layout

The package is organized by responsibility:

```text
src/dwp/
├── inference.py          # WinProbabilityModel for GLM, graph, and Kumo
├── data/                 # Data sources, replay preparation, and match splits
│   ├── deadlock_api.py
│   ├── replays.py
│   ├── datasets.py
│   ├── planning.py
│   ├── preparation.py
│   └── _http.py
├── graphs/               # Replay snapshots and raw graph storage
│   ├── snapshots.py
│   └── parquet.py
├── ml/                   # Feature encoding, modeling, and evaluation
│   ├── features.py
│   ├── batching.py
│   ├── model.py
│   ├── checkpoints.py
│   ├── export.py
│   ├── training.py
│   ├── metrics.py
│   ├── reporting.py
│   └── plots.py
└── cli/                  # Console commands
    ├── prepare.py
    └── train.py
```

Tests mirror these packages under `tests/`. Imports use these paths, for example
`from dwp.ml.checkpoints import load_model`. The `dwp-train`, `dwp-prepare`, and
`deadlock-win-prob` console commands are unchanged; module execution uses
`python -m dwp.cli.train` or `python -m dwp.cli.prepare`.
