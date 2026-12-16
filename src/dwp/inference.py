"""A common Boon replay interface for the three win probability model families."""

import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import polars as pl
from boon import Demo

from dwp.graphs.bonuses import BONUS_FIELDS, SIDES
from dwp.graphs.snapshots import GameState, iter_graphs
from dwp.graphs.waves import WAVE_FEATURES
from dwp.ml.glm_release import file_hash, load_glm_model
from dwp.ml.releases import validate_tag


@dataclass(frozen=True, slots=True)
class WinProbabilityModel:
    """Load a local release or checkpoint and predict both sides in input order."""

    family: str
    version: str | None
    _score: Callable[[Sequence[GameState]], pl.DataFrame]
    wave_pressure: bool = False
    glm_features: bool = False
    data_version: str | None = None

    @classmethod
    def load(cls, path: Path | str, *, device: str = "cpu") -> WinProbabilityModel:
        """Load a GLM, graph or Kumo bundle, or a standalone graph checkpoint."""
        path = Path(path)
        if path.is_file() and path.suffix == ".pt":
            return _load_graph(path, device)
        manifest_file = path / "manifest.json"
        if not manifest_file.is_file() and (path / "model.pt").is_file():
            return _load_graph(path / "model.pt", device)
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        version = manifest["model_version"]
        if manifest.get("target") == "archmother_win":
            model = load_glm_model(path)
            if manifest.get("dataset", {}).get("source") != "replay_snapshots":
                raise ValueError(
                    "Event-trained GLMs require game-clock rows via load_glm_model"
                )
            return cls(
                "glm",
                version,
                model.predict,
                glm_features=bool(set(BONUS_FIELDS).intersection(model.coefficients)),
            )
        if manifest.get("architecture") == "KumoTabular small":
            from dwp.ml.tabular import (
                feature_columns,
                predict_probabilities,
                tabular_features,
            )
            from dwp.ml.tabular_training import (
                load_tabular_features,
                load_tabular_model,
            )

            validate_tag("kumo", version, allow_legacy=True)
            lineups = load_tabular_features(path)
            kumo = load_tabular_model(path, device=device)
            columns = feature_columns(lineups)

            def predict_kumo(states: Sequence[GameState]) -> pl.DataFrame:
                return predict_probabilities(
                    kumo, tabular_features(states, lineups), columns=columns
                )

            return cls("kumo", version, predict_kumo)
        if (
            manifest.get("checkpoint") == "model.pt"
            and manifest.get("format_version") == 1
        ):
            checkpoint = path / "model.pt"
            if file_hash(checkpoint) != manifest["sha256"]["model.pt"]:
                raise ValueError("graph checkpoint checksum mismatch")
            return _load_graph(
                checkpoint, device, version, manifest.get("data_version")
            )
        raise ValueError("unsupported win probability bundle")

    def state_from_demo(self, demo: Demo, tick: int) -> GameState:
        """Read only the feature groups needed by this model."""
        return GameState.from_demo(
            demo,
            tick,
            glm_features=self.glm_features,
            wave_pressure=self.wave_pressure,
            data_version=self.data_version,
        )

    def iter_states(
        self,
        demo: Demo,
        every: int = 64,
        *,
        ticks: Sequence[int] | None = None,
        start_tick: int | None = None,
        end_tick: int | None = None,
    ) -> Iterator[GameState]:
        """Sample multiple active ticks in a single replay pass."""
        return iter_graphs(
            demo,
            every,
            ticks=ticks,
            start_tick=start_tick,
            end_tick=end_tick,
            wave_pressure=self.wave_pressure,
            glm_features=self.glm_features,
            data_version=self.data_version,
        )

    def predict(
        self, states: GameState | Iterable[GameState], *, batch_size: int = 8
    ) -> pl.DataFrame:
        """Return hidden_king and archmother probabilities for each input state."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        inputs = (states,) if isinstance(states, GameState) else states
        results = []
        for batch in batched(inputs, batch_size):
            if not all(isinstance(state, GameState) for state in batch):
                raise TypeError(
                    "predict expects a GameState or iterable of GameState objects"
                )
            results.append(
                self._score(batch).select(pl.col(*SIDES.values()).cast(pl.Float64))
            )
        if not results:
            return pl.DataFrame(schema=dict.fromkeys(SIDES.values(), pl.Float64))
        return pl.concat(results)


def _load_graph(
    checkpoint: Path,
    device: str,
    version: str | None = None,
    data_version: str | None = None,
) -> WinProbabilityModel:
    import torch

    from dwp.ml.checkpoints import load_model

    run = checkpoint.with_name("run.json")
    if version is None and run.is_file():
        data = json.loads(run.read_text(encoding="utf-8")).get("data", {})
        version = data.get("model_tag")
        data_version = data.get("preparation_plan", data).get("data_version")
    model, encoder = load_model(checkpoint, device=device)

    @torch.inference_mode()
    def score(states: Sequence[GameState]) -> pl.DataFrame:
        for state in states:
            if encoder.wave_pressure and not set(WAVE_FEATURES).issubset(
                state.global_info.columns
            ):
                raise ValueError(
                    "graph requires wave pressure, use model.state_from_demo"
                )
            if data_version and state.data_version != data_version:
                raise ValueError(
                    "graph requires a matching data_version, use model.state_from_demo"
                )
        batch = [encoder.transform(state).to(device) for state in states]
        p = model(batch).sigmoid().double().cpu().numpy()
        return pl.DataFrame({"hidden_king": 1 - p, "archmother": p})

    return WinProbabilityModel(
        "graph",
        version,
        score,
        wave_pressure=encoder.wave_pressure,
        data_version=data_version,
    )
