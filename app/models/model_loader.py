"""Load and validate trained artifacts (once; cached)."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn

from app.core import config as C
from app.core.exceptions import ArtifactError
from app.core.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class ModelBundle:
    forecaster: Any
    climatology: pd.DataFrame
    range_models: dict
    spatial_gb: Any
    mclim: pd.DataFrame
    centres_gov: pd.DataFrame
    feats: list
    best_params: dict
    use_anomaly: bool
    use_ensemble: bool
    extrapolation_km: float
    recent_history: pd.DataFrame | None = None
    greenhouse_climate: pd.DataFrame | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def governorates(self) -> list[str]:
        return sorted(self.climatology.index.tolist())


def load_artifacts(path: str | Path = C.ARTIFACT_PATH) -> ModelBundle:
    """Load, validate and wrap the artifact file. Raises ArtifactError if missing/incomplete/incompatible."""
    path = Path(path)
    if not path.exists():
        raise ArtifactError(f"Model artifact not found at {path}. Train first: python -m app.ml.training.train")
    try:
        raw = joblib.load(path)
    except Exception as exc:   # unpickling errors vary (version mismatch, corrupt file, missing class)
        log.exception("Could not read artifact %s", path)
        raise ArtifactError(f"Model artifact could not be loaded (corrupt or incompatible): {path.name}") from exc
    if not isinstance(raw, dict):
        raise ArtifactError("Model artifact has an unexpected format.")
    missing = [k for k in C.ARTIFACT_REQUIRED_KEYS if k not in raw]
    if missing:
        raise ArtifactError(f"Model artifact is incomplete; missing keys: {missing}")
    meta = raw.get("metadata") or {}
    if meta.get("artifact_version", C.ARTIFACT_VERSION) > C.ARTIFACT_VERSION:
        raise ArtifactError(f"Artifact version {meta['artifact_version']} is newer than supported {C.ARTIFACT_VERSION}.")
    if meta.get("sklearn_version") and meta["sklearn_version"] != sklearn.__version__:
        log.warning("Artifact trained with scikit-learn %s, running %s", meta["sklearn_version"], sklearn.__version__)
    if not meta:
        log.warning("Artifact has no metadata (legacy notebook artifact?)")
    if set(raw["range_models"]) != set(C.QUANTILES):
        raise ArtifactError("Artifact range models do not match the configured quantiles.")
    unknown = [f for f in raw["feats"] if f not in C.FEATS_B]
    if unknown:
        raise ArtifactError(f"Artifact uses unknown features: {unknown}")
    bundle = ModelBundle(**{k: raw[k] for k in (*C.ARTIFACT_REQUIRED_KEYS, *C.ARTIFACT_OPTIONAL_KEYS) if k in raw})
    log.info("Loaded artifact %s (%d governorates, %d features)", path.name, len(bundle.governorates), len(bundle.feats))
    return bundle


@lru_cache(maxsize=1)
def get_bundle(path: str = str(C.ARTIFACT_PATH)) -> ModelBundle:
    """Cached loader: artifacts are read once per process."""
    return load_artifacts(path)

import logging

logger = logging.getLogger(__name__)

try:
    model = joblib.load(model_path)

except Exception:
    logger.exception(
        "Failed to load SunMap model artifact: %s",
        model_path
    )
    raise