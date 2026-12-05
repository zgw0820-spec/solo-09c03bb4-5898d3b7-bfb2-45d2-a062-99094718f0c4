"""One offline printing-station model: live weights + durable state file.

A station starts at **version 0 with all-zero weights** (the required initial
state).  Every successful package install replaces the in-memory model and
atomically writes ``<data_dir>/station-<SIDE>.json``; on process restart the
last installed model is loaded again.  Failed installs never touch the current
model or the state file (the install decision is pure and the file is only
written after all validation passes).
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np

from . import config as C
from . import package as P

STATE_FORMAT = "regstation-state-v1"


class StationStore:
    """Thread-safe holder of one station's active registration model."""

    def __init__(self, side: str, data_dir: str | Path):
        self.side = side.upper()
        if self.side not in C.SIDE_CODES:
            raise ValueError(f"station side must be 'A' or 'B', got {side!r}")
        self.data_dir = Path(data_dir)
        self.state_path = self.data_dir / f"station-{self.side.lower()}.json"
        self._lock = threading.RLock()
        self.version: int = 0
        self.weights: list[float] = [0.0] * C.N_PARAMS
        self._loaded_from_disk = False
        self.load()

    # ------------------------------------------------------------------ persist
    def load(self) -> bool:
        """Load the last installed model from disk; fall back to v0 zeros."""
        if not self.state_path.is_file():
            self.version = 0
            self.weights = [0.0] * C.N_PARAMS
            self._loaded_from_disk = False
            return False
        with self.state_path.open("r", encoding="utf-8") as fh:
            doc = json.load(fh)
        if doc.get("format") != STATE_FORMAT:
            raise RuntimeError(
                f"unknown station state format in {self.state_path}: {doc.get('format')!r}"
            )
        side = str(doc.get("station", "")).upper()
        if side != self.side:
            raise RuntimeError(f"state file {self.state_path} belongs to station {side}")
        version = int(doc["version"])
        weights = P.coerce_weights(doc["weights"], "persisted weights")
        if version < 0:
            raise RuntimeError(f"negative persisted version in {self.state_path}")
        self.version = version
        self.weights = weights
        self._loaded_from_disk = True
        return True

    def _persist_locked(self) -> None:
        """Atomically replace the state file (temp file + os.replace)."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        doc = {
            "format": STATE_FORMAT,
            "station": self.side,
            "version": int(self.version),
            "weights": [float(w) for w in self.weights],
            "weight_sha256": P.weights_digest(self.weights),
        }
        tmp = self.state_path.with_name(self.state_path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False, allow_nan=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.state_path)

    # ------------------------------------------------------------------ state
    def state_dict(self) -> dict:
        with self._lock:
            return {
                "station": self.side,
                "version": int(self.version),
                "weights": [float(w) for w in self.weights],
                "weight_sha256": P.weights_digest(self.weights),
                "n_params": C.N_PARAMS,
                "feature_names": list(C.FEATURE_NAMES),
                "target_names": list(C.TARGET_NAMES),
                "coordinate_layout": C.COORD_LAYOUT,
                "state_file": str(self.state_path),
                "persisted": self._loaded_from_disk or self.state_path.is_file(),
                "initial_state": self.version == 0 and all(w == 0.0 for w in self.weights),
            }

    # ------------------------------------------------------------------ install
    def install_raw(self, raw: bytes) -> dict:
        """Validate + apply a package body; persist only on real upgrade."""
        with self._lock:
            outcome = P.install_decision(raw, self.side, self.version, self.weights)
            if outcome.action == "installed":
                self.version = outcome.target_version
                self.weights = list(outcome.weights)
                self._persist_locked()
                self._loaded_from_disk = True
            # already_installed: state and file are already correct.
            return outcome.to_dict()

    # ------------------------------------------------------------------ predict
    def predict(self, features) -> dict:
        """Predict dx/dy (µm) for one feature vector in FEATURE_NAMES order."""
        with self._lock:
            w = np.asarray(self.weights, dtype=np.float64)
            x = np.asarray(features, dtype=np.float64)
            if x.shape != (C.N_FEATURES,):
                raise ValueError(
                    f"features must have length {C.N_FEATURES} "
                    f"(order: {C.FEATURE_NAMES}), got shape {x.shape}"
                )
            if not np.all(np.isfinite(x)):
                raise ValueError("features must all be finite numbers")
            W = w.reshape(C.N_FEATURES, C.N_TARGETS)
            pred = x @ W  # shape (2,) -> dx, dy
            return {
                "station": self.side,
                "version": int(self.version),
                "feature_order": list(C.FEATURE_NAMES),
                "dx_um": float(pred[0]),
                "dy_um": float(pred[1]),
                "prediction": [float(pred[0]), float(pred[1])],
                "target_order": list(C.TARGET_NAMES),
            }

    def predict_batch(self, instances) -> list[dict]:
        return [self.predict(row) for row in instances]
