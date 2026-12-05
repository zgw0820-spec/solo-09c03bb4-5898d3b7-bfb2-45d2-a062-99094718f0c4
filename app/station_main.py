"""Offline printing-station model service (工位 A / 工位 B).

This is the service the inspector's carried package is installed into.  In
Docker Compose it runs twice (``station-a`` on host 127.0.0.1:8011 and
``station-b`` on 127.0.0.1:8012), each with its own persistent data volume.
The stations have no route to the central API in the deployment story; the
package bytes travel out-of-band (the inspector), which this HTTP surface
simulates by accepting the package body directly.

Endpoints
---------
GET  /health          - liveness, station id, active version
GET  /station/state    - current version + 22 weights + feature order + file
POST /station/install  - upload the RPKG package:
                         * raw body  (Content-Type: application/octet-stream),
                           i.e. the downloaded ``.rpkg`` file via
                           ``curl --data-binary @pkg.rpkg``; or
                         * JSON envelope ``{"package_b64": "..."}`` /
                           ``{"package_hex": "..."}``.
                         All validation runs before the active model changes;
                         every rejection leaves the current model in use.
POST /station/predict - ``{"features": [11 numbers in FEATURE_NAMES order]}``
                         or ``{"instances": [[...], ...]}``; returns dx/dy
                         and the version of the model actually used.
"""

from __future__ import annotations

import base64
import binascii
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .core import config as C
from .core import package as P
from .core.station import StationStore

STATION_ID = os.environ.get("STATION_ID", "A").strip().upper()
if STATION_ID not in ("A", "B"):
    raise RuntimeError(f"STATION_ID must be 'A' or 'B', got {STATION_ID!r}")

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / ".station-data" / STATION_ID.lower()
DATA_DIR = os.environ.get("STATION_DATA_DIR", str(DEFAULT_DATA_DIR))

store = StationStore(STATION_ID, DATA_DIR)

app = FastAPI(
    title=f"Offline Registration Station {STATION_ID}",
    version="1.0.0",
    description=(
        f"工位 {STATION_ID} 的离线套印模型服务：接收检修员携带的 RPKG 包，"
        "校验并完整还原试跑权重后启用；支持全量包（任一较早版本可升级）与"
        "差量包（须匹配本站底版号+权重）；同版同权重装幂等成功，坏包/"
        "同号异权/降版拒绝并继续用现行模型；初始 v0 零权重，重启后保留最后模型。"
    ),
)


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    features: list[float] | None = Field(
        None, min_length=C.N_FEATURES, max_length=C.N_FEATURES,
        description=f"One feature vector in order {C.FEATURE_NAMES}; column 0 is bias (use 1.0).",
    )
    instances: list[list[float]] | None = Field(
        None, description="Optional batch of feature vectors, each of length 11.",
    )


class InstallEnvelope(BaseModel):
    package_b64: str | None = None
    package_hex: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _error(status: int, code: str, detail: str, extra: dict | None = None) -> JSONResponse:
    body = {"ok": False, "error_code": code, "detail": detail, "station": STATION_ID,
            "current_version": store.version}
    if extra:
        body.update(extra)
    return JSONResponse(status_code=status, content=body)


def _decode_envelope(payload: dict) -> bytes:
    if payload.get("package_b64"):
        try:
            return base64.b64decode(payload["package_b64"], validate=True)
        except (binascii.Error, ValueError) as exc:
            raise P.PackageFormatError(f"package_b64 is not valid base64: {exc}") from exc
    if payload.get("package_hex"):
        try:
            return bytes.fromhex(payload["package_hex"])
        except ValueError as exc:
            raise P.PackageFormatError(f"package_hex is not valid hex: {exc}") from exc
    raise P.PackageFormatError(
        "JSON install body must contain 'package_b64' or 'package_hex'; "
        "otherwise POST the raw RPKG bytes with Content-Type: application/octet-stream"
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def root() -> dict:
    return {
        "service": f"registration-station-{STATION_ID.lower()}",
        "station": STATION_ID,
        "version": store.version,
        "endpoints": [
            "GET /health",
            "GET /station/state",
            "POST /station/install (raw .rpkg body or JSON {package_b64/package_hex})",
            "POST /station/predict ({features:[11]} or {instances:[[11],...]})",
        ],
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": f"registration-station-{STATION_ID.lower()}",
        "station": STATION_ID,
        "model_version": store.version,
        "n_params": C.N_PARAMS,
        "data_dir": str(store.data_dir),
        "state_file": str(store.state_path),
        "persisted": store.state_path.is_file(),
    }


@app.get("/station/state")
def station_state() -> dict:
    return store.state_dict()


@app.post("/station/install")
async def station_install(request: Request) -> JSONResponse:
    content_type = request.headers.get("content-type", "").lower()
    body = await request.body()

    if "application/json" in content_type:
        try:
            import json
            payload = json.loads(body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise P.PackageFormatError("JSON install body must be an object")
            raw = _decode_envelope(payload)
        except UnicodeDecodeError as exc:
            return _error(400, "bad_package", f"JSON body is not UTF-8: {exc}")
    else:
        # Raw package file upload (the carried download artifact).
        raw = body

    if not raw:
        return _error(400, "bad_package", "empty package body")

    try:
        report = store.install_raw(raw)
    except P.PackageFormatError as exc:
        return _error(400, P.PackageFormatError.error_code, str(exc),
                      {"package_bytes_received": len(raw)})
    except P.InstallRejected as exc:
        # The active model is untouched because install_decision is pure and
        # the store only persists after a successful upgrade.
        return _error(exc.http_status, exc.code, str(exc),
                      {"package_bytes_received": len(raw),
                       "current_weights_sha256": P.weights_digest(store.weights)})
    except ValueError as exc:  # e.g. malformed weight vectors
        return _error(400, "bad_package", str(exc))

    return JSONResponse(status_code=200, content=report)


@app.post("/station/predict")
def station_predict(req: PredictRequest):
    if req.features is None and req.instances is None:
        return _error(422, "validation_error",
                       "provide either 'features' (11 numbers) or 'instances' (batch)")
    try:
        if req.features is not None:
            return store.predict(req.features)
        rows = req.instances or []
        if not rows:
            return _error(422, "validation_error", "'instances' must not be empty")
        return {
            "station": STATION_ID,
            "version": store.version,
            "feature_order": list(C.FEATURE_NAMES),
            "target_order": list(C.TARGET_NAMES),
            "predictions": [store.predict(row) for row in rows],
        }
    except ValueError as exc:
        return _error(400, "invalid_features", str(exc))


# Root-level aliases for convenience / generic probes (the documented and
# scripted paths are the /station/* ones above).
app.add_api_route("/state", station_state, methods=["GET"], include_in_schema=True)
app.add_api_route("/install", station_install, methods=["POST"], include_in_schema=True)
app.add_api_route("/predict", station_predict, methods=["POST"], include_in_schema=True)
