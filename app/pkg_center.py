"""Central 制包 API: build the carried RPKG package from a trial's final weights.

Mounted by ``app.api_main`` under ``/api/package``.  The caller supplies the
trial final weights (22), the target version, each station's current version
and weights (read earlier from that station's ``/station/state``), and the
download byte cap.  The builder encodes BOTH candidate bodies (one shared full
package and one two-station delta package), applies the cap to the *complete
download body bytes*, and selects the smallest fitting candidate (or the
caller-forced kind).  When neither candidate fits it returns HTTP 409 with
both candidate sizes -- the "两种包都放不下才报超限" rule.
"""

from __future__ import annotations

import base64
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .core import config as C
from .core import package as P

router = APIRouter(prefix="/api/package", tags=["package-build"])


class StationCurrentIn(BaseModel):
    version: int = Field(..., ge=0, le=P.UINT32_MAX,
                         description="Station's currently installed version (0 for factory v0).")
    weights: list[float] = Field(
        ..., min_length=C.N_PARAMS, max_length=C.N_PARAMS,
        description="Station's current 22 flat weights in coordinate order.",
    )


class PackageBuildRequest(BaseModel):
    target_version: int = Field(..., ge=1, le=P.UINT32_MAX,
                                description="目标版号: version the new package enables.")
    final_weights: list[float] = Field(
        ..., min_length=C.N_PARAMS, max_length=C.N_PARAMS,
        description="试跑最终权重: 22 flat weights from the trial report final.weights.",
    )
    stations: dict[str, StationCurrentIn] = Field(
        ..., description="Two stations' current state, keys exactly {'A','B'}.",
    )
    max_bytes: int = Field(
        ..., ge=P.MIN_MAX_BYTES, le=P.MAX_MAX_BYTES,
        description="下载字节上限: counts the complete package body (header+payload+digests).",
    )
    mode: Literal["auto", "full", "delta"] = Field(
        "auto",
        description="auto=smallest fitting candidate (tie prefers full); "
                    "full/delta force one kind and still report both sizes.",
    )


def _prepare(req: PackageBuildRequest):
    """Validate inputs and run the candidate selection; returns (candidates, chosen, reason)."""
    if set(req.stations.keys()) != {"A", "B"}:
        raise HTTPException(
            status_code=400,
            detail=f"stations must contain exactly keys 'A' and 'B', got {sorted(req.stations)}",
        )
    # Finite + length validation raises ValueError -> app handler maps to 400.
    target = P.coerce_weights(req.final_weights, "final_weights")
    bases = {
        side: (int(req.stations[side].version),
               P.coerce_weights(req.stations[side].weights, f"stations.{side}.weights"))
        for side in ("A", "B")
    }
    candidates = P.build_candidates(req.target_version, target, bases)
    try:
        chosen, kind, reason = P.select_package(candidates, req.max_bytes, req.mode)
    except P.PackageTooLarge as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "error_code": P.PackageTooLarge.error_code,
                "message": str(exc),
                "max_bytes": exc.max_bytes,
                "mode": exc.mode,
                "candidates": exc.candidates,
                "rule": "cap counts the whole download body; over-limit only when "
                        "BOTH full and delta packages exceed max_bytes",
            },
        ) from exc
    return candidates, chosen, kind, reason, target


def _manifest(req: PackageBuildRequest, candidates, chosen, kind: str, reason: str) -> dict:
    raw = chosen.raw
    return {
        "ok": True,
        "service": "registration-package-builder",
        "target_version": req.target_version,
        "selected_kind": kind,
        "selection_reason": reason,
        "max_bytes": req.max_bytes,
        "mode": req.mode,
        "package_bytes": len(raw),
        "package_sha256": chosen.sha256,
        "package_b64": base64.b64encode(raw).decode("ascii"),
        "package_hex": raw.hex(),
        "download": {
            "raw_endpoint": "/api/package/build/raw",
            "media_type": "application/octet-stream",
            "filename": f"regpkg-v{req.target_version}-{kind}.rpkg",
            "body_bytes_are_capped": True,
            "note": "Save package_b64 decoded bytes (or the raw endpoint body) as the "
                    ".rpkg file carried to stations; max_bytes applies to these bytes, "
                    "not to the JSON/base64 API envelope.",
        },
        "format": package_format_info(),
        "candidates": {
            name: cand.info(req.max_bytes) for name, cand in candidates.items()
        },
        "station_bases": {
            side: {
                "version": req.stations[side].version,
                "weights_sha256": P.weights_digest(req.stations[side].weights),
            }
            for side in ("A", "B")
        },
        "target_weights_sha256": P.weights_digest(req.final_weights),
        "next_steps": {
            "install_A": "curl -X POST --data-binary @regpkg-v{N}-{kind}.rpkg "
                         "http://127.0.0.1:8011/station/install",
            "install_B": "curl -X POST --data-binary @regpkg-v{N}-{kind}.rpkg "
                         "http://127.0.0.1:8012/station/install",
            "predict_A": "curl -X POST http://127.0.0.1:8011/station/predict -H "
                        "'Content-Type: application/json' -d '{\"features\":[1,...11]}'",
        },
    }


@router.get("/format")
def package_format_info() -> dict:
    return {
        "magic": P.PKG_MAGIC.decode("ascii"),
        "format_version": P.PKG_FORMAT_VERSION,
        "kinds": {"full": P.KIND_FULL, "delta": P.KIND_DELTA},
        "layout": {
            "header_struct": P.HEADER_STRUCT,
            "header_bytes": P.HEADER_BYTES,
            "target_digest_bytes": P.DIGEST_BYTES,
            "trailer_sha256_bytes": P.DIGEST_BYTES,
            "section_prefix_bytes": P.SECTION_PREFIX_BYTES,
            "entry": {"index_bytes": P.INDEX_BYTES, "value_bytes": P.VALUE_BYTES,
                      "value_dtype": "float64", "entry_bytes": P.ENTRY_BYTES},
        },
        "model": {"n_params": C.N_PARAMS, "feature_names": C.FEATURE_NAMES,
                  "target_names": C.TARGET_NAMES, "coordinate_layout": C.COORD_LAYOUT},
        "known_sizes": {
            "full_package_bytes": P.HEADER_BYTES + P.DIGEST_BYTES
            + (P.SECTION_PREFIX_BYTES + C.N_PARAMS * P.ENTRY_BYTES) + P.DIGEST_BYTES,
            "delta_from_v0_all22_changed_bytes": P.HEADER_BYTES + P.DIGEST_BYTES
            + 2 * (P.SECTION_PREFIX_BYTES + C.N_PARAMS * P.ENTRY_BYTES) + P.DIGEST_BYTES,
            "delta_2_changed_per_station_bytes": P.HEADER_BYTES + P.DIGEST_BYTES
            + 2 * (P.SECTION_PREFIX_BYTES + 2 * P.ENTRY_BYTES) + P.DIGEST_BYTES,
        },
        "rules": [
            "cap counts the complete package body bytes",
            "auto selects the smallest fitting candidate; over-limit 409 only if both fail",
            "full upgrades from any earlier version and restores all 22 weights",
            "delta requires the station's current base version and weights digest to match",
            "same version + identical weights -> idempotent success",
            "same version + different weights / downgrade / bad package -> rejected, current model stays",
        ],
    }


@router.post("/build")
def build_package(req: PackageBuildRequest) -> dict:
    candidates, chosen, kind, reason, _target = _prepare(req)
    return _manifest(req, candidates, chosen, kind, reason)


@router.post("/build/raw")
def build_package_raw(req: PackageBuildRequest) -> Response:
    """Build and return the exact download body (``application/octet-stream``).

    The response body length is precisely the byte count the cap governs;
    summary metadata is carried in response headers.
    """
    candidates, chosen, kind, reason, _target = _prepare(req)
    raw = chosen.raw
    return Response(
        content=raw,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="regpkg-v{req.target_version}-{kind}.rpkg"',
            "X-Package-Kind": kind,
            "X-Package-Target-Version": str(req.target_version),
            "X-Package-Bytes": str(len(raw)),
            "X-Package-Sha256": chosen.sha256,
            "X-Package-Selection-Reason": reason,
            "X-Candidate-Full-Bytes": str(candidates["full"].bytes),
            "X-Candidate-Delta-Bytes": str(candidates["delta"].bytes),
        },
    )
