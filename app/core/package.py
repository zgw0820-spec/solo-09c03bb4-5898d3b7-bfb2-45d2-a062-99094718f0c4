"""Offline registration-model package format, builder and install rules.

Scenario
--------
After a trial run produces final weights (``W*``, 22 flat coordinates in the
order defined by :mod:`app.core.config`: ``idx = feature*2 + target``), the
inspector builds **one package** on the central API over the narrowband link,
carries the package file to the offline printing stations A/B, and installs it
there.  The package is a self-contained binary artifact whose *whole body* is
the download byte count the caller's ``max_bytes`` cap applies to.

Two package kinds exist (the builder evaluates both sizes and selects)::

    kind=1 FULL  : one shared section carrying all 22 target weights as
                   ``(coordinate_index, float64_value)`` entries.  A full
                   package can upgrade a station from ANY earlier version.
    kind=2 DELTA : two sections, one per station (A then B).  Each section is
                   the coordinate-level patch generated from that station's
                   current base: it lists every coordinate where the target
                   differs from the base together with the EXACT target
                   float64 value (assignment, not arithmetic difference, so
                   restoration is bit-exact).  The section also carries the
                   base version and a SHA-256 digest of the base weights, so
                   the station can prove the patch matches its live model.

Binary layout (all integers little-endian)
------------------------------------------
Header, ``HEADER_BYTES = 20`` bytes, struct ``<4sBBBBHHII``::

    0   4   magic            b"RPKG"
    4   1   format version   (1)
    5   1   kind             (1=full, 2=delta)
    6   1   flags            (reserved, 0)
    7   1   reserved         (0)
    8   2   n_params        (22)
    10  2   n_sections       (1 for full, 2 for delta)
    12  4   target_version   uint32 (the 目标版号)
    16  4   payload_len      uint32, length of the section payload

Then a 32-byte ``target_sha256`` = SHA-256 of the canonical target weights
(22 little-endian float64 values in coordinate order).

Then the section payload.  Each section has a 39-byte prefix::

    0   1   station_code     (0=A, 1=B, 255=SHARED/full)
    1   4   base_version     uint32 (0 for the shared full section)
    5  32   base_sha256      digest of the base weights (all-zero for full)
    37  2   entry_count      uint16

followed by ``entry_count`` entries of 10 bytes each::

    0   2   coordinate index (uint16)
    2   8   weight value     (float64, exact trial weight)

Finally a 32-byte trailer ``package_sha256`` = SHA-256 of every preceding
byte (header + target digest + payload).

Byte accounting is exact and deterministic:

    full package bytes  = 20 + 32 + (39 + 22*10) + 32 = 343
    delta (both bases == v0 zero, all 22 coords changed)
                        = 20 + 32 + 2*(39 + 22*10) + 32 = 602
    delta (2 changed coords per station)
                        = 20 + 32 + 2*(39 + 2*10) + 32 = 202

The cap counts the complete package file (the "download body"), including the
header, digests and trailer -- exactly the bytes returned by the raw download
endpoint and saved as the ``.rpkg`` file.
"""

from __future__ import annotations

import hashlib
import hmac
import struct
from dataclasses import dataclass, field

from . import config as C

# ---------------------------------------------------------------------------
# Format constants
# ---------------------------------------------------------------------------

PKG_MAGIC = b"RPKG"
PKG_FORMAT_VERSION = 1

KIND_FULL = 1
KIND_DELTA = 2
KIND_NAMES = {KIND_FULL: "full", KIND_DELTA: "delta"}
KIND_NAME_BY_CODE = {v: k for k, v in KIND_NAMES.items()}

STATION_CODE_SHARED = 0xFF  # 255: the single shared full-weight section

HEADER_STRUCT = "<4sBBBBHHII"
HEADER_BYTES = struct.calcsize(HEADER_STRUCT)          # 20
DIGEST_BYTES = 32                                       # sha256
INDEX_BYTES = 2                                         # uint16 coordinate
VALUE_BYTES = 8                                         # float64 weight
ENTRY_BYTES = INDEX_BYTES + VALUE_BYTES                 # 10
SECTION_PREFIX_STRUCT = "<B I 32s H"
SECTION_PREFIX_BYTES = struct.calcsize(SECTION_PREFIX_STRUCT)  # 39

UINT32_MAX = 0xFFFFFFFF

#: Minimum plausible cap accepted by the build API (business over-limit is a
#: separate 409 outcome, so any positive cap is a syntactically valid request).
MIN_MAX_BYTES = 1
MAX_MAX_BYTES = 10_000_000

#: Canonical encoding of a weight vector used for all digests.
_WEIGHTS_STRUCT = struct.Struct(f"<{C.N_PARAMS}d")


class PackageFormatError(ValueError):
    """The bytes are not a valid RPKG package (truncated, bad magic/checksum)."""

    error_code = "bad_package"


class PackageTooLarge(ValueError):
    """Neither candidate package fits the caller's byte cap."""

    error_code = "package_exceeds_limit"

    def __init__(self, max_bytes: int, candidates: dict, mode: str):
        self.max_bytes = int(max_bytes)
        self.candidates = candidates
        self.mode = mode
        sizes = {
            k: v.get("package_bytes", v.get("bytes")) if isinstance(v, dict) else v.bytes
            for k, v in candidates.items()
        }
        super().__init__(
            f"no package fits max_bytes={max_bytes}: candidate sizes={sizes}; "
            f"both full and delta bodies exceed the download byte limit"
        )


class InstallRejected(Exception):
    """A structurally valid package fails a station's version/base rules."""

    def __init__(self, code: str, message: str, http_status: int = 409):
        super().__init__(message)
        self.code = code
        self.http_status = http_status


# ---------------------------------------------------------------------------
# Weight canonicalisation / digests
# ---------------------------------------------------------------------------

def coerce_weights(values, what: str = "weights") -> list[float]:
    """Validate a 22-element finite numeric weight vector -> list[float]."""
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{what} must be a list of {C.N_PARAMS} numbers")
    if len(values) != C.N_PARAMS:
        raise ValueError(f"{what} must have exactly {C.N_PARAMS} entries, got {len(values)}")
    out: list[float] = []
    for i, v in enumerate(values):
        try:
            fv = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{what}[{i}] is not a number: {v!r}") from exc
        if fv != fv or fv in (float("inf"), float("-inf")):
            raise ValueError(f"{what}[{i}] must be finite, got {v!r}")
        out.append(fv)
    return out


def canonical_weights_bytes(weights) -> bytes:
    """Little-endian float64 bytes of the flat 22-vector (digest basis)."""
    w = coerce_weights(weights, "weights")
    return _WEIGHTS_STRUCT.pack(*w)


def weights_digest(weights) -> str:
    """SHA-256 hex of the canonical float64 weight bytes."""
    return hashlib.sha256(canonical_weights_bytes(weights)).hexdigest()


# ---------------------------------------------------------------------------
# Section / package encoding
# ---------------------------------------------------------------------------

def _encode_section(station_code: int, base_version: int, base_digest: bytes,
                    entries: list[tuple[int, float]]) -> bytes:
    if len(base_digest) != DIGEST_BYTES:
        raise PackageFormatError("base digest must be 32 bytes")
    if len(entries) > 0xFFFF:
        raise PackageFormatError("too many section entries for uint16")
    out = bytearray(
        struct.pack(
            SECTION_PREFIX_STRUCT,
            int(station_code) & 0xFF,
            int(base_version) & UINT32_MAX,
            base_digest,
            len(entries),
        )
    )
    seen: set[int] = set()
    for idx, value in entries:
        idx = int(idx)
        if not (0 <= idx < C.N_PARAMS):
            raise PackageFormatError(f"coordinate index {idx} out of range [0,{C.N_PARAMS - 1}]")
        if idx in seen:
            raise PackageFormatError(f"duplicate coordinate index {idx} in section")
        seen.add(idx)
        out += struct.pack("<Hd", idx, float(value))
    return bytes(out)


def _assemble(kind: int, target_version: int, target_weights: list[float],
              sections: list[bytes]) -> bytes:
    target_bytes = canonical_weights_bytes(target_weights)
    target_digest = hashlib.sha256(target_bytes).digest()
    payload = b"".join(sections)
    header = struct.pack(
        HEADER_STRUCT,
        PKG_MAGIC,
        PKG_FORMAT_VERSION,
        kind,
        0,          # flags
        0,          # reserved
        C.N_PARAMS,
        len(sections),
        int(target_version) & UINT32_MAX,
        len(payload),
    )
    body = header + target_digest + payload
    trailer = hashlib.sha256(body).digest()
    return body + trailer


def build_full_package(target_version: int, target_weights) -> bytes:
    """Encode the shared full-weight package (all 22 exact float64 values)."""
    w = coerce_weights(target_weights, "final_weights")
    if not (1 <= int(target_version) <= UINT32_MAX):
        raise ValueError(f"target_version must be in [1, {UINT32_MAX}], got {target_version!r}")
    entries = [(i, w[i]) for i in range(C.N_PARAMS)]  # ascending, complete
    section = _encode_section(STATION_CODE_SHARED, 0, b"\x00" * DIGEST_BYTES, entries)
    return _assemble(KIND_FULL, int(target_version), w, [section])


def build_delta_package(target_version: int, target_weights,
                         bases: dict[str, tuple[int, list[float]]]) -> bytes:
    """Encode the two-station delta package.

    ``bases`` maps ``"A"``/``"B"`` to ``(base_version, base_weights)`` of
    each station's current live model.  Each section lists exactly the
    coordinates changed versus that base, carrying the target's exact value.
    """
    w = coerce_weights(target_weights, "final_weights")
    if not (1 <= int(target_version) <= UINT32_MAX):
        raise ValueError(f"target_version must be in [1, {UINT32_MAX}], got {target_version!r}")
    sections: list[bytes] = []
    for side in ("A", "B"):
        if side not in bases:
            raise ValueError(f"delta package requires current base for station {side}")
        base_version, base_weights = bases[side]
        bw = coerce_weights(base_weights, f"stations.{side}.weights")
        if not (0 <= int(base_version) <= UINT32_MAX):
            raise ValueError(f"stations.{side}.version out of uint32 range")
        changed = [
            (i, w[i])
            for i in range(C.N_PARAMS)
            if w[i] != bw[i]  # exact float inequality; both sides finite
        ]
        base_digest = hashlib.sha256(canonical_weights_bytes(bw)).digest()
        sections.append(
            _encode_section(C.SIDE_CODES[side], int(base_version), base_digest, changed)
        )
    return _assemble(KIND_DELTA, int(target_version), w, sections)


# ---------------------------------------------------------------------------
# Candidate sizing / selection (the byte-cap decision)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    kind: str
    raw: bytes = field(repr=False)

    @property
    def bytes(self) -> int:
        return len(self.raw)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()

    def info(self, max_bytes: int | None = None) -> dict:
        d = {
            "kind": self.kind,
            "kind_code": KIND_NAME_BY_CODE[self.kind],
            "package_bytes": self.bytes,
            "sha256": self.sha256,
            "header_bytes": HEADER_BYTES,
            "target_digest_bytes": DIGEST_BYTES,
            "trailer_bytes": DIGEST_BYTES,
        }
        if max_bytes is not None:
            d["max_bytes"] = int(max_bytes)
            d["fits"] = self.bytes <= int(max_bytes)
            d["slack_bytes"] = int(max_bytes) - self.bytes
        return d


def build_candidates(target_version: int, target_weights,
                     bases: dict[str, tuple[int, list[float]]]) -> dict[str, Candidate]:
    """Build both candidate bodies (deterministic) and return them by kind."""
    full_raw = build_full_package(target_version, target_weights)
    delta_raw = build_delta_package(target_version, target_weights, bases)
    return {"full": Candidate("full", full_raw), "delta": Candidate("delta", delta_raw)}


def select_package(candidates: dict[str, Candidate], max_bytes: int,
                   mode: str = "auto") -> tuple[Candidate, str, str]:
    """Choose the package to download under the byte cap.

    * ``auto``  : smallest feasible body wins; a tie prefers the universal
                  full package.  If neither fits -> :class:`PackageTooLarge`.
    * ``full``  : caller forces the shared full package.
    * ``delta`` : caller forces the per-station delta package.
    """
    mode = (mode or "auto").strip().lower()
    if mode not in ("auto", "full", "delta"):
        raise ValueError(f"mode must be 'auto', 'full' or 'delta', got {mode!r}")
    cap = int(max_bytes)

    if mode in ("full", "delta"):
        cand = candidates[mode]
        if cand.bytes > cap:
            raise PackageTooLarge(cap, {k: v.info(cap) for k, v in candidates.items()}, mode)
        return cand, mode, f"caller forced kind={mode}; {cand.bytes}B <= cap {cap}B"

    feasible = [c for c in candidates.values() if c.bytes <= cap]
    if not feasible:
        raise PackageTooLarge(cap, {k: v.info(cap) for k, v in candidates.items()}, mode)
    # Smallest body first; tie -> full (one shared section, works from any
    # earlier version and needs no base match).
    chosen = sorted(feasible, key=lambda c: (c.bytes, 0 if c.kind == "full" else 1))[0]
    reason = (
        f"auto-selected {chosen.kind}: smallest fitting body "
        f"({chosen.bytes}B <= {cap}B); "
        f"full={candidates['full'].bytes}B, delta={candidates['delta'].bytes}B"
    )
    return chosen, chosen.kind, reason


# ---------------------------------------------------------------------------
# Parsing / validation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Section:
    station_code: int
    station: str | None          # "A" / "B" / None for shared
    base_version: int
    base_digest_hex: str
    entries: tuple[tuple[int, float], ...]

    @property
    def entry_count(self) -> int:
        return len(self.entries)


@dataclass(frozen=True)
class ParsedPackage:
    raw: bytes
    kind: int
    kind_name: str
    target_version: int
    n_params: int
    target_digest_hex: str
    sections: tuple[Section, ...]
    package_sha256: str

    def section_for(self, side: str) -> Section:
        code = C.SIDE_CODES[side.upper()]
        for sec in self.sections:
            if sec.station_code == code:
                return sec
        raise InstallRejected(
            "wrong_station",
            f"package kind={self.kind_name} has no section for station {side}",
            http_status=409,
        )

    def shared_full_section(self) -> Section:
        for sec in self.sections:
            if sec.station_code == STATION_CODE_SHARED:
                return sec
        raise PackageFormatError("full package has no SHARED section")


def _parse_section(buf: bytes, offset: int) -> tuple[Section, int]:
    if offset + SECTION_PREFIX_BYTES > len(buf):
        raise PackageFormatError("section prefix truncated")
    code, base_version, base_digest, count = struct.unpack_from(
        SECTION_PREFIX_STRUCT, buf, offset
    )
    offset += SECTION_PREFIX_BYTES
    entries: list[tuple[int, float]] = []
    for _ in range(count):
        if offset + ENTRY_BYTES > len(buf):
            raise PackageFormatError("section entry truncated")
        idx, value = struct.unpack_from("<Hd", buf, offset)
        offset += ENTRY_BYTES
        if not (0 <= idx < C.N_PARAMS):
            raise PackageFormatError(f"coordinate index {idx} out of range")
        if value != value or value in (float("inf"), float("-inf")):
            raise PackageFormatError("non-finite weight in package entry")
        entries.append((int(idx), float(value)))
    station = None
    if code in C.SIDE_NAMES:
        station = C.SIDE_NAMES[code]
    elif code != STATION_CODE_SHARED:
        raise PackageFormatError(f"unknown station code {code}")
    return (
        Section(
            station_code=code,
            station=station,
            base_version=int(base_version),
            base_digest_hex=base_digest.hex(),
            entries=tuple(entries),
        ),
        offset,
    )


def parse_package(raw: bytes) -> ParsedPackage:
    """Fully validate structure and integrity; raise PackageFormatError."""
    if not isinstance(raw, (bytes, bytearray)):
        raise PackageFormatError("package body must be bytes")
    raw = bytes(raw)
    if len(raw) < HEADER_BYTES + DIGEST_BYTES + DIGEST_BYTES:
        raise PackageFormatError(f"package too short: {len(raw)} bytes")

    magic, version, kind, _flags, _reserved, n_params, n_sections, target_version, payload_len = (
        struct.unpack_from(HEADER_STRUCT, raw, 0)
    )
    if magic != PKG_MAGIC:
        raise PackageFormatError(f"bad magic {magic!r}; not an RPKG package")
    if version != PKG_FORMAT_VERSION:
        raise PackageFormatError(f"unsupported package format version {version}")
    if kind not in KIND_NAMES:
        raise PackageFormatError(f"unknown package kind code {kind}")
    if n_params != C.N_PARAMS:
        raise PackageFormatError(f"package n_params={n_params} != model {C.N_PARAMS}")
    expected_len = HEADER_BYTES + DIGEST_BYTES + payload_len + DIGEST_BYTES
    if len(raw) != expected_len:
        raise PackageFormatError(
            f"length mismatch: body is {len(raw)}B but header declares {expected_len}B"
        )

    # Integrity trailer first (covers header + target digest + payload).
    trailer = raw[-DIGEST_BYTES:]
    actual_trailer = hashlib.sha256(raw[:-DIGEST_BYTES]).digest()
    if not hmac.compare_digest(trailer, actual_trailer):
        raise PackageFormatError("package SHA-256 trailer mismatch (corrupt or tampered)")

    target_digest = raw[HEADER_BYTES:HEADER_BYTES + DIGEST_BYTES]
    payload_start = HEADER_BYTES + DIGEST_BYTES
    payload = raw[payload_start:payload_start + payload_len]

    sections: list[Section] = []
    offset = 0
    for _ in range(n_sections):
        sec, offset = _parse_section(payload, offset)
        sections.append(sec)
    if offset != len(payload):
        raise PackageFormatError(f"payload has {len(payload) - offset} trailing byte(s)")

    # Kind/section consistency.
    if kind == KIND_FULL:
        if n_sections != 1 or sections[0].station_code != STATION_CODE_SHARED:
            raise PackageFormatError("full package must contain exactly one SHARED section")
        sec = sections[0]
        if sec.base_version != 0 or any(b != 0 for b in bytes.fromhex(sec.base_digest_hex)):
            raise PackageFormatError("full section must carry zero base metadata")
        idxs = [i for i, _ in sec.entries]
        if len(idxs) != C.N_PARAMS or sorted(idxs) != list(range(C.N_PARAMS)):
            raise PackageFormatError(
                f"full section must cover all {C.N_PARAMS} coordinates exactly once"
            )
    else:
        if n_sections != 2:
            raise PackageFormatError("delta package must contain exactly two sections (A and B)")
        codes = sorted(s.station_code for s in sections)
        if codes != sorted(C.SIDE_CODES.values()):
            raise PackageFormatError("delta package sections must be exactly stations A and B")

    return ParsedPackage(
        raw=raw,
        kind=kind,
        kind_name=KIND_NAMES[kind],
        target_version=int(target_version),
        n_params=int(n_params),
        target_digest_hex=target_digest.hex(),
        sections=tuple(sections),
        package_sha256=hashlib.sha256(raw).hexdigest(),
    )


# ---------------------------------------------------------------------------
# Pure install decision (used by the station service + self-tests)
# ---------------------------------------------------------------------------

@dataclass
class InstallOutcome:
    action: str                 # "installed" | "already_installed"
    station: str
    target_version: int
    previous_version: int
    weights: list[float]        # the live weights after the decision
    changed: bool
    package_sha256: str
    package_bytes: int
    kind: str
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "ok": True,
            "action": self.action,
            "station": self.station,
            "kind": self.kind,
            "previous_version": self.previous_version,
            "version": self.target_version,
            "changed": self.changed,
            "package_bytes": self.package_bytes,
            "package_sha256": self.package_sha256,
            "weights": self.weights,
            "weight_sha256": weights_digest(self.weights),
            "detail": self.detail,
        }


def _restore_full_target(pkg: ParsedPackage) -> list[float]:
    sec = pkg.shared_full_section()
    w = [0.0] * C.N_PARAMS
    for idx, value in sec.entries:
        w[idx] = value
    return w


def install_decision(raw: bytes, side: str, current_version: int,
                      current_weights) -> InstallOutcome:
    """Validate ``raw`` against one station's live state and decide.

    Raises :class:`PackageFormatError` for bad bytes and
    :class:`InstallRejected` for rule violations.  On rejection the caller's
    current model is left untouched (this function is pure).
    """
    side = side.upper()
    if side not in C.SIDE_CODES:
        raise ValueError(f"unknown station side {side!r}")
    cur_w = coerce_weights(current_weights, "current_weights")
    cur_digest = weights_digest(cur_w)
    pkg = parse_package(raw)
    tv = pkg.target_version

    # Rule 1: downgrade is always rejected.
    if tv < current_version:
        raise InstallRejected(
            "downgrade",
            f"package target version {tv} is older than station {side} current "
            f"version {current_version}; downgrades are refused and the current "
            f"model stays active",
        )

    # Rule 2: same version.  Identical target weights -> idempotent success;
    #         same version with different weights -> rejected.
    if tv == current_version:
        if hmac.compare_digest(pkg.target_digest_hex, cur_digest):
            return InstallOutcome(
                action="already_installed",
                station=side,
                target_version=tv,
                previous_version=current_version,
                weights=cur_w,
                changed=False,
                package_sha256=pkg.package_sha256,
                package_bytes=len(raw),
                kind=pkg.kind_name,
                detail=f"station {side} already runs version {tv} with identical weights; "
                       f"reinstall is a no-op success",
            )
        raise InstallRejected(
            "same_version_different_weights",
            f"package targets version {tv} but station {side} already has version {tv} "
            f"with different weights (package target sha256={pkg.target_digest_hex[:16]}…, "
            f"live sha256={cur_digest[:16]}…); same-version weight conflicts are refused",
        )

    # Rule 3: strictly newer target version.
    if pkg.kind == KIND_FULL:
        new_w = _restore_full_target(pkg)
        rule_detail = "full package restores all 22 weights; any earlier version accepted"
    else:
        sec = pkg.section_for(side)
        if sec.base_version != current_version:
            raise InstallRejected(
                "base_version_mismatch",
                f"delta section for station {side} is generated against base version "
                f"{sec.base_version}, but the station currently runs version "
                f"{current_version}; delta packages must match the live base version",
            )
        if not hmac.compare_digest(sec.base_digest_hex, cur_digest):
            raise InstallRejected(
                "base_weights_mismatch",
                f"delta base weights digest {sec.base_digest_hex[:16]}… does not match "
                f"station {side} live weights {cur_digest[:16]}…; the delta was generated "
                f"from a different base model",
            )
        new_w = list(cur_w)
        for idx, value in sec.entries:
            new_w[idx] = value
        rule_detail = (
            f"delta matched base v{sec.base_version} + weights digest; "
            f"applied {sec.entry_count} changed coordinate(s) exactly"
        )

    # The restored vector must be bit-exactly the package's declared target.
    if weights_digest(new_w) != pkg.target_digest_hex:
        raise InstallRejected(
            "restore_check_failed",
            "restored weights do not match the package target digest; refusing to enable",
        )

    return InstallOutcome(
        action="installed",
        station=side,
        target_version=tv,
        previous_version=current_version,
        weights=new_w,
        changed=True,
        package_sha256=pkg.package_sha256,
        package_bytes=len(raw),
        kind=pkg.kind_name,
        detail=rule_detail,
    )
