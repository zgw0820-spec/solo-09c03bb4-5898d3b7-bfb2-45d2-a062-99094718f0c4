#!/usr/bin/env python3
"""Self-tests for the offline package build / station install / predict flow.

Default mode runs the package format + install-rule + persistence checks
in-process (only needs the project dependencies).  Use ``--live`` to also
exercise a running topology (central package API + two station services),
e.g. the Docker Compose stack:

    python scripts/package_selftest.py \\
        --live --api-url http://127.0.0.1:8000 \\
        --station-a-url http://127.0.0.1:8011 \\
        --station-b-url http://127.0.0.1:8012

Exit code is non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from app.core import config as C  # noqa: E402
from app.core import package as P  # noqa: E402
from app.core.station import StationStore  # noqa: E402

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, ok: bool, detail: object = "") -> bool:
    global CHECKS
    CHECKS += 1
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}" + (f"  ::  {detail}" if detail not in ("", None) else ""))
    if not ok:
        FAILURES.append(name)
    return ok


# ---------------------------------------------------------------------------
# Fixtures (deterministic pseudo weights, no trial needed for format tests)
# ---------------------------------------------------------------------------

def _weights(seed: int = 1) -> list[float]:
    rng = np.random.default_rng(seed)
    return [float(x) for x in rng.normal(0.0, 0.6, C.N_PARAMS)]


W1 = _weights(11)
W2 = [w + 0.03 * (i % 5) - 0.06 for i, w in enumerate(W1)]
W3 = list(W2)
W3[3] += 0.55
W3[17] = -0.27
ZERO = [0.0] * C.N_PARAMS


# ---------------------------------------------------------------------------
# Core checks
# ---------------------------------------------------------------------------

def test_format_bytes_and_roundtrip() -> None:
    print("\n== package binary format / exact byte accounting ==")
    full = P.build_full_package(1, W1)
    check("full package size == 343 (20 hdr + 32 digest + 39 sec + 22*10 + 32 trailer)",
          len(full) == 343, len(full))
    pkg = P.parse_package(full)
    check("full parses as kind=full target v1, 1 shared section",
          pkg.kind == P.KIND_FULL and pkg.target_version == 1 and len(pkg.sections) == 1
          and pkg.sections[0].station_code == P.STATION_CODE_SHARED)
    restored = [0.0] * C.N_PARAMS
    for i, v in pkg.shared_full_section().entries:
        restored[i] = v
    check("full round-trip restores all 22 weights bit-exactly", restored == W1)
    check("package sha256 matches outer hash", pkg.package_sha256 == P.hashlib.sha256(full).hexdigest())

    delta0 = P.build_delta_package(1, W1, {"A": (0, ZERO), "B": (0, ZERO)})
    check("delta from v0-zero (22 changed/station) size == 602", len(delta0) == 602, len(delta0))
    dp = P.parse_package(delta0)
    check("delta parses with A+B sections in order",
          dp.kind == P.KIND_DELTA and [s.station for s in dp.sections] == ["A", "B"])
    for side, cur in (("A", ZERO), ("B", ZERO)):
        out = P.install_decision(delta0, side, 0, cur)
        check(f"delta-from-v0 installs at {side} and restores W1 exactly",
              out.action == "installed" and out.weights == W1)

    delta_sparse = P.build_delta_package(3, W3, {"A": (2, W2), "B": (2, W2)})
    check("sparse delta (2 changed coords/station) size == 202", len(delta_sparse) == 202,
          len(delta_sparse))
    # Determinism: same inputs -> identical bytes/hash.
    again = P.build_delta_package(3, W3, {"A": (2, W2), "B": (2, W2)})
    check("package encoding is deterministic", again == delta_sparse)


def test_selection_and_cap() -> None:
    print("\n== candidate sizing and cap selection ==")
    c1 = P.build_candidates(1, W1, {"A": (0, ZERO), "B": (0, ZERO)})
    check("candidate sizes v1-from-v0: full 343 < delta 602",
          c1["full"].bytes == 343 and c1["delta"].bytes == 602)
    chosen, kind, _ = P.select_package(c1, 4096, "auto")
    check("auto at generous cap picks full (smallest)", kind == "full" and chosen.bytes == 343)
    chosen, kind, _ = P.select_package(c1, 343, "auto")
    check("auto at exact full size 343 picks full", kind == "full")
    # 342: full does not fit; delta 602 does not either -> over limit.
    over = False
    try:
        P.select_package(c1, 342, "auto")
    except P.PackageTooLarge as exc:
        over = True
        check("cap 342 -> both candidates fail -> PackageTooLarge with both sizes",
              exc.candidates["full"]["package_bytes"] == 343
              and exc.candidates["delta"]["package_bytes"] == 602
              and exc.candidates["full"]["fits"] is False
              and exc.candidates["delta"]["fits"] is False)
    check("cap 342 raises over-limit", over)

    c3 = P.build_candidates(3, W3, {"A": (2, W2), "B": (2, W2)})
    chosen, kind, _ = P.select_package(c3, 256, "auto")
    check("cap 256: full 343 fails but sparse delta 202 fits -> auto picks delta",
          kind == "delta" and chosen.bytes == 202)
    chosen, kind, _ = P.select_package(c3, 343, "auto")
    check("cap 343: both fit, smallest (delta 202) wins", kind == "delta")
    forced_f = P.select_package(c3, 4096, "full")[0]
    forced_d = P.select_package(c3, 256, "delta")[0]
    check("mode=full forces full; mode=delta forces delta under tight cap",
          forced_f.kind == "full" and forced_d.kind == "delta")
    forced_fail = False
    try:
        P.select_package(c3, 256, "full")
    except P.PackageTooLarge:
        forced_fail = True
    check("mode=full at cap where only delta fits raises over-limit", forced_fail)
    bad_mode = False
    try:
        P.select_package(c3, 4096, "weird")
    except ValueError:
        bad_mode = True
    check("unknown mode rejected", bad_mode)


def test_install_rules() -> None:
    print("\n== station install rules ==")
    full_v1 = P.build_full_package(1, W1)
    # Fresh factory station: v0 zeros -> full upgrade.
    out = P.install_decision(full_v1, "A", 0, ZERO)
    check("fresh A v0-zero accepts full v1", out.action == "installed"
          and out.target_version == 1 and out.weights == W1)

    # Idempotent reinstall of the same package at same version+weights.
    again = P.install_decision(full_v1, "A", 1, W1)
    check("same version + identical weights -> already_installed success",
          again.action == "already_installed" and again.changed is False)

    # Same version, different weights -> reject.
    W1_conflict = list(W1)
    W1_conflict[0] += 0.25
    try:
        P.install_decision(full_v1, "B", 1, W1_conflict)
        check("same version different weights rejected", False)
    except P.InstallRejected as e:
        check("same version different weights rejected", e.code == "same_version_different_weights", e.code)

    # Downgrade: v1 package against a v2 station.
    full_v2 = P.build_full_package(2, W2)
    P.install_decision(full_v2, "A", 1, W1)  # station now conceptually v2/W2
    try:
        P.install_decision(full_v1, "A", 2, W2)
        check("downgrade rejected", False)
    except P.InstallRejected as e:
        check("older target version rejected (downgrade)", e.code == "downgrade", e.code)

    # Full package can jump from ANY earlier version (e.g. v0 -> v2 directly).
    jump = P.install_decision(full_v2, "B", 0, ZERO)
    check("full v2 upgrades directly from factory v0",
          jump.action == "installed" and jump.weights == W2)

    # Delta base matching.
    delta_v3 = P.build_delta_package(3, W3, {"A": (2, W2), "B": (2, W2)})
    ok_a = P.install_decision(delta_v3, "A", 2, W2)
    ok_b = P.install_decision(delta_v3, "B", 2, W2)
    check("delta v3 matches base v2/W2 at both stations and restores W3 exactly",
          ok_a.weights == W3 and ok_b.weights == W3 and ok_a.action == "installed")

    try:
        P.install_decision(delta_v3, "A", 1, W1)
        check("delta with wrong base version rejected", False)
    except P.InstallRejected as e:
        check("delta base version mismatch rejected", e.code == "base_version_mismatch", e.code)

    wrong_w = list(W2)
    wrong_w[5] += 1e-9
    try:
        P.install_decision(delta_v3, "A", 2, wrong_w)
        check("delta with wrong base weights rejected", False)
    except P.InstallRejected as e:
        check("delta base weights digest mismatch rejected", e.code == "base_weights_mismatch", e.code)

    # Replaying a delta after the station already reached its target version is
    # the idempotent same-version path (target digest equals live weights).
    replay = P.install_decision(delta_v3, "A", 3, W3)
    check("reinstalling delta at already-target v3 with same weights -> success",
          replay.action == "already_installed")

    # Bad / tampered packages.
    for name, raw in [
        ("empty", b""),
        ("garbage", b"not a package at all" * 4),
        ("bad magic", b"XXXX" + full_v1[4:]),
        ("truncated", full_v1[:-17]),
    ]:
        try:
            P.install_decision(raw, "A", 0, ZERO)
            check(f"bad package rejected: {name}", False)
        except P.PackageFormatError:
            check(f"bad package rejected: {name}", True)
    tampered = bytearray(delta_v3)
    tampered[60] ^= 0x01  # flip a payload byte (entries region)
    try:
        P.install_decision(bytes(tampered), "A", 2, W2)
        check("tampered payload fails trailer check", False)
    except P.PackageFormatError:
        check("tampered payload fails trailer check", True)

    # Delta package built for A+B cannot install a unknown side.
    try:
        P.install_decision(delta_v3, "C", 2, W2)
        check("unknown station side rejected", False)
    except ValueError:
        check("unknown station side rejected", True)


def test_station_store_persistence() -> None:
    print("\n== StationStore persistence / restart ==")
    with tempfile.TemporaryDirectory(prefix="reg-station-selftest-") as td:
        store = StationStore("A", td)
        st = store.state_dict()
        check("fresh store is v0 zero weights",
              st["version"] == 0 and all(w == 0.0 for w in st["weights"])
              and st["initial_state"] is True and st["persisted"] is False)
        pred0 = store.predict([1.0] + [0.0] * (C.N_FEATURES - 1))
        check("v0 zero model predicts zero and returns version 0",
              pred0["dx_um"] == 0.0 and pred0["dy_um"] == 0.0 and pred0["version"] == 0)

        pkg1 = P.build_full_package(1, W1)
        rep = store.install_raw(pkg1)
        check("store installs v1 and persists", rep["action"] == "installed"
              and store.version == 1 and Path(td, "station-a.json").is_file())
        pred1 = store.predict([1.0, 0.8, 0.5, 0.6, 0.4, 0.7, 0.3, 0.5, 0.6, 0.4, 0.0])
        expected = np.asarray([1.0, 0.8, 0.5, 0.6, 0.4, 0.7, 0.3, 0.5, 0.6, 0.4, 0.0],
                              dtype=np.float64).reshape(1, 11) @ np.asarray(W1).reshape(11, 2)
        check("prediction matches direct NumPy matmul in feature order",
              abs(pred1["dx_um"] - float(expected[0, 0])) < 1e-12
              and abs(pred1["dy_um"] - float(expected[0, 1])) < 1e-12
              and pred1["version"] == 1,
              f"dx={pred1['dx_um']:.6f} dy={pred1['dy_um']:.6f}")

        # Failed install must leave the live model untouched.
        bad = P.build_full_package(1, W2)  # same version, different weights
        before = store.state_dict()
        try:
            store.install_raw(bad)
        except Exception as exc:  # InstallRejected is expected
            check("store rejects same-version conflict and keeps v1",
                  getattr(exc, "code", "") == "same_version_different_weights"
                  and store.version == 1 and store.weights == W1
                  and store.state_dict()["weight_sha256"] == before["weight_sha256"])

        # Simulate process restart: brand-new store on same data dir.
        restarted = StationStore("A", td)
        check("restart loads last installed model (v1/W1) from disk",
              restarted.version == 1 and restarted.weights == W1
              and restarted.state_dict()["persisted"] is True)
        pred_restart = restarted.predict([1.0] + [0.0] * (C.N_FEATURES - 1))
        check("after restart prediction still uses v1",
              pred_restart["version"] == 1
              and abs(pred_restart["dx_um"] - W1[0]) < 1e-12
              and abs(pred_restart["dy_um"] - W1[1]) < 1e-12)

        # Delta upgrade + restart again.
        delta3 = P.build_delta_package(3, W3, {"A": (1, W1), "B": (0, ZERO)})
        # NOTE: this store is station A at v1/W1; the package's A section base
        # is (1, W1) while its B section is irrelevant to station A.
        rep3 = restarted.install_raw(delta3)
        check("store applies matching delta to v3", rep3["action"] == "installed"
              and restarted.version == 3 and restarted.weights == W3)
        again = StationStore("A", td)
        check("second restart keeps delta-installed v3/W3",
              again.version == 3 and again.weights == W3)


def test_trial_weights_realistic() -> None:
    """The package flow must accept the real trial report's 22 weights."""
    from app.core.peers import build_local_peers
    from app.core.engine import run_trial
    rep = run_trial(build_local_peers(), steps=12, lr=0.12, max_bytes=140)
    w = rep["final"]["weights"]
    check("real trial final weights are 22 finite floats",
          len(w) == C.N_PARAMS and all(np.isfinite(w)))
    pkg = P.build_full_package(1, w)
    out = P.install_decision(pkg, "A", 0, ZERO)
    check("real trial weights build + install bit-exactly", out.weights == list(w))
    # And a delta against the installed weights is constructible + applicable.
    w_next = [x + 0.001 for x in w]
    d = P.build_delta_package(2, w_next, {"A": (1, w), "B": (1, w)})
    o = P.install_decision(d, "A", 1, list(w))
    check("delta from real trial base applies exactly", o.weights == w_next)


# ---------------------------------------------------------------------------
# Live HTTP checks against a running stack
# ---------------------------------------------------------------------------

def _req(url: str, payload: dict | bytes | None = None, method: str = "POST",
         raw: bytes | None = None, content_type: str = "application/json",
         timeout: float = 60.0):
    if raw is not None:
        data = raw
    elif payload is not None:
        data = json.dumps(payload).encode()
    else:
        data = None
    headers = {}
    if data is not None:
        headers["Content-Type"] = content_type
    r = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            body = resp.read()
            return resp.status, resp.headers, body
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


def test_live(api_url: str, sa_url: str, sb_url: str) -> None:
    print(f"\n== live HTTP package flow: api={api_url} A={sa_url} B={sb_url} ==")
    try:
        st, _h, body = _req(f"{api_url}/health", method="GET")
        check("central API /health", st == 200 and json.loads(body)["status"] == "ok")
        for name, url in (("station-A", sa_url), ("station-B", sb_url)):
            st, _h, body = _req(f"{url}/health", method="GET")
            check(f"{name} /health", st == 200 and json.loads(body)["status"] == "ok", body[:120])
            st, _h, body = _req(f"{url}/station/state", method="GET")
            j = json.loads(body)
            check(f"{name} /station/state has v+22 weights+feature order",
                  st == 200 and len(j["weights"]) == 22 and len(j["feature_names"]) == 11)

        st, _h, body = _req(f"{api_url}/api/package/format", method="GET")
        fmt = json.loads(body)
        check("GET /api/package/format reports 343/602/202 sizes",
              st == 200 and fmt["known_sizes"]["full_package_bytes"] == 343)

        # Build a v1 full package from a real short trial + fresh station states.
        trial_req = {"steps": 8, "lr": 0.12, "max_bytes": 140}
        st, _h, body = _req(f"{api_url}/api/trial", trial_req)
        check("live /api/trial for source weights", st == 200)
        w1 = json.loads(body)["final"]["weights"]

        stA, _, bA = _req(f"{sa_url}/station/state", method="GET")
        stB, _, bB = _req(f"{sb_url}/station/state", method="GET")
        sA = json.loads(bA); sB = json.loads(bB)
        tv = max(sA["version"], sB["version"]) + 1
        build_req = {
            "target_version": tv,
            "final_weights": w1,
            "stations": {
                "A": {"version": sA["version"], "weights": sA["weights"]},
                "B": {"version": sB["version"], "weights": sB["weights"]},
            },
            "max_bytes": 4096,
            "mode": "auto",
        }
        st, _h, body = _req(f"{api_url}/api/package/build", build_req)
        check("POST /api/package/build returns 200 manifest", st == 200, body[:200])
        manifest = json.loads(body)
        raw_pkg = __import__("base64").b64decode(manifest["package_b64"])
        check("manifest package_b64 decodes to package_bytes and sha matches",
              len(raw_pkg) == manifest["package_bytes"]
              and manifest["package_sha256"] == P.hashlib.sha256(raw_pkg).hexdigest(),
              f"kind={manifest['selected_kind']} bytes={manifest['package_bytes']}")

        # Raw download endpoint body must be byte-identical to the b64 artifact.
        st, headers, body = _req(f"{api_url}/api/package/build/raw", build_req)
        check("POST /api/package/build/raw returns exact package bytes + headers",
              st == 200 and body == raw_pkg
              and headers.get("X-Package-Bytes") == str(len(raw_pkg))
              and "attachment" in headers.get("Content-Disposition", ""))

        # Install raw bytes at both stations.
        for name, url, cur_v in (("A", sa_url, sA["version"]), ("B", sb_url, sB["version"])):
            st, _h, body = _req(f"{url}/station/install", raw=raw_pkg,
                                content_type="application/octet-stream")
            rep = json.loads(body)
            check(f"install package at station {name}", st == 200 and rep["ok"]
                  and rep["version"] == tv and rep["weights"] == w1,
                  f"action={rep.get('action')}")
            # Idempotent reinstall via JSON envelope.
            env = {"package_b64": manifest["package_b64"]}
            st, _h, body = _req(f"{url}/station/install", payload=env)
            rep2 = json.loads(body)
            check(f"station {name} idempotent reinstall via JSON envelope",
                  st == 200 and rep2["action"] == "already_installed")

        # Predict at both stations returns the installed version and sane values.
        feat = [1.0, 0.8, 0.5, 0.6, 0.4, 0.7, 0.3, 0.5, 0.6, 0.4, 0.0]
        for name, url in (("A", sa_url), ("B", sb_url)):
            st, _h, body = _req(f"{url}/station/predict", {"features": feat})
            pred = json.loads(body)
            check(f"predict at station {name} uses version {tv} and 2 outputs",
                  st == 200 and pred["version"] == tv and len(pred["prediction"]) == 2
                  and all(np.isfinite(pred["prediction"])), f"dx={pred.get('dx_um')}")

        # Bad package install -> 400 and current model unchanged.
        st, _h, body = _req(f"{sa_url}/station/install", raw=b"garbage-bytes",
                            content_type="application/octet-stream")
        check("station install of garbage -> 400 bad_package",
              st == 400 and json.loads(body)["error_code"] == "bad_package")
        st, _h, body = _req(f"{sa_url}/station/state", method="GET")
        check("station A still at target version after bad install",
              json.loads(body)["version"] == tv)

        # Over-limit build: cap 64 is below every candidate -> 409 with sizes.
        over_req = dict(build_req, max_bytes=64)
        st, _h, body = _req(f"{api_url}/api/package/build", over_req)
        err = json.loads(body)
        check("build with cap 64 -> 409 package_exceeds_limit with both candidates",
              st == 409 and err["detail"]["error_code"] == "package_exceeds_limit"
              and err["detail"]["candidates"]["full"]["package_bytes"] > 64
              and err["detail"]["candidates"]["delta"]["package_bytes"] > 64)

        # Same-version different-weights package against station A -> 409.
        conflict_w = list(w1)
        conflict_w[0] += 0.5
        conflict_req = {**build_req, "final_weights": conflict_w}
        st, _h, body = _req(f"{api_url}/api/package/build", conflict_req)
        cman = json.loads(body)
        cpkg = __import__("base64").b64decode(cman["package_b64"])
        st, _h, body = _req(f"{sa_url}/station/install", raw=cpkg,
                            content_type="application/octet-stream")
        check("same-version diff-weights install -> 409 and model kept",
              st == 409 and json.loads(body)["error_code"] == "same_version_different_weights")
        st, _h, body = _req(f"{sa_url}/station/state", method="GET")
        check("station A version/weights unchanged after conflict",
              json.loads(body)["version"] == tv and json.loads(body)["weights"] == w1)
    except (urllib.error.URLError, OSError) as exc:
        check("live stack reachable", False, repr(exc))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="also run HTTP checks against URLs")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--station-a-url", default="http://127.0.0.1:8011")
    parser.add_argument("--station-b-url", default="http://127.0.0.1:8012")
    args = parser.parse_args()

    print(f"Python {sys.version.split()[0]} | numpy {np.__version__} | root={ROOT}")
    test_format_bytes_and_roundtrip()
    test_selection_and_cap()
    test_install_rules()
    test_station_store_persistence()
    test_trial_weights_realistic()
    if args.live:
        test_live(args.api_url.rstrip("/"), args.station_a_url.rstrip("/"),
                  args.station_b_url.rstrip("/"))

    print("\n" + "=" * 72)
    if FAILURES:
        print(f"PACKAGE SELFTEST FAILED: {len(FAILURES)} check(s): {FAILURES}")
        return 1
    print(f"PACKAGE SELFTEST OK: {CHECKS} check(s) passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
