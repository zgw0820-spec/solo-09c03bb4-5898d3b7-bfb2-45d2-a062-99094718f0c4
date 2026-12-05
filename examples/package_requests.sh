#!/usr/bin/env bash
# ============================================================================
# 离线包交付全流程：制包 (central :8000) -> 携带 .rpkg -> 工位 A(:8011)/
# 工位 B(:8012) 安装 -> 预测。同时演示幂等重装、超限 409、坏包 400、
# 同号异权 409、降版 409 以及差量包在小字节上限下被选中。
#
# 前置：docker compose up --build（或 ./scripts/run_local.sh，本机五进程）。
# 用法：
#   ./examples/package_requests.sh
#   API_URL=http://localhost:8000 \
#   STATION_A_URL=http://127.0.0.1:8011 \
#   STATION_B_URL=http://127.0.0.1:8012 \
#   ./examples/package_requests.sh
#
# 只依赖 curl 与 python3（标准库）。所有产物落在 WORK_DIR（默认 /tmp/reg-package-demo）。
# 脚本可重复执行：目标版号按两站当前最高版号 +1 动态取值。
# ============================================================================
set -euo pipefail

API_URL="${API_URL:-http://localhost:8000}"
SA_URL="${STATION_A_URL:-http://127.0.0.1:8011}"
SB_URL="${STATION_B_URL:-http://127.0.0.1:8012}"
WORK_DIR="${WORK_DIR:-/tmp/reg-package-demo}"
PY="${PYTHON:-python3}"
mkdir -p "$WORK_DIR"

c_green='\033[1;32m'; c_cyan='\033[1;36m'; c_yellow='\033[1;33m'; c_off='\033[0m'
section() { printf '\n%b======================================================================\n%b %s\n%b======================================================================%b\n' \
  "$c_cyan" "$c_cyan" "$1" "$c_cyan" "$c_off"; }
show_cmd() { printf '%b$ %s%b\n' "$c_yellow" "$2" "$c_off"; }
pp() { "$PY" -m json.tool 2>/dev/null || cat; }
# expect_status <expected_code> <actual_code> <label>
expect_status() {
  local want="$1" got="$2" label="$3"
  if [ "$got" = "$want" ]; then
    printf '%b[OK]%b %s -> HTTP %s\n' "$c_green" "$c_off" "$label" "$got"
  else
    printf '%b[FAIL]%b %s -> HTTP %s (expected %s)\n' '\033[1;31m' "$c_off" "$label" "$got" "$want"
    exit 1
  fi
}

cd "$WORK_DIR"

# ----------------------------------------------------------------------------
section "00 健康检查：制包 API 与两个离线工位"
show_cmd "" "curl -sS $API_URL/health ; curl -sS $SA_URL/health ; curl -sS $SB_URL/health"
curl -sS "$API_URL/health" | pp
curl -sS "$SA_URL/health" | pp
curl -sS "$SB_URL/health" | pp

# ----------------------------------------------------------------------------
section "01 检修员先读取两站现行版号与权重（制包 API 的入参）"
show_cmd "" "curl -sS $SA_URL/station/state -o stateA.json"
curl -sS "$SA_URL/station/state" -o stateA.json
curl -sS "$SB_URL/station/state" -o stateB.json
"$PY" - <<'PY'
import json
for side in ("A", "B"):
    d = json.load(open(f"state{side}.json"))
    print(f"station {side}: version={d['version']} weights={len(d['weights'])} dims "
          f"initial={d['initial_state']} state_file={d['state_file']}")
PY

# ----------------------------------------------------------------------------
section "02 中心试跑，取最终权重（22 维，顺序见 /api/package/format）"
TRIAL_STEPS="${TRIAL_STEPS:-24}"
show_cmd "" "curl -sS -X POST $API_URL/api/trial -H 'Content-Type: application/json' \
  -d '{\"steps\":$TRIAL_STEPS,\"lr\":0.12,\"max_bytes\":140}' -o trial.json"
curl -sS -X POST "$API_URL/api/trial" -H 'Content-Type: application/json' \
  -d "{\"steps\":$TRIAL_STEPS,\"lr\":0.12,\"max_bytes\":140}" -o trial.json
"$PY" - <<'PY'
import json
r = json.load(open("trial.json"))
json.dump(r["final"]["weights"], open("weights_v1.json", "w"))
print(f"trial final val_loss={r['final']['val_loss']:.6f}; extracted {len(r['final']['weights'])} weights")
PY

# 目标版号 = 两站当前最高版号 + 1（全新工位即 v1）
TV1="$("$PY" - <<'PY'
import json
a=json.load(open("stateA.json"))["version"]; b=json.load(open("stateB.json"))["version"]
print(max(a,b)+1)
PY
)"
echo "本次包目标版号 target_version=$TV1"

# 组装制包请求：试跑最终权重 + 目标版号 + 两站现行版号/权重 + 下载上限 4096 B
"$PY" - "$TV1" <<'PY'
import json, sys
tv = int(sys.argv[1])
sa = json.load(open("stateA.json")); sb = json.load(open("stateB.json"))
w = json.load(open("weights_v1.json"))
req = {
    "target_version": tv,
    "final_weights": w,
    "stations": {
        "A": {"version": sa["version"], "weights": sa["weights"]},
        "B": {"version": sb["version"], "weights": sb["weights"]},
    },
    "max_bytes": 4096,
    "mode": "auto",
}
json.dump(req, open("build_v1_req.json", "w"), ensure_ascii=False)
print("wrote build_v1_req.json")
PY

# ----------------------------------------------------------------------------
section "03 制包 API：POST $API_URL/api/package/build（上限 4096B，auto 选最小可装包型）"
show_cmd "" "curl -sS -X POST $API_URL/api/package/build -H 'Content-Type: application/json' \
  --data-binary @build_v1_req.json -o build_v1_resp.json"
curl -sS -X POST "$API_URL/api/package/build" -H 'Content-Type: application/json' \
  --data-binary @"build_v1_req.json" -o build_v1_resp.json
"$PY" - <<'PY'
import json, base64
r = json.load(open("build_v1_resp.json"))
print(f"selected_kind={r['selected_kind']}  package_bytes={r['package_bytes']}  sha256={r['package_sha256'][:24]}…")
print("reason:", r["selection_reason"])
for k, c in r["candidates"].items():
    print(f"  candidate {k:5s}: {c['package_bytes']:4d} B  fits@4096={c['fits']}")
raw = base64.b64decode(r["package_b64"])
open(f"regpkg-v{r['target_version']}-{r['selected_kind']}.rpkg", "wb").write(raw)
open("pkg_v1.rpkg", "wb").write(raw)
print(f"saved downloaded package: pkg_v1.rpkg ({len(raw)} bytes)")
PY
PKG_V1="pkg_v1.rpkg"
sha256sum "$PKG_V1"

# 等价的“直接下载正文”端点：响应体即包文件本身（字节上限就是对它记账）
section "03b 直连下载端点 /api/package/build/raw（响应体 = 下载正文，可直接存 .rpkg）"
show_cmd "" "curl -sS -X POST $API_URL/api/package/build/raw -H 'Content-Type: application/json' \
  --data-binary @build_v1_req.json -D raw_headers.txt -o pkg_v1_raw.rpkg"
curl -sS -X POST "$API_URL/api/package/build/raw" -H 'Content-Type: application/json' \
  --data-binary @"build_v1_req.json" -D raw_headers.txt -o pkg_v1_raw.rpkg
grep -iE 'HTTP/|X-Package-(Kind|Bytes|Sha256|Target)' raw_headers.txt || true
cmp "$PKG_V1" pkg_v1_raw.rpkg && echo "[OK] raw 下载体与 JSON 中 package_b64 解码结果逐字节一致"

# ----------------------------------------------------------------------------
section "04 携带包到工位 A/B 并安装（原始二进制正文上传）"
show_cmd "" "curl -sS -X POST $SA_URL/station/install -H 'Content-Type: application/octet-stream' \
  --data-binary @$PKG_V1"
curl -sS -X POST "$SA_URL/station/install" -H 'Content-Type: application/octet-stream' \
  --data-binary @"$PKG_V1" -o install_A_v1.json -w 'HTTP %{http_code}\n'
pp < install_A_v1.json
curl -sS -X POST "$SB_URL/station/install" -H 'Content-Type: application/octet-stream' \
  --data-binary @"$PKG_V1" -o install_B_v1.json -w 'HTTP %{http_code}\n'
pp < install_B_v1.json
"$PY" - <<'PY'
import json
for side in ("A", "B"):
    r = json.load(open(f"install_{side}_v1.json"))
    assert r["ok"] and r["action"] == "installed", r
    print(f"station {side}: enabled v{r['version']} ({r['kind']}, {r['package_bytes']}B, {r['detail']})")
PY

# ----------------------------------------------------------------------------
section "05 预测：按现有 11 个特征顺序传参，返回所用版号"
FEAT_A='{"features":[1.0, 0.82, 0.55, 0.61, -0.20, 0.15, 0.10, 0.05, 0.30, 0.40, 0.0]}'
FEAT_B='{"features":[1.0,-0.65,-0.15,-0.30, 0.75,-0.25, 0.20,-0.05,-0.20, 0.40, 1.0]}'
show_cmd "" "curl -sS -X POST $SA_URL/station/predict -H 'Content-Type: application/json' -d '$FEAT_A'"
echo "--- 工位 A（station_b=0）---"
curl -sS -X POST "$SA_URL/station/predict" -H 'Content-Type: application/json' -d "$FEAT_A" | pp
echo "--- 工位 B（station_b=1）---"
curl -sS -X POST "$SB_URL/station/predict" -H 'Content-Type: application/json' -d "$FEAT_B" | pp

# ----------------------------------------------------------------------------
section "06 同一包重复安装：同版同权 -> 成功且幂等（action=already_installed）"
show_cmd "" "curl -sS -X POST $SA_URL/station/install -H 'Content-Type: application/octet-stream' \
  --data-binary @$PKG_V1"
curl -sS -X POST "$SA_URL/station/install" -H 'Content-Type: application/octet-stream' \
  --data-binary @"$PKG_V1" | pp

# JSON 信封方式安装（package_b64）同样可用
"$PY" - <<'PY'
import json, base64
resp = json.load(open("build_v1_resp.json"))
json.dump({"package_b64": resp["package_b64"]}, open("install_envelope.json", "w"))
PY
curl -sS -X POST "$SB_URL/station/install" -H 'Content-Type: application/json' \
  --data-binary @install_envelope.json | pp

# ----------------------------------------------------------------------------
section "07 超限：把下载上限压到 64B（全量 343B、差量也 >64B）-> 409 package_exceeds_limit"
"$PY" - <<'PY'
import json
req = json.load(open("build_v1_req.json")); req["max_bytes"] = 64
json.dump(req, open("build_over_req.json", "w"))
PY
show_cmd "" "curl -sS -o overlimit_resp.json -w 'HTTP %{http_code}' -X POST $API_URL/api/package/build \
  -H 'Content-Type: application/json' --data-binary @build_over_req.json"
OVER_CODE="$(curl -sS -o overlimit_resp.json -w '%{http_code}' -X POST "$API_URL/api/package/build" \
  -H 'Content-Type: application/json' --data-binary @build_over_req.json)"
echo
expect_status 409 "$OVER_CODE" "both package kinds over cap=64"
pp < overlimit_resp.json

# ----------------------------------------------------------------------------
section "08 坏包安装 -> 400 bad_package，现行模型不受影响"
printf 'THIS_IS_NOT_AN_RPKG_PACKAGE' > bad.rpkg
BAD_CODE="$(curl -sS -o bad_install.json -w '%{http_code}' -X POST "$SA_URL/station/install" \
  -H 'Content-Type: application/octet-stream' --data-binary @bad.rpkg)"
expect_status 400 "$BAD_CODE" "garbage package rejected at station A"
pp < bad_install.json

# ----------------------------------------------------------------------------
section "09 第二轮真实试跑 -> v2 全量包升级（全量包允许从任一较早版本升级）"
curl -sS -X POST "$API_URL/api/trial" -H 'Content-Type: application/json' \
  -d '{"steps":30,"lr":0.12,"max_bytes":140}' -o trial2.json
"$PY" - <<'PY'
import json
r = json.load(open("trial2.json"))
json.dump(r["final"]["weights"], open("weights_v2.json", "w"))
print(f"second trial final val_loss={r['final']['val_loss']:.6f}")
PY
curl -sS "$SA_URL/station/state" -o stateA_now.json
curl -sS "$SB_URL/station/state" -o stateB_now.json
TV2="$("$PY" - <<'PY'
import json
a=json.load(open("stateA_now.json"))["version"]; b=json.load(open("stateB_now.json"))["version"]
print(max(a,b)+1)
PY
)"
echo "第二轮目标版号 target_version=$TV2（两站当前均为 v$TV1）"
"$PY" - "$TV2" <<'PY'
import json, sys
tv = int(sys.argv[1])
sa = json.load(open("stateA_now.json")); sb = json.load(open("stateB_now.json"))
w = json.load(open("weights_v2.json"))
req = {"target_version": tv, "final_weights": w,
       "stations": {"A": {"version": sa["version"], "weights": sa["weights"]},
                    "B": {"version": sb["version"], "weights": sb["weights"]}},
       "max_bytes": 4096, "mode": "auto"}
json.dump(req, open("build_v2_req.json", "w"))
PY
curl -sS -X POST "$API_URL/api/package/build" -H 'Content-Type: application/json' \
  --data-binary @"build_v2_req.json" -o build_v2_resp.json
"$PY" - <<'PY'
import json, base64
r = json.load(open("build_v2_resp.json"))
print(f"v2 selected={r['selected_kind']} bytes={r['package_bytes']} "
      f"(full={r['candidates']['full']['package_bytes']}, delta={r['candidates']['delta']['package_bytes']})")
open("pkg_v2.rpkg","wb").write(base64.b64decode(r["package_b64"]))
PY
curl -sS -X POST "$SA_URL/station/install" -H 'Content-Type: application/octet-stream' \
  --data-binary @pkg_v2.rpkg -o install_A_v2.json -w 'A install HTTP %{http_code}\n'
curl -sS -X POST "$SB_URL/station/install" -H 'Content-Type: application/octet-stream' \
  --data-binary @pkg_v2.rpkg -o install_B_v2.json -w 'B install HTTP %{http_code}\n'
"$PY" - <<'PY'
import json
for side in ("A","B"):
    r=json.load(open(f"install_{side}_v2.json"))
    assert r["ok"] and r["version"] is not None
    print(f"station {side} now at v{r['version']} action={r['action']}")
PY

# ----------------------------------------------------------------------------
section "10 降版拒绝：把 v$TV1 的旧包再装到已是 v$TV2 的工位 -> 409 downgrade"
DOWN_CODE="$(curl -sS -o downgrade_resp.json -w '%{http_code}' -X POST "$SA_URL/station/install" \
  -H 'Content-Type: application/octet-stream' --data-binary @$PKG_V1)"
expect_status 409 "$DOWN_CODE" "v$TV1 package into v$TV2 station A is a downgrade"
pp < downgrade_resp.json

# ----------------------------------------------------------------------------
section "11 同号异权拒绝：target=v$TV2 但权重被改动 -> 409，现行模型继续用 v$TV2"
"$PY" - <<'PY'
import json
req = json.load(open("build_v2_req.json"))
w = req["final_weights"]; w[0] = w[0] + 0.5
req["final_weights"] = w
json.dump(req, open("build_conflict_req.json", "w"))
PY
curl -sS -X POST "$API_URL/api/package/build" -H 'Content-Type: application/json' \
  --data-binary @build_conflict_req.json -o build_conflict_resp.json
"$PY" - <<'PY'
import json, base64
r=json.load(open("build_conflict_resp.json"))
open("pkg_conflict.rpkg","wb").write(base64.b64decode(r["package_b64"]))
PY
CONF_CODE="$(curl -sS -o conflict_install.json -w '%{http_code}' -X POST "$SA_URL/station/install" \
  -H 'Content-Type: application/octet-stream' --data-binary @pkg_conflict.rpkg)"
expect_status 409 "$CONF_CODE" "same version v$TV2 with different weights"
pp < conflict_install.json
curl -sS "$SA_URL/station/state" | "$PY" -c 'import json,sys; d=json.load(sys.stdin); print("station A still active: version=", d["version"], "sha=", d["weight_sha256"][:24])'

# ----------------------------------------------------------------------------
section "12 差量包分支演示：模拟一次只改 2 个坐标的后续试跑，cap=256B -> 自动选 delta(202B)"
TV3="$("$PY" - <<'PY'
import json
a=json.load(open("install_A_v2.json"))["version"]; b=json.load(open("install_B_v2.json"))["version"]
print(max(a,b)+1)
PY
)"
echo "第三轮目标版号 target_version=$TV3（两站当前为 v$TV2）"
"$PY" - "$TV3" <<'PY'
import json, sys
tv = int(sys.argv[1])
w2=json.load(open("weights_v2.json"))
w3=list(w2); w3[3]+=0.55; w3[17]=-0.27   # 局部更新后的“试跑最终权重”
# 此刻两站已装 v2；以 v2 安装报告中的版号+权重作为差量底版
ra=json.load(open("install_A_v2.json")); rb=json.load(open("install_B_v2.json"))
req={"target_version": tv, "final_weights": w3,
     "stations": {
        "A": {"version": ra["version"], "weights": ra["weights"]},
        "B": {"version": rb["version"], "weights": rb["weights"]}},
     "max_bytes": 256, "mode": "auto"}
json.dump(req, open("build_v3_delta_req.json","w"))
print(f"delta demo target v{tv}; bases at v{ra['version']}/{rb['version']}")
PY
curl -sS -X POST "$API_URL/api/package/build" -H 'Content-Type: application/json' \
  --data-binary @"build_v3_delta_req.json" -o build_v3_resp.json
"$PY" - <<'PY'
import json, base64
r=json.load(open("build_v3_resp.json"))
print(f"selected={r['selected_kind']} bytes={r['package_bytes']} "
      f"full={r['candidates']['full']['package_bytes']} fits={r['candidates']['full']['fits']} "
      f"delta={r['candidates']['delta']['package_bytes']} fits={r['candidates']['delta']['fits']}")
assert r["selected_kind"] == "delta" and r["package_bytes"] <= 256
open("pkg_v3_delta.rpkg","wb").write(base64.b64decode(r["package_b64"]))
PY
curl -sS -X POST "$SA_URL/station/install" -H 'Content-Type: application/octet-stream' \
  --data-binary @pkg_v3_delta.rpkg | pp
curl -sS -X POST "$SB_URL/station/install" -H 'Content-Type: application/octet-stream' \
  --data-binary @pkg_v3_delta.rpkg | pp

# ----------------------------------------------------------------------------
section "13 终态预测：两站都应返回最新版号（v$TV3）且预测值与新权重一致"
curl -sS -X POST "$SA_URL/station/predict" -H 'Content-Type: application/json' -d "$FEAT_A" | pp
curl -sS -X POST "$SB_URL/station/predict" -H 'Content-Type: application/json' -d "$FEAT_B" | pp
curl -sS "$SA_URL/station/state" | "$PY" -c 'import json,sys; d=json.load(sys.stdin); print("FINAL station A version:", d["version"])'
curl -sS "$SB_URL/station/state" | "$PY" -c 'import json,sys; d=json.load(sys.stdin); print("FINAL station B version:", d["version"])'

printf '\n%b全流程完成。%b 包产物与响应保存在 %s\n' "$c_green" "$c_off" "$WORK_DIR"
printf '持久化状态见各工位数据目录（Compose 命名卷 station-a-data/station-b-data；'
printf '本机 run_local.sh 见 /tmp/reg-station-data/{a,b}）。重启工位进程后 GET /station/state 应仍是最后安装的版本。\n'
