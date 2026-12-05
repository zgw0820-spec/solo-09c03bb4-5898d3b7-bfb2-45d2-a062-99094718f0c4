# 两印刷工位窄带链路 · 套印偏差联合训练试跑平台

两个印刷工位（A / B）在窄带链路上联合训练一个**套印偏差（registration offset, `dx/dy`，单位 µm）预测模型**。
平台用 **FastAPI** 提供试跑接口，两个 **CPU 工作器**各自用 **NumPy** 从内置样本计算梯度；
梯度按调用方给定的**字节上限**打包成稀疏报文（坐标编号计入字节），没发完的余量结转下一步；
聚合端收齐同一步两侧报文才更新权重，工作器收到 ACK 后才扣减已送达梯度；
支持注入“一侧收不到确认”，触发同报文重发，并保证**该步及后续权重、两侧余量、验证损失与无故障运行逐拍完全一致**。

- 技术栈：Python 3.11 · NumPy 1.26 · FastAPI 0.115 · Uvicorn 0.34 · Docker Compose
- 拓扑（Compose，5 个服务）：`worker-a`（容器内 :8001，宿主 127.0.0.1:8001）、`worker-b`（容器内 :8001，宿主 127.0.0.1:8002）、`api`（:8000，含**制包 API** `/api/package/build`）、`station-a`（容器内 :8010，宿主 127.0.0.1:8011，离线工位 A）、`station-b`（宿主 127.0.0.1:8012，离线工位 B，各带持久化命名卷）
- 零外部数据/外部服务：样本由固定随机种子在代码内生成，所有结果可复现
- **离线包交付子系统（本次新增，见第 8 节）**：制包 API 接收试跑最终权重/目标版号/两站现行版号与权重/下载字节上限，生成「一份共用全量包」或「按两站底版生成的差量包」（RPKG 二进制，字节数即下载正文）；检修员携带包到连不上中心的 A/B 工位，工位校验并完整还原权重后启用，初始 v0 零权重、重启保留最后模型；附 `examples/package_requests.sh` 全流程 curl 与 `scripts/package_selftest.py` 68 项检查。

---

## 1. 先说结论：报文调小，验证损失怎样变化？

调用 `POST /api/sweep`（默认 `steps=24, lr=0.12`，6 档字节上限）的**实测结果**（本机 Python 3.11 + NumPy 1.26，确定性运行）：

| 每侧每步字节上限 | 每报文最多坐标数 | 初始验证 MSE | **最终验证 MSE** | A 实发字节合计 | B 实发字节合计 | 末拍余量坐标 A/B |
|---:|---:|---:|---:|---:|---:|---:|
| **14 B** | 1 | 4.18795 | **0.571294** | 336 | 336 | 19 / 21 |
| **20 B** | 2 | 4.18795 | **0.080783** | 480 | 480 | 18 / 20 |
| **26 B** | 3 | 4.18795 | **0.056056** | 624 | 624 | 17 / 19 |
| **38 B** | 5 | 4.18795 | **0.053200** | 912 | 912 | 15 / 17 |
| **68 B** | 10 | 4.18795 | **0.052734** | 1632 | 1632 | 10 / 12 |
| **140 B** | 22（全量） | 4.18795 | **0.053101** | 3072¹ | 3360 | 0 / 0 |

¹ 工位 A 的 `station_b` 指示列在其样本中恒为 0，对应 2 个坐标梯度恒为 0，所以 A 的全量报文只有 20 个条目 = 8 + 20×6 = **128 B/步**；B 为 22 个条目 = 140 B/步。

**解读**

- 存在明显的**压缩拐点**：报文从 140 B（22 坐标）压缩到 26 B（3 坐标，字节量约 −81%）时，24 拍后验证损失仅从 0.0531 升到 0.0561（约 +5.6%）；放到 38–68 B（5–10 坐标）甚至与全量持平（top-k 选择主要梯度，本身有正则效果）。
- 继续压到 20 B（2 坐标）损失升到 0.0808；压到 **14 B（每侧每步只发 1 个坐标）** 时损失恶化到 **0.5713（约全量的 10.8 倍）**，且 24 拍后两侧仍各有 19/21 个坐标的梯度余量积压——每拍覆盖的坐标太少，结转滞后使模型在有限步数内学不充分。
- 学习率与极小 cap 耦合时还可能震荡：例如 `lr=0.30, cap=14` 在 24 步内发散（验证 MSE ≈ 12.3）。默认 `lr=0.12` 在所有 cap 下稳定；试跑时可调 `lr`/`steps` 观察。

---

## 2. 做成的功能

1. **FastAPI 试跑接口**（`app/api_main.py`）
   - `GET /health`：服务与运行模式；
   - `GET /api/config`：默认参数、线格式、模型/样本元信息、协议说明；
   - `POST /api/trial`：单次试跑，返回**每步**的实发字节数（含重传）、权重（22 维）、两侧余量、验证损失、报文明细、故障事件；
   - `POST /api/compare`：同一配置下“无故障 vs ACK 丢失重发”双跑，并给出逐拍状态奇偶报告；
   - `POST /api/sweep`：字节上限扫描，返回各 cap 的验证损失曲线与汇总（本 README 第 1 节数据即来自它）；
   - `GET /api/selftest`：服务端内置关键流程自检（线格式、梯度有限差分、5 组故障奇偶、扫描方向）；
   - `GET /ui/`：零依赖中文仪表盘（选 cap 扫描、单次试跑、故障对照、SVG 曲线/字节柱状图、逐拍表）。
2. **两个 NumPy CPU 工作器**（`app/worker_main.py`，Compose 中为 `worker-a`/`worker-b` 两个容器）
   - 各自持有固定种子的 256 条内置印刷样本（11 个工艺特征 → `dx/dy` 两个套印目标，含工位差异工况、工位偏置列与不同噪声）；
   - 用 NumPy 计算线性模型 MSE 解析梯度（已与中心差分核对，相对误差 ~3.6e-10）；
   - 维护 float32 待发梯度队列（余量），按 `|梯度|` 降序、下标升序的确定性 top-k 打包；
   - 提供建 trial / 发报文 / 重发 / ACK 扣账 / 查余量的 HTTP 协议。
3. **窄带报文与字节上限**（`app/core/wire.py`）
   - 二进制线格式：**8 B 头**（版本/工位/步号/条目数/标志）+ 每坐标 **6 B**（`uint16` 坐标编号 2 B + `float32` 梯度值 4 B，小端）；
   - 调用方 `max_bytes` 是**整份报文（含头和坐标编号）的硬上限**；可装 `k = floor((cap-8)/6)` 个完整坐标；
   - 装不下的坐标完整保留在 `pending`，下一步与新梯度**叠加**后再选优发送。
4. **同步聚合 + 确认扣账 + 故障重发**（`app/core/engine.py` / `aggregator.py` / `worker.py`）
   - 每步：两侧 `prepare` → 聚合端收齐同一步 A/B 报文后**只更新一次** `W ← W − lr·(ΔA+ΔB)` → 进入 ACK 握手；
   - 工作器只在收到匹配 `message_id` 的 ACK 后，按报文内精确的 float32 值从队列扣减（同值相减归零，不重复扣）；
   - 故障注入 `fault: {side, step, drops}`：链路丢弃该侧该步前 `drops` 个 ACK；工作器被要求**重发同一存储报文**（`message_id` 与 `wire_hex` 逐字节不变），聚合端按 `(step, side, message_id/hash)` 幂等去重，随后 ACK 送达、扣账完成；
   - 因此故障运行与干净运行在每拍结束时的 `W`、两侧 `pending` 余量、验证损失**位级一致**（自测断言最大差为 `0.0`），差异只体现在故障拍的**实发字节**（每丢 1 个 ACK 多传 1 份完整报文）。
5. **Docker Compose 一键启动**：同一镜像跑 3 个服务，工作器带 healthcheck，API `depends_on: service_healthy`；附 `examples/requests.sh`（7 个可直接试跑的 curl 调用）和 `scripts/run_local.sh`（无 Docker 时用本机 Python 起同样的三进程拓扑）。
6. **自测脚本** `scripts/selftest.py`：24 项核心断言 + 8 项在线 API 契约断言，共 **32 项全部通过**。

---

## 3. 架构与协议

```
                         Docker Compose 网络 / 本机 127.0.0.1
┌──────────────┐  HTTP JSON (prepare/resend/ack)  ┌──────────────────────────┐
│  worker-a    │ ◄──────────────────────────────► │  api (FastAPI)           │
│  :8001 容器  │   内置样本A(seed101,256)          │  - 编排引擎 engine        │
│  NumPy 梯度  │   pending 余量队列 / outbox       │  - 聚合器 Aggregator(W)  │
└──────────────┘                                   │  - 验证集(seed777,512)   │
┌──────────────┐  HTTP JSON                       │  - /api/trial|compare|   │
│  worker-b    │ ◄──────────────────────────────► │    sweep|selftest /ui    │
│  :8001 容器  │   内置样本B(seed202,256)          │  - 故障策略(丢 ACK)       │
│  NumPy 梯度  │                                   └──────────────────────────┘
└──────────────┘                                                   │ :8000
                                                          浏览器 / curl
```

- 报文的“窄带字节”由 `wire.py` 按二进制格式精确记账；HTTP JSON 仅承载解码后的 `pairs`、`wire_hex`、`sha256` 等（试跑平台对链路的仿真）。
- 运行模式由 `WORKER_MODE` 切换：`http`（Compose 默认，API 经 `WORKER_A_URL/WORKER_B_URL` 调两个工作器容器）与 `local`（API 进程内直接实例化两个 `Worker`，供无 Docker 开发/`/api/selftest` 使用）。

### 每步响应里的关键字段（`POST /api/trial`）

```jsonc
{
  "trial_id": "trial-…",
  "params": {"steps": 16, "lr": 0.12, "caps": {"A": 26, "B": 26}, …},
  "wire": {"header_bytes": 8, "entry_bytes": 6, "index_bytes": 2, "value_bytes": 4, …},
  "model": {"n_params": 22, "feature_names": […11], "target_names": ["dx_um","dy_um"]},
  "fault": {"side": "A", "step": 3, "drops": 1},
  "fault_events": [{"type":"ack_lost","side":"A","step":3,"ack_attempt":1,"message_id":"A-t3"}],
  "steps": [
    {
      "step": 0, "round": 1,
      "weights_before": [ /* 22 */ ],
      "weights": [ /* 22，本拍聚合更新后的权重 W_{t+1} */ ],
      "val_loss_before": 4.1879, "val_loss": 3.7612,
      "cap_bytes": {"A": 26, "B": 26},
      "messages": {"A": {"message_id":"A-t0","bytes":26,"entry_count":3,
                         "pairs":[[21, -0.42], …], "wire_hex":"…", "sha256":"…"},
                   "B": { … }},
      "message_bytes":  {"A": 26, "B": 26},   // 唯一报文大小
      "bytes_sent":     {"A": 26, "B": 26},   // 实际交链字节（含重传）
      "retries":        {"A": 0, "B": 0},
      "retransmit_bytes":{"A": 0, "B": 0},
      "ack_dropped":    {"A": false, "B": false},
      "carryover": {
        "A": {"pending_coords": 19, "pending_wire_bytes": 122, "pending_l1": …,
              "pending_max_abs": …, "coordinates": [{"index":3,"value":-0.12}, …]},
        "B": { … }
      }
    }
    /* … 每个 step 一条 … */
  ],
  "initial_val_loss": 4.18795,
  "final": {"weights": [ …22 ], "val_loss": 0.05606, "carryover": {"A":…,"B":…}},
  "totals": {"bytes_sent": {"A": …, "B": …}, "bytes_sent_total": …,
             "retransmit_bytes": {"A": …, "B": …}, "retries": {"A":…,"B":…}}
}
```

`POST /api/compare` 在此之外返回 `parity`：`state_identical`、`max_weights_abs_diff`、`max_val_loss_diff`、`max_carryover_diff`、逐拍 diff、故障运行多传字节。

---

## 4. 快速开始

### 方式一：Docker Compose（交付主路径）

```bash
cd /workspace
docker compose up --build        # 首次构建约 1–3 分钟（拉 python:3.11-slim + 装依赖）
# 等待三个服务健康（compose 会等 worker healthcheck 通过后再启动 api）
```

- 试跑台页面：<http://localhost:8000/ui/>
- 健康检查：`curl http://localhost:8000/health`
- 依次执行全部可试跑请求：`./examples/requests.sh`（或 `BASE_URL=http://localhost:8000 ./examples/requests.sh`）
- 停止：`docker compose down`（调试用的宿主端口映射：worker-a → 127.0.0.1:8001，worker-b → 127.0.0.1:8002）

### 方式二：本机 Python（无 Docker，已在交付环境实测）

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # 仅 numpy / fastapi / uvicorn

./scripts/run_local.sh                   # 起 worker-a:8001 worker-b:8002 api:8000
# 另开终端：
python scripts/selftest.py --base-url http://127.0.0.1:8000
./examples/requests.sh
```

也可以只跑不依赖服务的核心自测：`python scripts/selftest.py`。

#### 离线包交付（制包 → 携带 → A/B 安装 → 预测，本次新增）

Compose 起来后，一条命令跑完整叙事（自动：读两站 v0 状态 → 跑真实试跑取最终权重 → 制包 → 解码 `.rpkg` → 原始二进制安装到 8011/8012 → 预测 → 幂等重装 → 超限/坏包/同号异权/降版四类拒绝 → 第二轮 v2 全量升级 → 小上限下 v3 差量包选中）：

```bash
./examples/package_requests.sh                 # 默认 API=:8000, 工位 A=8011, B=8012
# 产物与中间响应在 /tmp/reg-package-demo/（含 regpkg-v*.rpkg 包文件）
```

只跑不依赖服务的包格式/规则/持久化自测（47 项）：

```bash
.venv/bin/python scripts/package_selftest.py
```

对正在运行的五进程拓扑追加 21 项在线 HTTP 契约检查（合计 68 项）：

```bash
.venv/bin/python scripts/package_selftest.py --live \
  --api-url http://127.0.0.1:8000 \
  --station-a-url http://127.0.0.1:8011 \
  --station-b-url http://127.0.0.1:8012
```

> 本机无 Docker 时，`./scripts/run_local.sh` 现在会以与 Compose **完全相同的命令和环境变量**起五个进程（worker 8001/8002、api 8000、station-a 8011、station-b 8012），工位状态持久化在 `/tmp/reg-station-data/{a,b}`（可用 `STATION_DATA_ROOT` 改目录）。

### 直接复制的 API 请求

```bash
# 0) 健康
curl -sS http://localhost:8000/health

# 1) 头条实验：字节上限扫描（body 可省略，用默认 6 档 cap）
curl -sS http://localhost:8000/api/sweep -X POST \
  -H 'Content-Type: application/json' -d '{}'

# 2) 小报文试跑：每侧每步 14B（1 个坐标），12 步
curl -sS http://localhost:8000/api/trial -X POST \
  -H 'Content-Type: application/json' \
  -d '{"steps":12,"lr":0.12,"max_bytes":14}'

# 3) 故障注入：A 侧第 3 步（0 基）第 1 个 ACK 丢失 -> 重发同一报文
curl -sS http://localhost:8000/api/trial -X POST \
  -H 'Content-Type: application/json' \
  -d '{"steps":16,"max_bytes":26,
       "fault":{"side":"A","step":3,"drops":1}}'

# 4) 无故障 vs 故障 奇偶对照（state_identical 应为 true，差值为 0）
curl -sS http://localhost:8000/api/compare -X POST \
  -H 'Content-Type: application/json' \
  -d '{"steps":16,"max_bytes":38,
       "fault":{"side":"B","step":4,"drops":1}}'

# 5) 服务端内置自检
curl -sS http://localhost:8000/api/selftest
```

参数约束：`steps ∈ [1,120]`；`lr ∈ [1e-4, 2]`；`max_bytes ∈ [14,4096]`（14 = 8 B 头 + 6 B 一个坐标）；
`fault.step ∈ [0, steps-1]`，`fault.drops ∈ [1,3]`；也可用 `caps: {"A":20,"B":68}` 给两侧不同上限。非法参数返回 400/422。

---

## 5. 实测与自测结果（交付前已核对）

在交付沙箱（Debian 12 / Python 3.11.2 / NumPy 1.26.4 / FastAPI 0.115.6 / Uvicorn 0.34.0）中，
用与 `docker-compose.yml` **完全相同的三个进程命令**在本机起了 HTTP 拓扑（8001/8002/8000）并完成验证：

- `python scripts/selftest.py --base-url http://127.0.0.1:8000` → **32/32 PASS**：
  - 线格式编解码往返、字节计数（8+6k）、cap→坐标数边界（14/20/140）、top-k 优先级、确定性；
  - 两侧 NumPy 梯度 vs 中心差分相对误差 ~3.6e-10；
  - “ACK 前不扣账 / 错误 message_id 拒绝 / ACK 精确扣 1 个坐标 / 重复 ACK 幂等”；
  - 6 组 cap×故障位置×丢 ACK 次数（含 `drops=2`）的故障奇偶：`state_identical=true`、权重/损失/余量最大差均为 `0.0`，
    故障侧额外字节恰为 `drops × 唯一报文字节`（如 cap=26、drops=2 → 多传 52 B），另一侧 0；
  - 扫描方向断言（140 B 最终损失 < 14 B）；
  - 在线 API 契约：`/health`、`/api/config`、`/api/sweep`、`/api/trial` 字段完整性与字节恒等式、`/api/compare` 奇偶、`/api/selftest` 全 ok。
- `./examples/requests.sh` 全 7 段请求退出码 0，JSON 均可解析，对照接口 `"state_identical": true`。
- 代表性故障对照（README 第 4 节那条 `B@t4, cap=38, drops=1, steps=16`）：
  干净运行两侧合计各 608 B；故障运行 A=608 B、B=646 B（恰好多 1 份 38 B 重发）；
  两种运行最终验证损失均为 `0.06398851278327891`，`max_weights_abs_diff=0.0`、`max_val_loss_diff=0.0`、`max_carryover_diff=0.0`。
- 仪表盘 `static/index.html` 内联 JS 通过 `node --check`；`docker-compose.yml` 通过 YAML 解析与服务/依赖/健康检查结构核对；
  四个服务进程日志无 traceback/error。

复现实验数字可随时用 `curl .../api/sweep -d '{}'` 或 `python scripts/selftest.py` 得到（固定种子，确定性）。

---

## 6. 目录结构

```
/workspace
├── docker-compose.yml        # worker-a / worker-b / api 三服务 + healthcheck + 依赖顺序
├── Dockerfile                # python:3.11-slim + 固定依赖；默认 CMD 跑 api
├── requirements.txt          # numpy==1.26.4 fastapi==0.115.6 uvicorn==0.34.0
├── .dockerignore / .gitignore
├── README.md                 # 本文件（功能 / 实测 / 未完成项）
├── app/
│   ├── api_main.py           # FastAPI 聚合/试跑 API（/api/trial|compare|sweep|selftest、/ui）
│   ├── pkg_center.py         # 【新】制包 API 路由 /api/package/build|build/raw|format
│   ├── station_main.py       # 【新】离线工位服务（/station/state|install|predict，STATION_ID=A|B）
│   ├── worker_main.py        # 工位工作器 FastAPI 服务（WORKER_SIDE=A|B）
│   ├── http_client.py        # API→工作器的标准库 HTTP 对等端
│   └── core/
│       ├── config.py         # 特征/坐标布局、线格式常量、默认参数、固定种子
│       ├── data.py           # 两工位内置 NumPy 样本 + 独立验证集（固定种子）
│       ├── model.py          # 线性模型、MSE、NumPy 解析梯度、有限差分核对
│       ├── wire.py           # 二进制报文编解码、字节预算打包、top-k 选择、余量描述
│       ├── package.py        # 【新】RPKG 包格式/制包/选包/解析/安装规则（纯标准库）
│       ├── station.py        # 【新】StationStore：v0 零权重初始态 + 原子持久化 + 预测
│       ├── worker.py          # Worker：pending 队列、prepare/resend/ack 扣账
│       ├── aggregator.py     # 聚合器：幂等收件、齐收才更新一次、验证损失
│       ├── engine.py         # 同步轮次状态机、ACK/重发握手、故障策略、轨迹与奇偶比较
│       └── peers.py          # 进程内 LocalPeer（local 模式 / 自检）
├── scripts/
│   ├── selftest.py           # 32 项关键流程自测（可 --base-url 校验在线 API）
│   ├── package_selftest.py   # 【新】离线包 47 项核心检查 + --live 21 项在线检查（共 68）
│   └── run_local.sh          # 无 Docker 起同样的五进程拓扑（含两个工位服务）
├── examples/
│   ├── requests.sh            # 7 段试跑平台 curl 请求
│   └── package_requests.sh   # 【新】制包/安装/预测全流程 curl（含四类拒绝与差量分支）
└── static/
    └── index.html            # 零依赖中文试跑仪表盘（原生 JS + 内联 SVG）
```

---

## 7. 设计取舍、已知限制与未完成项

**有意的建模取舍**

- 链路是**协议级仿真**：数据面（报文送达）可靠，故障只发生在 ACK 通道（可配置丢前 N 个确认）；
  字节数按真实二进制线格式精确计算，但没有模拟真实串口/无线电的时延、丢包、比特错误与带宽时序。
- 模型为**线性套印偏差模型**（11 特征 × 2 目标 = 22 坐标），样本是“工艺变量→套印偏差”的合成物理化数据，
  用于验证协议与压缩-损失关系；不是真实工厂数据，数字（如 MSE 0.05）只反映该合成场景。
- 每轮每侧**恰好一份**报文；选择策略为确定性 top-`k`（按积压梯度绝对值），不使用随机稀疏化，保证故障对照与跨运行可复现。
- 聚合规则为 `W ← W − lr·(ΔA+ΔB)`（两侧各 256 条等样本量本地均值梯度；等价于 pooled 均值梯度乘 2，故默认 lr 取 0.12）。
  若希望严格联邦平均，可在 `aggregator.apply_if_complete` 把 `delta` 除以 2。
- 梯度/队列在线格式层使用 float32（值 4 B），权重与损失计算用 float64；ACK 扣账按编码值精确归零。
- 试跑为**同步内存态**：一次 HTTP 请求内跑完所有步骤并返回完整轨迹；worker 的 trial 状态按 `trial_id` 保留在进程内存（无持久化、无鉴权、无任务队列），适合试跑/演示。

**本环境未完成 / 未能在此沙箱执行的事项**

- 交付沙箱内**没有 Docker 可执行文件与 daemon**（`docker` 不存在、无 `/var/run/docker.sock`、无 root 装包权限），
  因此**没有实际执行 `docker compose build/up`**；Compose 文件仅通过 YAML 结构校验，Dockerfile 为标准 `python:3.11-slim`
  且依赖版本已在本机 venv 用相同版本安装并完整运行验证。在有 Docker 的环境按第 4 节命令即可启动；
  如构建遇到基础镜像拉取问题，通常是网络/镜像源问题，可配置 Docker registry mirror。
- 未做跨主机/真实容器网络之外的压测与长稳测试；`/api/sweep` 与 `/api/compare` 会产生较多内部 HTTP 调用
  （24 步 × 2 侧 × 每步 prepare+ack），单机试跑量级在秒级。
- 未实现更复杂模型（小 MLP）、真实数据接入、训练过程持久化/历史对比、用户鉴权与异步任务化；这些可在现有 `core` 协议上扩展。

**交付前核对**

- 全部 Python 模块已被实际导入并执行（两个 worker 服务、http/local 两种 API 模式、自测脚本）；
- `scripts/selftest.py` 32/32 通过；`examples/requests.sh` 退出码 0；仪表盘 JS `node --check` 通过；
- 改动文件均位于 `/workspace`（新增项目文件，未改动 git 历史；当前分支 `main`，工作区文件即交付物）。

---

# 第二部分：离线包交付子系统（制包 → 携带 → A/B 工位安装 → 预测）

> 对应需求：检修员经窄带链路下载一份包，带到连不上中心服务的 A、B 工位分别更新套印模型。
> 制包 API 接收**试跑最终权重、目标版号、两站各自现行版号和权重、下载字节上限**；
> 包可以是**一份共用全量权重**，也可以是**按两站底版生成的差量**；限额按**下载正文总字节数**计，
> 两种包都放不下才报超限。工位校验包并**完整还原试跑权重**后才启用；全量包可从任一较早版本升级，
> 差量包还须匹配本站现用底版号与权重；同版同权重装成功；坏包/同号异权/降版拒绝且继续用现行模型；
> 工位初始 v0 零权重、按现有特征顺序预测并返回版号；重启后保留最后安装的模型。

## 8. 实现内容

### 8.1 新增组件与拓扑

| 组件 | 文件 | Compose 服务 / 端口 | 职责 |
|---|---|---|---|
| 制包领域逻辑（RPKG 格式、选包、解析、安装规则） | `app/core/package.py` | 随 `api` | 纯标准库（`struct/hashlib`），无网络依赖，可单测 |
| 工位模型 + 持久化存储 | `app/core/station.py` | 随 `station-a/b` | v0 零权重初始态、原子写状态文件、加锁安装、NumPy 预测 |
| 制包 API 路由 | `app/pkg_center.py` | `api` :8000 → `/api/package/*` | 组装两种候选包、按上限选包、JSON/原始下载 |
| 离线工位服务 | `app/station_main.py` | `station-a` 宿主 `127.0.0.1:8011`（容器 8010）；`station-b` → `8012` | `/station/state|install|predict`，环境变量 `STATION_ID`、`STATION_DATA_DIR` |
| 全流程 curl 脚本 | `examples/package_requests.sh` | 宿主执行 | 13 段：读状态→试跑取权→制包→下载→两站安装→预测→幂等→四类拒绝→v2/v3 |
| 专项自测 | `scripts/package_selftest.py` | 核心 47 项 + `--live` 21 项 | 字节账/选包/规则矩阵/持久化重启/真实试跑权重/在线契约 |

`docker-compose.yml` 新增 `station-a`、`station-b` 两个服务（同一镜像、不同 `STATION_ID`，
各挂命名卷 `station-a-data`/`station-b-data` 到 `/data`，带 healthcheck）；
`scripts/run_local.sh` 同步扩为五进程拓扑，工位数据默认 `/tmp/reg-station-data/{a,b}`。
制包 API **不调用**工位服务——两站与中心之间没有任何服务端调用，包字节由检修员（脚本里的 curl/文件）
带出，这正是“连不上中心、人工携包”的操作仿真。

### 8.2 RPKG 包格式与字节上限（`app/core/package.py`）

所有多字节整数小端；**下载正文 = 整个 `.rpkg` 文件字节**（含头、摘要、尾校验），
也就是 `POST /api/package/build/raw` 的响应体长度与 `package_bytes` 字段；
JSON 响应里的 `package_b64` 只是 API 传输编码，不计入窄带限额。

```
Header 20B  struct <4sBBBBHHII
  magic b"RPKG" | format_version=1 | kind(1=full,2=delta) | flags/reserved
  | n_params=22 | n_sections(1/2) | target_version uint32 | payload_len uint32
target_sha256 32B  = SHA256(22 × float64 目标权重，坐标序)
Payload 若干 Section，每段 39B 前缀 + entries：
  station_code B(0=A,1=B,255=SHARED) | base_version u32 | base_sha256 32B | entry_count u16
  entries: (coordinate_index u16, weight float64 = 8B)，每条 10B
Trailer 32B = SHA256(header + target_digest + payload)
```

实测固定字节数（22 维）：

| 包型 | 构成 | 总字节 |
|---|---|---:|
| 全量 full（1 个 SHARED 段，22 条） | 20+32+(39+22·10)+32 | **343 B** |
| 差量 delta，两站都从 v0 零权重来、22 坐标全变 | 20+32+2·(39+22·10)+32 | **602 B** |
| 差量 delta，每站仅 2 个坐标变化 | 20+32+2·(39+2·10)+32 | **202 B** |
| 差量 delta，两站均无坐标变化（版本号推进） | 20+32+2·39+32 | **162 B** |

- 权重一律 **float64 精确编码**（与试跑 JSON 的 float64 同一位模式），安装后逐位等于制包入参权重；
  段尾 SHA-256 防损坏/篡改，目标权重摘要保证“完整还原”可校验。
- 差量段不是算术差值压缩，而是**相对底版发生变化的坐标集合 + 该坐标在目标版中的精确值**
  （赋值式补丁），并携带 `base_version` 与 `base_sha256`；这样 `底版 + 补丁` 不存在浮点重建误差，
  再用 `target_sha256` 复核。坐标变化越少，差量包越小。

### 8.3 制包 API

`POST /api/package/build`（中心 `api:8000`）请求体：

```json
{
  "target_version": 1,
  "final_weights": [0.7258, -0.4554, 0.7717],
  "stations": {
    "A": {"version": 0, "weights": [0.0, 0.0]},
    "B": {"version": 0, "weights": [0.0, 0.0]}
  },
  "max_bytes": 4096,
  "mode": "auto"
}
```

（`final_weights` 与两个 `weights` 都必须是恰好 22 个有限数；`target_version ∈ [1, 2^32-1]`；
`mode` 可选 `auto`（默认）/`full`/`delta`。真实流程中 `final_weights` 直接取自
`POST /api/trial` 响应的 `final.weights`，两站现行状态取自 `GET /station/state`——
`examples/package_requests.sh` 用 Python 标准库自动完成这两步拼装。）

响应关键字段：`selected_kind`、`package_bytes`、`package_sha256`、`package_b64`、`package_hex`、
`candidates.full` / `candidates.delta`（各自 `package_bytes / fits / slack_bytes / sha256`）、
`selection_reason`、`download.raw_endpoint`。选包规则：

1. 总是先把 **full 与 delta 两个候选体都构造出来**并得到精确字节数；
2. `auto`：在 `bytes ≤ max_bytes` 的候选中选**最小者**，同字节数优先 full（一份共用、任意早版可升、无需底版匹配）；
3. 指定 `full`/`delta`：强制该包型，放不下仍按超限处理（响应里仍带两个候选尺寸）；
4. **两种包都放不下 → HTTP 409**，`detail.error_code="package_exceeds_limit"`，
   `detail.candidates` 给出两种包的字节数与 `fits=false`（脚本第 07 段用 `max_bytes=64` 复现：343/602 均超限）。

另有 `POST /api/package/build/raw`：同一请求体，直接返回 `application/octet-stream` 包正文
（`Content-Disposition: attachment; filename="regpkg-v<版号>-<kind>.rpkg"`，
响应头 `X-Package-Kind/X-Package-Bytes/X-Package-Sha256/X-Candidate-Full-Bytes/...`），
curl `-o pkg.rpkg` 即得到检修员带走的文件；`GET /api/package/format` 返回格式常量与已知尺寸。

### 8.4 工位安装规则（`POST /station/install`）

上传支持两种方式：**原始包正文**（`Content-Type: application/octet-stream` + `--data-binary @pkg.rpkg`），
或 JSON 信封 `{"package_b64": "..."}` / `{"package_hex": "..."}`。
判定全部在纯函数 `package.install_decision` 中完成，**先校验/决策、后落盘启用**；
失败时 `StationStore` 与状态文件都不变，工位继续用现行模型。

| 情形 | 判定 | 响应 | 模型 |
|---|---|---|---|
| 空体/魔数错/长度不符/版本不支持/条目越界/尾部 SHA-256 不符 | `PackageFormatError` | **400 `bad_package`** | 不变 |
| 包目标版号 < 本站现行版号 | 降版 | **409 `downgrade`** | 不变 |
| 目标版号 == 现行版号且目标权重摘要 == 现行权重摘要 | 同版同权 | **200 `action=already_installed`** | 不变（幂等成功） |
| 目标版号 == 现行版号但权重摘要不同 | 同号异权 | **409 `same_version_different_weights`** | 不变 |
| 目标版号更新 + full 包 | 22 坐标完整还原 + `target_sha256` 复核 | 200 `action=installed` | 写新版 |
| 目标版号更新 + delta 包 | 本站段 `base_version` 不符 → **409 `base_version_mismatch`**；`base_sha256` 不符 → **409 `base_weights_mismatch`**；逐坐标精确覆盖后目标摘要复核失败 → **409 `restore_check_failed`** | 200 `action=installed` | 仅全部通过后写新版 |

成功安装后 `StationStore` 把 `{format, station, version, weights[22], weight_sha256}`
**原子写入** `<data_dir>/station-<A|B>.json`（临时文件 + `os.replace` + fsync）。
工位进程启动时若无状态文件即为**第 0 版全零权重**；有文件则加载最后安装的模型——
Compose 中数据在命名卷，`docker compose restart` / 容器重建（卷保留）后仍是最后模型。

`GET /station/state` 返回 `station/version/weights/weight_sha256/feature_names/coordinate_layout/state_file/persisted/initial_state`；
`GET /health` 返回 `model_version`。

### 8.5 预测 API（`POST /station/predict`）

特征顺序严格沿用 `app/core/config.py` 的 `FEATURE_NAMES`（11 列，第 0 列为 `bias` 常量 1，
末列为 `station_b`：A 恒 0、B 恒 1），权重按 `idx = feature*2 + target(dx=0,dy=1)` 展平，
计算 `pred = X @ W.reshape(11,2)`，返回 `dx_um/dy_um` 与**实际所用版号** `version`：

```bash
curl -sS -X POST http://127.0.0.1:8011/station/predict \
  -H 'Content-Type: application/json' \
  -d '{"features":[1.0,0.82,0.55,0.61,-0.20,0.15,0.10,0.05,0.30,0.40,0.0]}'
# -> {"station":"A","version":1,"feature_order":[...11...],"dx_um":2.2843207552522133,
#     "dy_um":0.3600549151671115,"prediction":[2.2843,0.3601],"target_order":["dx_um","dy_um"]}
```

也支持批量 `{"instances": [[11 个数], ...]}`；特征长度/非有限值返回 400 `invalid_features`。
v0 零权重时预测恒为 `[0,0]` 且 `version=0`（自测断言）。

### 8.6 最小 curl 清单（制包 / 安装 / 预测）

```bash
# 0) 三服务健康（api 制包 :8000；工位 A :8011；工位 B :8012）
curl -s http://localhost:8000/health
curl -s http://127.0.0.1:8011/health
curl -s http://127.0.0.1:8012/health

# 1) 两站现行状态（全新部署即 version=0、22 个 0）
curl -s http://127.0.0.1:8011/station/state
curl -s http://127.0.0.1:8012/station/state

# 2) 试跑拿最终权重（确定性；也可用任意已有 trial 的 final.weights）
curl -s -X POST http://localhost:8000/api/trial -H 'Content-Type: application/json' \
  -d '{"steps":24,"lr":0.12,"max_bytes":140}' > trial.json

# 3) 制包（build.json 由 trial 权重 + 两站 state + target_version + max_bytes 拼成；
#    完整自动拼装见 examples/package_requests.sh 第 02/03 段）
curl -s -X POST http://localhost:8000/api/package/build \
  -H 'Content-Type: application/json' -d @build.json > build.json
# 取包文件（二选一）：
jq -r .package_b64 build.json | base64 -d > regpkg-v1.rpkg
# 或直接下载正文（响应体就是包，字节数即限额口径）：
curl -s -X POST http://localhost:8000/api/package/build/raw \
  -H 'Content-Type: application/json' -d @build.json -o regpkg-v1.rpkg

# 4) 携带到 A、B 并安装（原始包正文）
curl -s -X POST http://127.0.0.1:8011/station/install \
  -H 'Content-Type: application/octet-stream' --data-binary @regpkg-v1.rpkg
curl -s -X POST http://127.0.0.1:8012/station/install \
  -H 'Content-Type: application/octet-stream' --data-binary @regpkg-v1.rpkg

# 5) 预测（返回所用版号）
curl -s -X POST http://127.0.0.1:8011/station/predict \
  -H 'Content-Type: application/json' \
  -d '{"features":[1.0,0.82,0.55,0.61,-0.20,0.15,0.10,0.05,0.30,0.40,0.0]}'
```

一键版：`./examples/package_requests.sh`（内含上述全部请求的可见回显、状态码断言与产物留档）。

## 9. 本次实测结果（交付前已在沙箱实跑）

环境：Debian 12 / Python 3.11.2；在 `/workspace/.venv` 安装 `numpy==1.26.4 fastapi==0.115.6
uvicorn==0.34.0`（与 `requirements.txt` 同版本；pydantic 2.14.4）。**沙箱无 docker 可执行文件、
无 `/var/run/docker.sock`、无 root 装包权限**，因此未能执行 `docker compose up`；
改为用与 `docker-compose.yml` / Dockerfile 启动命令**逐字相同的 uvicorn 命令和环境变量**，
经 `scripts/run_local.sh` 起齐五个进程（8001/8002/8000/8011/8012）完成全部实测；
Compose 文件另经 PyYAML 解析与服务/端口/卷/依赖结构核对。

**自动化检查**

- `python scripts/package_selftest.py` → **47/47 PASS**：343/602/202/162 字节恒等式、
  编解码往返与确定性、auto/forced 选包与 342/100/64 超限、全量/差量安装、幂等、
  同号异权/降版/底版号/底版权重四类拒绝、坏包与篡改尾校验、`StationStore` 临时目录持久化与
  “重启”重载、预测与 NumPy 直接矩阵乘一致、真实 12 步试跑权重全链路。
- `python scripts/package_selftest.py --live ...` → 在线部分 **21/21 PASS，合计 68/68**：
  三服务健康、`/api/package/format`、真实 `/api/trial` 取权、build 清单与 b64/sha、
  `/build/raw` 响应体与 b64 解码**逐字节相同**且响应头 `X-Package-Bytes` 正确、
  两站原始二进制 + JSON 信封安装、幂等、预测版号、坏包 400 后状态不变、cap=64 409 双候选、
  同号异权 409 后 A 站版号/权重不变。
- 回归：`python scripts/selftest.py --base-url http://127.0.0.1:8000` → 原有 **32/32 PASS**
  （线格式/梯度差分/ACK 扣账/5 组故障奇偶/扫描方向/在线契约，含 `/api/selftest` 全 ok）；
  `./examples/requests.sh` 七段退出码 0、`state_identical=true`；
  `./examples/package_requests.sh` 全新工位上**退出码 0**；
  `python -m compileall app scripts/package_selftest.py` 通过；`bash -n` 两个 shell 脚本通过；
  五个服务日志（两轮启动共 10 个日志文件）无 Traceback/ERROR。

**`examples/package_requests.sh` 关键实测数字（固定种子，可复现）**

| 阶段 | 实测 |
|---|---|
| 初始工位 A/B | `version=0`、22 个 0、`initial_state=true`、无状态文件、预测 `[0,0]` |
| 试跑 1（24 步, lr=0.12, cap=140） | 最终验证 MSE **0.05310098**，22 维权重作为 v1 目标 |
| 制包 v1，cap=4096，auto | 选 **full 343 B**（候选 full=343 / delta(对 v0 零底)=602）；sha256 前缀 `9dc643c1…`；`/build/raw` 与 b64 产物 `cmp` 逐字节一致 |
| A/B 安装 v1 | 均 `action=installed, version=1, full, 343B`；重复原始包与 JSON 信封重装均 `already_installed` |
| v1 预测（脚本第 05 段特征） | A（station_b=0）`dx=2.284321, dy=0.360055`；B（station_b=1）`dx=0.257801, dy=-0.421161`，响应 `version=1` |
| 超限 cap=64 | HTTP **409** `package_exceeds_limit`，候选 `full=343(fits=false)、delta=602(fits=false)` |
| 垃圾包安装 A | HTTP **400 `bad_package`**（“package too short: 27 bytes”），A 仍为 v1 |
| 试跑 2（30 步） | 最终验证 MSE **0.04677725**；制包 v2 仍选 full 343 B（对 v1 全坐标变化的 delta=602）；A/B 升级到 v2 |
| 用 v1 旧包装 v2 工位 A | HTTP **409 `downgrade`**，current_version=2，模型不变 |
| target=v2 但权重首坐标 +0.5 制冲突包并装 A | HTTP **409 `same_version_different_weights`**；随后 `/station/state` 仍是 v2 且权重摘要 `add3274e…` 不变 |
| v3 局部更新（仅坐标 3、17 变化），cap=256 | auto 选 **delta 202 B**（`full=343 fits=False`、`delta=202 fits=True`，sha `b3b5d8f9…`）；A/B 精确还原到 W3 并启用 v3 |
| v3 终态预测 | A `dx=2.266095, dy=0.948435`；B `dx=0.277218, dy=-0.872571`；两站 `FINAL version: 3`，状态文件 `station-a/b.json` 均落盘（592 B） |
| **真实进程重启持久化** | 在线套件随后把两站推进到 v4（权重摘要 `176553b8…`）；用 `/tmp/kill_topology.py` 杀掉全部 5 个 uvicorn + run_local 进程后，以**同一 `STATION_DATA_ROOT=/tmp/reg-pkg-verify-data`** 重启五进程；两站 `/health model_version=4`、`/station/state version=4 persisted=true`、权重摘要仍 `176553b8…`，预测返回 `version=4` |

复现实验：`rm -rf /tmp/reg-pkg-verify-data && STATION_DATA_ROOT=/tmp/reg-pkg-verify-data PYTHON=.venv/bin/python ./scripts/run_local.sh`
后另开终端执行 `./examples/package_requests.sh` 与 `python scripts/package_selftest.py --live ...` 即可得到上表（数字确定性）。
Docker 路径在有 Docker 的主机上执行 `docker compose up --build` 后，端口与脚本默认值一一对应
（API `localhost:8000`；工位 `127.0.0.1:8011/8012`），`docker compose restart station-a station-b`
可直接验证命名卷持久化。

## 10. 设计取舍与还未完成的工作

**有意的取舍**

- 包完整性用 **SHA-256 摘要链**（目标权重摘要 + 整包尾校验 + 差量底版摘要）保证损坏/错底可检出；
  但没有**非对称签名/鉴权**——本需求的信任模型是“检修员与制包中心可信、链路只传输包”，
  若要防恶意包/仿冒制包，应在 RPKG 尾增加签名段并在工位内置公钥验签（格式已留 kind/flags 扩展位）。
- 差量采用**精确坐标补丁**（变化坐标的目标 float64 值 + 底版号/摘要匹配）而非算术差分或稀疏量化：
  换取“任意底版匹配后位级完整还原”和确定的字节账；代价是变化坐标多时差量段并不比全量小
  （首次 v0→vN 实测 full 343 < delta 602，auto 会选 full）。差量的窄带价值出现在**增量版本只有少数坐标变化**
  （实测 2 坐标/站时 delta 202 < full 343，cap=256 下只有差量放得下）。
- “离线/携包”在本环境以**独立工位 HTTP 服务 + 宿主回环端口 + 文件传包**仿真：制包 API 与工位无调用关系；
  真实部署中工位端口不应暴露给中心网络，包经 U 盘/窄带下载文件人工转运，`package_requests.sh` 的文件流即对应这一动作。
- 工位服务为单进程、`threading.RLock` + 原子文件替换，面向“一名检修员串行安装”的现场场景；
  安装历史只体现在响应与状态文件，没有独立审计日志/多版本回滚（旧版包因降版规则不能直接重装，回滚需中心重新制目标版号包）。

**本环境仍未完成 / 未能执行**

- **未实际运行 Docker Compose**：本沙箱无 `docker`/`podman` 等运行时、无 daemon socket、无 root；
  已做的替代验证是 YAML 结构校验 + 用相同命令/环境/同版本依赖在本机 venv 实跑五进程并完成全部关键流程。
  Dockerfile 为标准 `python:3.11-slim`，`COPY app /app/app` 已包含全部新模块且**未新增第三方依赖**
  （包格式只用标准库，工位服务复用 fastapi/numpy）；在有 Docker 的环境首次构建若遇基础镜像拉取问题，
  通常是网络/registry mirror 配置问题。
- 未给 `static/index.html` 仪表盘增加“制包/安装/预测”图形面板（新子系统当前交付的是 API + 可执行 curl 脚本 + 自测）；
  现有仪表盘仍只覆盖试跑平台，后续可在 `/ui/` 增加“离线包交付”页签调用上述三个接口。
- 未做真实窄带链路（串口/无线电）的时延、丢包、比特错误与带宽时序仿真；包传输层假设字节完整，
  损坏由 RPKG 校验和在安装时拒绝（脚本第 08 段已验证坏包路径）。
- 未做跨主机/容器网络的压测与长时间运行测试；`/api/package/build` 为纯 CPU 小载荷（最大约数十 KB），
  工位预测为 11 维矩阵乘，均为毫秒级。
- 按约定**未执行 git commit**（用户未要求）；所有新增/修改文件均在 `/workspace` 工作区，当前分支 `main`。
