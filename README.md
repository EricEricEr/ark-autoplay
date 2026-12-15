# Arknights Autoplay

> 训练一个**不依赖逐关人工脚本、能自主通关明日方舟未见关卡**的战术决策 AI。完全开源、非官方、非商业。
> An open attempt to train a compact tactical AI that clears unseen Arknights stages with strict 3-star zero-leak play, without per-stage human scripts.

**许可证：AGPL-3.0**（见 [LICENSE](LICENSE)）— 任何人可自由使用、修改、分发，但**不得做成闭源商用产品**；只要分发软件或提供网络服务，就必须以 AGPL-3.0 公开全部对应源码。

---

## 这是什么

市面上的明日方舟自动化工具（以 [MAA](https://github.com/MaaAssistantArknights/MaaAssistantArknights) 为代表）核心是「图像识别 + 逐关人工编排脚本」：每一张新图都需要人工排好轴与坐标才能复现。本项目探索的是另一条路线：

**能否训练一个普通电脑 CPU 即可毫秒级推理的紧凑战术模型，面对从未见过的关卡时，仅凭实时画面与地形特征自主读图、布阵、朝向、开技能与操控场地机关，最终实现严格 3 星零漏怪通关？**

- **紧凑战术决策层**：
  - 采用约 `7M` 参数量级的空间—实体融合战术策略网络（结合多尺度棋盘卷积、行列轴向注意力、干员官方双攻击范围四向稀疏池化、动作条件化选格指针头，以及零历史中心化的双时间尺度情景记忆与自适应稀疏决策门控 `AdaptiveDecisionGate`）；仓库 [`core/`](core/) 同时包含按所选干员条件化选格的基础策略模型与 ONNX INT8 动态量化导出管线。
  - **成品推理零特权输入**：运行期仅输入纯屏幕画面可识别的公开状态字段（不读游戏内存、不修改客户端）；普通 4 核无独显 PC（限制 4 线程 CPU）单步决策中位耗时约 **`15.6 ms`**（`< 50 ms`）。
- **纯 Python 感知与执行层**：
  - **顶栏 HUD 识别（`ark_core.perception.hud`）**：纯 Python 识别费用（DP）、生命值、`<当前击杀>/<总击杀>` 斜杠对、暂停/倍速态与暖色地形伪结算抑制，内置有状态物理约束滤波器 `PureVisualHudTracker`。
  - **粗粒度视觉态势感知（`bridge.visual_tactical_perception`）**：零内存、零外部 OCR 依赖，通过开局空场静态红色背景减法与细长血条几何约束，在 `~15–21 ms`（1080p）内实时提取敌方路线活跃度、我方在场干员粗血量承压与阵亡离场冷却恢复状态。
  - **棋盘透视与纯触控通道（`ark_core.perception.tile_map` / `bridge.pure_action_channel` / `client`）**：支持高台透视校准、11~14 卡手牌槽位定位与同费干员实名核验、纯白 45° 菱形检测与 `120 ms` 重采、二段滑动朝向部署，以及障碍箱、伴生召唤物、战术道具与场地震撼装置等免滑直投/点按交互。
  - **纯视觉战后收尾（`bridge.pure_post_battle`）**：纯 Python 自动跳过战后 AVG 剧情、稳态连采 3 帧结算星级并退回关外。
- **训练与评测铁律**：
  - **训练流程**：开发期结合社区作业重放、采集助手与无画面战斗模拟器构建大规模动态轨迹，执行 `监督预训练 + DAgger 在线纠偏 + Best-of-N GRPO 强化学习 + Model Soup 公平择优`。
  - **唯一胜利主口径**：锁死为**严格 3 星零漏怪（`zero_leak_win_rate`）**——有漏怪的 2 星过关一律计为失败。
  - **整章家族留出零泄漏**：按关卡家族整章隔离留出集（主线第 1 章、第 4 章及其全部突袭/支线/教学关联变体永久零接触，`holdout_leak_count == 0`），严禁按对局随机划分。

---

## 目录结构

本仓由三个独立子包组成统一 `uv` 工作区（合并背景见 [ADR-0004](core/docs/adr/0004-unify-agpl-monorepo.md)，完整 Git 历史保留）：

| 目录 | 角色 | 核心模块与职责 |
|---|---|---|
| [`core/`](core/) | **核心协议、感知与模型底座** | 版本化状态—动作协议（`protocol`）、数据管线与关卡静态特征（`datapipe`）、纯 Python HUD 与棋盘菱形感知（`perception`）、干员条件化选格策略网络（`models`）、离线评测（`evaluation`）、ONNX 导出与 INT8 量化（`export`） |
| [`bridge/`](bridge/) | **纯视觉作战闭环与开发期数据工厂** | 纯视觉作战流（`loop_runner.pure_visual_tick_stream`）、`<30ms` 粗粒度视觉敌我感知（`visual_tactical_perception`）、纯 Python 动作与虚拟实体通道（`pure_action_channel`）、纯 Python 战后结算收尾（`pure_post_battle`）、自适应稀疏决策门控与双时间尺度里程碑追踪（`adaptive_decision`）；同时承载开发期作业重放、采集助手（ArkCollector）、森空岛扫码/OperBox 名册同步与云端派单 |
| [`client/`](client/) | **玩家端捕获、触控与本地运行时** | 高速截屏后端（MuMu `NemuIpc` 共享内存 / `ADB` / `Win32`）、纯触控输入后端（`NemuTouch` / `ADB` 二段拖拽与免滑直投）、本地 ONNX CPU 策略推理运行时（`runtime`）与客户端调度器 |

```text
【纯视觉自主作战链路】
MuMu 模拟器 ──NemuIpc/ADB 高速截屏──► core.perception + bridge.visual_tactical_perception (HUD + <30ms 粗视觉)
                                                        │
 client(NemuTouch 二段朝向拖拽 / 机关直投 / 战后收尾) ◄── bridge.pure_action_channel ◄── 紧凑战术策略网络 (4核 CPU ~16ms)

【开发期数据采集与重放链路】
社区作业 / 玩家旁路 ──► bridge(采集助手 / 森空岛名册 / 云端调度) ──结构化零素材轨迹──► core(特征管线与离线基准)
```

---

## 当前进度（2026-12-15 更新）

项目已推进至 **阶段 4 / 阶段 4.5（纯视觉作战闭环、M2 自适应配队与 Stage 4.5 实证建议模块）**。当前公开仓核心与桥接单元测试 **`728 passed, 7 skipped`**，`ruff` 与隐私路径门禁（[docs/PRIVACY.md](docs/PRIVACY.md)）全绿。早期里程碑背景可参阅 [历史状态摘要](docs/STATUS.md)。

| 模块 / 阶段里程碑 | 当前状态 | 关键核验指标 |
|---|---|---|
| 数据管线、名册双通道与采集系统 | ✅ 已完成 | 支持森空岛扫码一键获取全干员练度/专精/模组与 OperBox 兜底；Windows 采集助手（自动重放与手动旁路分库）及云端派单服务已完备 |
| 反幻觉零信任校验体系 | ✅ 已完成 | 干员/召唤物/场地装置/变体敌方 ID 全量锚定官方数据表真值；双时间尺度记忆零历史中心化（`delta_0 == 0.0`）；留出集与新封存集 `sealed_holdout_v1` 零泄漏硬断言（`holdout_leak_count == 0`） |
| 紧凑战术模型与双套 51 关模拟终验（`306` 局） | ✅ 已完成 | 现役封板主干 `retrain_v10_4`（`~6.96M` 参数），4 核限线程 CPU 决策中位 `15.61 ms`：**均衡主力阵容 153 局严格 3★零漏率 `93.5% [86.3, 99.3]`**（验证第 1、4 章 `90.9% [77.3, 100.0]`）；**社区作业阵容 `73.9% [62.1, 85.0]`**（验证第 1、4 章 `65.2% [45.5, 83.3]`）；固定开发集 `dev_40` 社区 `44.2%` / FullTest `49.2%` |
| 阶段 4 纯视觉实机闭环（零 `MaaCore.dll`） | ✅ 本地端已验证 | 单拍墙钟中位耗时由 `2.90 s` 降至 **`221 ms`**（提速 `12.9×`），1080p 粗视觉中位 `21.3 ms`；`bridge` 已统一接入 M2 配队与 Stage 4.5 战败诊断（`bridge.tactical_assistant`），隔离本地端 Suite A/B1/B2 全链路闭环严格 3★0 漏通过；官方客户端最终验收待后续启动 |
| 阶段 4.5 卡关建议模块（`v2.1.0`） | ✅ 本地端与双门槛通过 | 纯本机名册计算（`roster_upload_enabled=false`、`contains_game_raw_assets=false`）；Gate 1 未见 6 家族 `@0.35` 误判率 `7.03% / 7.57%`（`≤10%` PASS）、250 关达标抽检 `0.00%`；Gate 2 24 关三模式 3 种子恢复 **`23/24 = 95.83%`**（`≥70%` PASS）；`2,256` 关参考包中 `88.74%` 含高容错常规队；分版本资产包随 GitHub Release `stage45-v2.1.0` 发布 |
| `client` 截屏/触控与 ONNX INT8 导出量化 | ⏸ 暂缓实机冒烟 | `NemuIpc` / `ADB` / `Win32` 截屏、`NemuTouch` 触控与 `ark_core.export` ONNX INT8 导出量化均已实现并通过单测；当前实机统一走 `bridge` 闭环 |
| 视频/像素端到端大模型路线 | ⏸ 已冻结 | 2026-11-20 冻结归档于标签 `archive/pixel-route-20261120` |

---

## 快速开始

### 1. 开发与运行测试（完整 `uv` 工作区）

环境要求：Windows 10/11 x64（或 Linux 开发环境）、Python 3.12+、[uv](https://docs.astral.sh/uv/)。`core`、`bridge`、`client` 三个子包共享仓库根目录的同一套 `.venv`：

```powershell
git clone https://github.com/EricEricEr/ark-autoplay.git
cd ark-autoplay

# 在仓库根目录一次性同步全部子包与依赖分组
uv sync --all-packages --all-groups

# 运行全仓单元测试与代码风格检查
uv run pytest -q
uv run ruff check core bridge client
```

> **注意**：已安装完整工作区环境的开发机，**请勿在单个子包目录内单独执行不带 `--all-packages` 的 `uv sync`**，否则 `uv` 会按单包精确裁剪并卸载共享环境中的其余工作区包。

如需装入本仓内置的提交前/推送前隐私保护 Git 钩子，请参阅 [docs/PRIVACY.md](docs/PRIVACY.md)。数据管线与模型细节见 [core README](core/README.md)。

### 2. 协助采集对局数据（轻量环境，无需 GPU / PyTorch）

协助采集者可按分工选择 [指南 A：仅采集](bridge/docs/collect-only.md) 或 [指南 B：采集并本地转换](bridge/docs/collect-and-convert.md)，总览见 [采集者指南入口](bridge/docs/collecting.md)。结构化转换产出不含任何原始游戏截图。

仅采集环境只需 Windows 10/11 x64、MuMu 模拟器 12（`1920×1080` / `DPI 320`）、Python 3.12 + `uv`，以及开发期采集所用的 [配套补丁 MAA 运行时](bridge/maacore/README.md)：

```powershell
cd bridge
uv sync --frozen
uv run python -m bridge.replay_controller --help
```

- **理智与源石安全默认策略**：共享配置默认**禁止碎源石补理智**（`resource_policy.allow_originite: false`，缺省亦禁止）；理智耗尽自动暂停。
- **干员练度采集双通道**：支持扫码的账号优先使用 [森空岛一键扫码工具](bridge/tools/skland/README.md)（Node.js 18+ 零第三方依赖，一次扫码导出全干员等级、技能专精与模组）；无法扫码的账号再使用 `OperBox` 识别兜底。

---

## 素材与合规红线

- 本项目与鹰角网络（Hypergryph）**无任何关系**，纯属个人技术研究性质的**非官方、非商业**开源项目。
- **零游戏素材入库与分发**：原始截图、立绘、音频、地图贴图与游戏解包表一律不入库、不随安装包分发；轨迹记录仅保留帧哈希与结构化数值索引。
- **成品严守非侵入式边界**：发布版运行时仅通过模拟器「屏幕截图 + 模拟触控输入」工作，**不读取游戏进程内存、不注入 DLL、不修改任何游戏客户端文件或通信包**。
- **隐私红线**：严禁向仓库提交任何个人绝对路径、账号 UID、登录凭据或本机私有配置（由 `scripts/check_privacy.py` 与 `scripts/check_private_paths.py` 自动门禁拦截）。
- **权利方异议响应**：若鹰角网络或相关权利方对本项目任何内容提出异议，维护者承诺在收到通知后第一时间配合处理（整改、移除或下架），联系渠道为本仓库 GitHub Issue。

---

## 贡献

### 贡献者（Contributors）

- **EricEricEr** — 项目发起人、路线裁决与核心维护者
- **Antigravity (Google DeepMind)** — AI 协作者（架构设计、算法实现、感知/执行闭环、测试审计与工程交付）

### 参与方式

各子目录的 `AGENTS.md` 载有对应包的环境命令、模块边界与代码规范。提交代码前请确保 `uv run pytest -q`、`uv run ruff check core bridge client` 与 `python scripts/check_private_paths.py --worktree` 全部通过。
