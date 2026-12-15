# Arknights Autoplay

> 面向明日方舟的开源自主战术决策系统：无需逐关人工脚本，结合**纯视觉自主作战 AI**、**关卡自适应配队（M2）**与**卡关练度/干员反事实诊断（Stage 4.5）**，并在普通电脑 CPU 上本地毫秒级推理运行。
>
> An open-source, unofficial, non-commercial tactical AI suite for Arknights — combining pure-vision autonomous battle play, stage-adaptive squad building, and counterfactual roster/clear-rate advising on ordinary CPU hardware.

**许可证：AGPL-3.0**（见 [LICENSE](LICENSE)）— 任何人可自由使用、修改与分发，但不得做成闭源商用产品；任何分发或网络服务部署均须以 AGPL-3.0 公开对应源码。

---

## 桌面端快速体验（Windows x64 便携版）

普通用户无需配置 Python 环境，可直接前往 GitHub Releases 下载最新预发布便携包：

- **桌面端便携包**：[`client-v0.2.0-preview`](https://github.com/EricEricEr/ark-autoplay/releases/tag/client-v0.2.0-preview)（`ArkClient-Windows-x64.zip`，约 `76.1 MiB`，附 `.sha256` 校验文件）
- **卡关建议公开资产包**：[`stage45-v2.1.0`](https://github.com/EricEricEr/ark-autoplay/releases/tag/stage45-v2.1.0)（支持在客户端内一键在线同步，同步源包含 [ModelScope 魔搭公开数据集镜像](https://www.modelscope.cn/datasets/ericericer/ark-autoplay-stage45-bundles) 与 GitHub Release，全文件强制 SHA-256 验签）

### 开箱步骤
1. 下载 `ArkClient-Windows-x64.zip` 并核对 `ArkClient-Windows-x64.sha256`，解压至本地任意非系统盘目录（需 Windows 10/11 x64，复用系统自带 Edge WebView2 运行时）。
2. 双击 `ArkClient\ArkClient.exe` 启动（如需兼容旧版窗口，可在命令行附加 `--legacy-tk`）。
3. 首次启动请阅读并确认风险声明，随后在 **「设置与数据」** 中完成本机公开游戏数据初始化（原始游戏素材不随安装包分发）。
4. 若需使用 **配队推荐** 或 **卡关建议**，可使用内置的 [森空岛扫码工具](bridge/tools/skland/README.md)（Node.js 18+ 零第三方依赖）一键导出本地名册 JSON，或用 `OperBox` 识别兜底；名册数据仅在本机计算，绝不上传。

### 桌面端四大模块与界面设计
- **全屏 WebGL 实时物理天空与四档毛玻璃界面**：按系统时间与天文公式连续缓慢演算太阳高度、方位角与风驱流云，支持 **「浅色 / 深色 / 跟随系统 / 随天空」** 四档主题。实时地点与当地天气联动**默认关闭**（纯离线运行）；仅在「设置与数据」阅知隐私说明并手动开启后，于后台静默拉取 Open-Meteo 气象光学参数驱动天空色彩，前台界面始终不展示具体地点或天气文字。
- **自动作战**：基于 MuMu 模拟器纯画面截屏（`NemuIpc` / `ADB`）与模拟触控（`NemuTouch` / `ADB`）完成读图、部署、二段朝向拖拽、开技能、撤退与场地机关交互，普通 4 核无独显 CPU 上单步模型推理耗时约 `10–16 ms`。
- **配队推荐（M2 SquadBuilder v1）**：随包内置 `squad_builder_int8.onnx`（`15.82 MiB`），结合关卡地形/敌情画像与本地干员名册自动推荐高容错编队（默认 11 槽，CPU 推理约 `5–16 ms`），由玩家自行进关确认阵容。
- **卡关建议（Stage 4.5）**：结合模拟器与实机两类证据判断是否真打不过；若存在更优解，本机逐项执行反事实重估并按最小养成代价排序（优先 4–12 人高容错常规作业），给出具体换人、借助战、提练度或补强干员建议及社区作业佐证。
- **环境自检**：支持一键或命令行 `--self-check` 检测独立本地运行环境、模型加载状态与本机 CPU 推理耗时。

---

## 系统架构

本仓库采用统一 `uv` 工作区管理三个子包（合并历史见 [ADR-0004](core/docs/adr/0004-unify-agpl-monorepo.md)）：

```text
MuMu 模拟器 ── NemuIpc / ADB 截屏 ──► 纯 Python 感知层 (HUD / 棋盘菱形 / <25ms 粗视觉态势)
                                                 │
                                                 ▼
      模拟触控执行 (二段朝向 / 技能 / 机关) ◄── 本地 ONNX CPU 决策 (retrain_v10_4, ~14 ms)
                                                 │
本地干员名册 (森空岛扫码, 绝不上传) ──► M2 自适应配队 (SquadBuilder v1) & Stage 4.5 卡关建议 (多镜像同步)
```

| 子包 | 角色定位 | 核心模块 |
|---|---|---|
| [`core/`](core/) | **算法、协议与特征底座** | 版本化状态—动作协议与冷却节流（`protocol`）、M1 统一干员/机制/地形与离线文本特征（`features`）、纯 Python HUD/手牌/棋盘/粗视觉感知（`perception`）、共用门控与情景追踪运行时（`runtime`）、M2 配队推理（`squad`）、Stage 4.5 通关率估算/反事实建议/多镜像同步（`stage45`）、零泄漏家族切分与归因（`evaluation`）、ONNX 导出与 INT8 量化（`export`） |
| [`client/`](client/) | **独立桌面端应用** | WebGL 物理天空 + 四档毛玻璃 Edge WebView2 桌面 UI（`ui`）、MuMu 高速截屏与纯触控后端（`capture` / `input`）、ONNX CPU 策略推理与调度器（`runtime` / `scheduler`）、首次风险告知与公开数据本机引导（`risk_notice` / `bootstrap`）、便携版打包与自检脚本（`installer`） |
| [`bridge/`](bridge/) | **开发期纯视觉实机闭环与名册工具** | 开发期纯视觉实机评测闭环（`loop_runner`、`pure_action_channel`、`pure_post_battle`、`visual_tactical_perception`）、M2/Stage 4.5 战术挂载（`tactical_assistant`）、名册解析（`roster_state`）与 [森空岛一键扫码导出工具](bridge/tools/skland/README.md) |

---

## 当前实证进展（2026-12-15）

项目所有核心胜率均统一以 **严格 3★ 零漏怪（`zero_leak_win_rate`）** 为唯一主指标，并按关卡数计算 bootstrap 95% 置信区间（`10,000` 次重采样）；含 2★ 过关率仅作附注。原主线第 1、4 章留出关已改称验证集 `validation_22`，另设 30 关未见封存集 `sealed_holdout_v1` 严格保护，仅里程碑验收开启。

| 能力模块 | 当前状态 | 关键核验指标 |
|---|---|---|
| **现役作战主干 `retrain_v10_4`** | ✅ 已封板随包 | `~6.96M` 参数（INT8 `8.64 MiB`，4 核 CPU `10–16 ms`）；51 关梯子均衡主力阵容严格 3★0 漏 **`93.5% [86.3, 99.3]`**（`validation_22` `90.9%`），配 M2 11 槽换队 **`90.8% [83.0, 98.0]`**，社区固定阵容 **`73.9% [62.1, 85.0]`**；固定开发集 `dev_40` 社区 `44.2%` / 均衡 `49.2%` |
| **M2 配队推荐 `SquadBuilder v1`** | ✅ 已封板随包 | `15.65M` Set-Transformer + 自回归解码器（INT8 `15.82 MiB`，4 核 CPU `5–16 ms`）；在 51 关梯子换队将严格 3★0 漏由 `73.9%` 提升至 **`90.8%`**（`+16.9 pp`） |
| **Stage 4.5 卡关建议 `v2.1.0`** | ✅ 三端上线验签 | 覆盖 `2,256` 关参考包（`88.74%` 含高容错常规队）；Gate 1 `@0.35` 未见家族误判率 **`7.03% / 7.57%`**（`≤10%` PASS）、250 关达标抽检 `0.00%`；Gate 2 24 关三模式模拟恢复 **`23/24 = 95.83%`**（`≥70%` PASS）；支持魔搭/GitHub 多镜像回退只读同步与全文件 SHA-256 验签 |
| **开发期纯视觉实机闭环（`bridge`）** | ✅ 本地端验证 | 单拍墙钟中位 `221 ms`，1080p 粗视觉感知中位 `21.3 ms`；`bridge` 挂载 M2 + Stage 4.5 端到端闭环（`0-3` / `2-3` / `3-8` / `4-5`）全数实现严格 3★0 漏通关 |
| **新版桌面端便携包 `client-v0.2.0-preview`** | ✅ 预发布上线 | 压缩包 `76.11 MiB`（含三件套模型 `25.66 MiB`），全文件个人路径与禁载扫描 `0 findings`；脱离源码解压黑盒实测作战推理 `13.97 ms`、配队 `16.10 ms`、Edge WebView2 窗口冷启零异常 |

> **说明**：官方客户端最终验收与后续模型路线研究仍在推进中；2026-11-20 冻结的早期像素/视频端到端探索已归档于 Git 标签 `archive/pixel-route-20261120`。

---

## 开发者快速开始

### 1. 同步完整工作区并运行测试
环境要求：Windows 10/11 x64（或 Linux 开发环境）、Python 3.12+、[uv](https://docs.astral.sh/uv/)。三个子包共享仓库根目录同一 `.venv`：

```powershell
git clone https://github.com/EricEricEr/ark-autoplay.git
cd ark-autoplay

# 在仓库根目录同步全部子包与测试依赖（请勿在子包内单独运行不带 --all-packages 的 uv sync）
uv sync --all-packages --all-groups

# 运行单元测试、代码规范检查与隐私路径门禁
uv run pytest -q
uv run ruff check core bridge client
uv run python scripts/check_private_paths.py --worktree
```

### 2. 从源码启动或打包桌面端

```powershell
# 启动新版 WebGL 物理天空桌面端（自动调用 Windows Edge WebView2）
uv run python -m client.ui.app

# 无窗口执行本地运行环境与模型推理耗时自检
uv run python -m client.ui.app --self-check

# 使用传统 Tkinter 兼容界面
uv run python -m client.ui.app --legacy-tk

# 在仓库外目录构建独立 Windows x64 便携压缩包（<= 100 MiB）
uv run python client/installer/build_client.py --out E:\path\to\build_out --onnx <v10_4.onnx> --squad-onnx <squad.onnx> --text-pack <text_sem_pack.npz>
```

### 3. 森空岛一键扫码导出本地名册

```powershell
# 需 Node.js 18+（零 npm 依赖），名册仅保存在自选本地目录，绝不上传
node bridge/tools/skland/collect.mjs --data-root <你的本地非系统盘目录>
```

更多模块与规范请查阅：[client 说明](client/README.md)、[core 说明](core/README.md)、[bridge 说明](bridge/README.md) 与 [隐私发布规范](docs/PRIVACY.md)。

---

## 合规与隐私红线

- **非官方声明**：本项目与鹰角网络（Hypergryph）无任何关系，属开源、非商业的技术研究项目。
- **零游戏素材分发**：游戏截图、立绘、音频、地图贴图与官方解包表一律不入库、不随安装包分发；客户端在玩家首次运行时按需在本地下载公开游戏数据并离线生成数值特征。
- **非侵入式边界**：桌面端运行期仅通过模拟器的屏幕捕获与模拟触控交互，**不读取游戏进程内存、不注入 DLL、不修改客户端文件或网络通信包**。
- **零名册上传与天空隐私**：玩家干员名册仅在本机参与运算；WebGL 天空默认完全离线，仅用户手动授权后静默读取天气光学数值且不在前台展示地点。
- **隐私提交门禁**：严禁提交任何个人路径、账号 UID、凭据、Token 或私有配置，由 `scripts/check_privacy.py` 与 `scripts/check_private_paths.py` 自动拦截（详见 [docs/PRIVACY.md](docs/PRIVACY.md)）。
- **权利方异议响应**：若鹰角网络或相关权利方对本仓库任何内容存在异议，维护者承诺在收到通知后第一时间配合处理（整改、移除或下架），请通过本仓库 GitHub Issue 联系。

---

## 贡献者与参与方式

### 贡献者（Contributors）
- **EricEricEr** — 项目发起人、路线裁决与核心维护者
- **Antigravity (Google DeepMind)** — AI 协作者（架构设计、算法与前端实现、感知/执行闭环、测试审计与工程交付）

### 参与贡献
欢迎通过 Issue 与 Pull Request 参与改进。提交前请确保本地通过 `uv run pytest -q`、`uv run ruff check core bridge client`、`uv run python scripts/check_private_paths.py --worktree` 与 `uv run python scripts/check_privacy.py --staged`。
