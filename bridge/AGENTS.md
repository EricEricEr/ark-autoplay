# AGENTS.md —— ark-autoplay-maa-bridge

> 本文件是所有 AI 协作者（Copilot / Codex / Cursor / Gemini CLI / Kimi Code 等）的总入口（AAIF 约定）。
> 目前仓库 CI 只运行根目录的隐私检查（`.github/workflows/privacy.yml`）；下列测试与检查需在本地运行。CI 命令若有变更，须同步更新本文件。

## 项目概述

Arknights Autoplay 合并仓的 `bridge/` 子目录：**数据工厂 + 战场状态供给**。职责：MAA 自动重放 prts.plus 作业，逐 tick 落盘结构化战场状态与动作，产出带协议版本戳的通关轨迹。当前为 **v1WIP**：重放工厂链路已实测跑通（导航/接管/落盘），另有 Windows 采集助手（ArkCollector）与云端调度；instance_pool 仍为占位 stub。按 2026-11-20 的裁决，成品运行时不依赖 MAA，本目录经 MAA 的采集与实验只用于开发期。视频/像素 autoplay 路线已冻结并移出主线（标签 `archive/pixel-route-20261120`）。

### 铁律（最高优先级）

1. **执行环境仅限 MuMu 模拟器**（1920×1080 / DPI 320 基线）；其他端一律不支持。
2. **状态采集使用配套补丁 MaaCore**：上游 pin、完整补丁、重建方法见 `maacore/README.md` 与 `UPSTREAM.json`。已确认属于上游衍生作品、采用 AGPL-3.0；历史“附加条款待粘贴”结论已由 `NOTICE.md` 更正。普通官方 DLL 不能替代。
3. 跨进程边界走版本化协议 / 落盘 JSON（为解耦与可复现性，**不再**是许可证隔离要求——全项目已统一 AGPL-3.0，见 `../core/docs/adr/0004-unify-agpl-monorepo.md`）。
4. **采集者默认禁止源石补理智**：`resource_policy.allow_originite` 缺项等同 false。只有该账号所有者明确同意才能在本地配置开放；维护者本机自抽号的既有授权单独保留，不推广到他人。共享模板保持禁止，不购买新源石或充值。
5. **个人目录路径不得入库**：代码/示例用占位符或环境变量，真实机器配置放入已忽略的 `*.local.yaml`。提交前在仓库根运行 `python scripts/check_private_paths.py --worktree`；根 `.github/workflows/privacy.yml` 检查提交快照。`--history` 可另外检查本地引用可达的历史 blob，快照检查不等于历史清理。
6. **后续更新必须不含隐私**：遵守根 `AGENTS.md` 和 `docs/PRIVACY.md`。暂存区与待推送新增提交均须通过 `scripts/check_privacy.py`，并人工复核；本地发布仓库使用 pre-commit/pre-push 门禁。旧历史按用户裁决保留，不强推。
7. **队列默认不限制每关份数或动作数**（用户明确）：不得自行套用「每关两份、最多 30 动作」；两个 CLI 参数默认 0（不限），只在用户明确指定时启用正数上限。
8. **采集失败记账后继续**（用户明确取消 C02）：不得因连续三次作业失败暂停整个采集队列或拦住后续活动阶段；失败记录/原件保留，质量隔离不计作成功。
9. **理智药按账号授权**（用户明确 C18）：共享模板 `resource_policy.allow_medicine: false`，缺项等同 false；本机自抽号的单独授权不适用于其他账号。
10. **候选覆盖与原始数据完整保留**（用户明确）：无固定编队的作业每名合格候选至少覆盖一次，不穷举所有合法组合。全部支持的动作和字段原样保存；缺失参数不能猜填；观察采集不伪造战术动作。计划、尝试、进入战斗和胜利分别统计。
11. **模型采集不按旧冒烟门槛截断整局**（用户明确 E01–E04）：默认动作数、总时限、无状态及冻结拍数均为0（不限），用真实HUD/结果证据判终。专家工厂的既有执行超时另行保留，不能混同取消。
12. **项目数据目录与系统默认目录分开处理**（用户2026-10-27澄清并要求修复）：AppData、TEMP、ProgramData等常规默认位置允许在C盘，保持正常默认行为。真实采集、名册、转换及数据包输出由用户选择非C盘位置，入口在写入/连接前校验，不能把真实资料默认塞入AppData。剿灭导航复用当前实例，CLI显式指定本地实例配置，不替用户写死盘符、安装路径或设备端口。已有资料不擅自迁移或删除。
13. **玩家手动采集**（用户2026-10-27明确选择）：玩家直接在MuMu窗口照常操作，不要求数据集作业。采集只旁路读取，不替玩家点击、导航或补给，不自动停止已有任务；实际输入、原图、近似时间对齐与未知语义分别记账。缺失的干员/技能/朝向等战术标签不补造，不将手动原始输入冒充已确认的策略监督对。
14. **采集用途分库**（用户2026-10-27明确）：按设定执行的采集与采集者日常游玩留存是两个数据集，从采集时开始区分，导出、转换和训练保留来源；用途与自动/手动执行方式分开记录。
15. **云端采集流程**（用户2026-10-28确认并要求实施）：账号以稳定ID及练度版本关联，按实际执行条件和数据缺口下发完整作业，在途与完成分账；每24小时常规上传并领取任务，可提前同步且不打断当前战斗。两类用途与质量分开统计，上传有确认、重试和去重。云端至少保留两天，主存储完整取回校验后才可按确认规则清理；本地原件保留，补给授权仍以账号所有者的本地明确授权为准。

## 目录布局

```
├── src/bridge/              # Python 包 ark-bridge
│   ├── maa_driver.py        # MAA 驱动封装：连接/回调事件流/Copilot 与 SingleStep 下发/adb 截图点触
│   ├── nav_maa.py           # Copilot 直达：用 MAA 的 Copilot 任务一次完成导航 + 执行作业
│   ├── navigator.py         # 主线导航：逐关固定点位（钳位锚定）+ 蓝钮像素校验进 briefing
│   ├── maa_stages.py        # 关卡可导航性判定（依据 MaaCore 源码）
│   ├── replay_controller.py # 作业重放调度（数据工厂主循环）：领作业→进图→执行→结算推进→存盘
│   ├── battle_state.py      # 补丁 MaaCore 的 BattleState 回调 → 协议化状态序列
│   ├── battle_lifecycle.py  # 战斗生命周期：按 HUD/结算/主页证据判定，不用数值冻结代替结束
│   ├── state_logger.py      # 作战期节拍截图（1.5s tick + 事件补拍，PNG 落盘）
│   ├── blocker_watchdog.py  # 卡死自愈看门狗：阻断画面像素检出（判负结算/等级过低横幅/
│   │                        #   同步弹窗）+ 战斗中剧情冻结停滞检测（story_freeze，文本区
│   │                        #   连点）+ 点屏消解 + episode 记账（blockers_dismissed /
│   │                        #   battle_result；单测全合成图，真实截图不入库）
│   ├── live_trace.py        # 采集中即时保存原始事件和状态，中断也保留已收到的数据
│   ├── episode_writer.py    # 轨迹写出（protocol_version 戳 + 截图校验哈希）
│   ├── convert_episodes.py  # 采集端离线配对/结构验收；输出新目录，不动原件，无视频依赖
│   ├── gen_queue.py         # 生成重放队列（覆盖优先）
│   ├── candidate_coverage.py  # 无固定编队作业：每名合格候选至少覆盖一次
│   ├── roster_state.py      # 名册统一入口：练度双通道 + 部署掩码
│   ├── collect_operbox.py   # OperBox 名册采集
│   ├── resource_policy.py   # 账号资源权限：采集者默认禁止源石
│   ├── copilot_schema.py    # MAA 作业动作语义：保留全部受支持动作和字段
│   ├── source_originals.py  # 原始作业补全：缺失字段不猜填
│   ├── stage_modes.py       # 从原始关卡身份解析模式与导航身份
│   ├── collection_*.py      # 采集用途分库、质量分账、分库转换
│   ├── manual_*.py          # 玩家手动采集：旁路记录、原始输入解析、离线整理
│   ├── data_paths.py        # 项目数据与导出路径校验
│   ├── loop_runner.py       # 实验性模型闭环（需 core 训练环境与本地模型产物）
│   ├── collector/           # Windows 采集助手（ArkCollector）
│   ├── cloud/               # 云端采集调度：账号练度、在途任务、可核验的数据交接
│   ├── resources/           # 运行时资源（战斗生命周期判定参数、post_battle 任务）
│   └── instance_pool.py     # MuMu 多开实例池（占位 stub）
├── maacore/                 # 上游 pin 与重建说明；源码 checkout 放在仓库外（见其 README 的 $MAA_SRC）
├── patches/                 # 对 fork 的本地改动补丁（按序编号，不直接改 fork 树）
├── configs/
│   ├── jobs_main_v1.json    # v1 主线低星作业队列（内嵌 MAA 形态作业 + prts.plus 署名）
│   ├── nav_main.yaml        # 主线导航固定点位表（钳位锚定坐标 + 蓝钮校验参数）
│   ├── jobs/                # 后续每关重放任务定义（作业 id、阵容、变体数）
│   └── instances/           # MuMu 实例定义（端口/分辨率/DPI；example.yaml 为模板，
│                            #   mumu_local.yaml 为开发机实例，路径属机器本地配置）
├── docs/                    # 采集者指南、采集助手、手动采集、云端采集；adr/ 为决策记录
├── tools/skland/            # 森空岛扫码练度导出（Node.js 18+，无 npm 依赖）
├── tests/                   # 纯逻辑单测（转换器/写出器/几何表/像素判定）
├── LICENSE                  # AGPL-3.0
└── NOTICE.md                # 衍生作品声明与已核实的上游许可/使用约束
```

### 运行时依赖（本机执行，非 CI）

- **配套补丁 MAA 运行时**：`maa_driver` 经 `Asst.load` 调用；DLL、resource、Python/asst 必须配套，见 `maacore/README.md`。驱动期间 MAA GUI 保持关闭。采集者以 `example.yaml` 创建 `*.local.yaml` 本地配置。
- **MuMu 12 模拟器**（1920×1080 / DPI 320）+ 其自带 adb；实例地址入同上配置。
- 数据落盘根（episodes/tmp/debug）由运行参数 `--work` 指定，属机器本地目录。
- 采集分工见 `docs/collect-only.md` 与 `docs/collect-and-convert.md`；当前结构化训练不需要 MP4/PNG 输入。`python -m bridge.convert_episodes --data-root <根> --out <新目录>` 仅用标准库做离线转换，不连接游戏、不建词表或分配训练划分。
- 练度采集优先 `tools/skland/collect.mjs --data-root <自选目录>` 一键扫码导出（现有 Node.js 18+，无 npm 依赖）；不能扫码才用 OperBox。全部技能/模组和原始响应保留在名册中，登录态留在所选目录的 `.secrets/`。扫码工具离线检查：`node --test tools/skland/collect.test.mjs`。

## 环境命令

依赖管理用 [uv](https://docs.astral.sh/uv/)（Python ≥ 3.12）：

三个包是一个 uv 工作区，共用仓库根的 `.venv`。开发机用 `uv sync --all-packages --all-groups` 安装或同步，不要在 bridge/ 下单独 `uv sync`：那会按单个包精确同步，卸掉 core/client 与训练依赖。

```bash
uv sync --all-packages --all-groups   # 开发机：同步整个工作区（可在任意子目录执行）
uv run pytest        # 运行测试
uv run ruff check    # lint
uv run ruff format --check   # 格式检查（如启用）
uv run pyright       # 类型检查（引入 pyright 后启用；当前未配置，属 TODO）
```

以上命令在本地运行；仓库 CI 目前只运行根目录的隐私检查。

## 代码风格

- ruff（规则集见 `pyproject.toml`）；类型注解全覆盖（向 pyright strict 靠拢）；
- **docstring 一律用中文**，每个模块 docstring 写清职责（可引用设计文档章节号）；
- 注释/文档中禁止出现不合规表述（见下方红线）；
- 一切配置入 `configs/`，禁止代码内魔法数字；协议相关常量（如 `PROTOCOL_VERSION`）集中定义并注明与 core 仓库协议库的对齐关系。

## 测试约定

- 纯逻辑单测逐步补到高覆盖；执行层不依赖真机（golden 文件 + tick 流回放）；
- 测试代码放 `tests/`，pytest 发现路径已在 `pyproject.toml` 配好。

## PR 约定

- 标题格式：`<type>(<scope>): <摘要>`，type ∈ `feat / fix / chore / docs / test / refactor / ci / protocol`，scope 用模块名（如 `state_logger`、`instance_pool`）。
- **必须按 ReviewBench 九类打标**（Correctness / Security / Reliability / Maintainability / Testing / Performance / API architecture / Accessibility / Documentation × High / Medium / Low），逐项自评后提交。
- 协议字段改动：必须升 `PROTOCOL_VERSION` 并在 PR 描述附迁移说明。

## 安全红线（违反即打回）

1. **禁止提交任何游戏素材**：游戏截图、立绘、地图素材、解包数据（ArknightsGameData）版权归鹰角网络，一律不进仓库（落盘数据目录已在 `.gitignore` 兜底，但仍须自查）。
2. 全项目已统一 AGPL-3.0，允许 core/bridge/client 相互 import；跨进程协议仍版本化。实验性模型闭环与专家采集使用不同数据根。
3. 自动化方式只做"截图 + 模拟输入"（ADB），不读内存、不改客户端。
4. 文档与代码中禁止出现任何暗示使用本工具可规避游戏运营方检测或处罚的表述。
5. 密钥、账号、cookie 等任何凭据不入库。

## 参考

- 设计文档（v2.1 立项方案）：§3 许可证策略、§5.2 本目录树、§6 数据协议、§10 数据工厂、§13 工程质量体系。
- 相关目录：`core/`（协议 / 感知 / 模型 / 训练 / 评测）、`client/`（玩家端）；三者同为 AGPL-3.0。
