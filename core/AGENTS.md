# AGENTS.md —— ark-autoplay-core

> AI 协作 agent 的总入口（AAIF 开放标准，Copilot / Codex / Cursor / Gemini CLI 通用）。
> 目前仓库 CI 只运行根目录的隐私检查（`.github/workflows/privacy.yml`）；下列测试与检查需在本地运行。CI 命令若有变更，须同步更新本文件。

## 项目概述

明日方舟自主作战 AI 合并仓的 core 子目录（AGPL-3.0）：协议、数据管线、实体 Transformer、状态行为克隆、SSL/K 折评测与实验性推理。像素轨道、DAgger、完整 ONNX 玩家端仍未交付。视频/像素 autoplay 路线已于 2026-11-20 冻结并移出主线（标签 `archive/pixel-route-20261120`）。与 bridge/client 同属单仓，可相互 import；跨进程使用版本化协议。

## 目录布局

```text
src/ark_core/
├── protocol/      # action 常量在用；state/version 只被测试引用；episode、migrations/ 为占位
├── perception/    # 占位：state_builder、tile_map、enemy_det
├── models/        # track_a/：policy_v1（主模型）、policy（v0，仍作基础库）、all_fields（多任务）；
                   # encoder/features/heads/pointer 与 track_b/ 为占位
├── training/      # imitate / imitate_v1 / state_action_data / all_fields_* / rotation / kfold / pretrain_ssl；
                   # augment、dagger 为占位
├── infer/         # 在线推理胶水（track_a_v1：battle_state → 合法作业动作，链路冒烟层，非能力证据）
├── evaluation/    # 占位（家族划分实际在 datapipe.stages_meta / training.kfold / rotation）
├── export/        # 占位（to_onnx / quantize）
├── datapipe/      # 数据管线 v1（featvec/关卡元数据/作业转换/装置类别词表/低练分桶，ADR-0002；
                   # stagefeat 关卡静态特征 v1（ADR-0003）/ routefeat 路线几何→每格通道（v1.1））
└── baselines/     # 占位
configs/           # 实验配置（yaml，一实验一配置，禁止代码内超参）
tests/             # unit / integration / golden（合成样例）/ leak（划分泄漏检查）
data/              # 仅 schema 说明与合成样例，真实数据永不入库
docs/              # rfc/（协议）、adr/（决策记录）、评测报告
```

## 环境命令（本地运行）

| 命令 | 用途 |
|---|---|
| `uv sync --all-packages --all-groups` | 安装或同步整个工作区（三个包共用仓库根的 `.venv`，可在任意子目录执行） |
| `uv run pytest` | 运行全部测试（unit + leak + 占位） |
| `uv run ruff check` | lint 检查 |
| `uv run pyright` | 类型检查 |

**训练依赖是独立可选的 `train` 组**（torch + numpy，约 2.5GB）：

| 命令 | 用途 |
|---|---|
| `uv sync --all-packages --all-groups` | 开发机安装或同步整个工作区，含训练依赖。三个包共用仓库根的 `.venv`；不要在 core/ 下单独 `uv sync`，那会卸掉 bridge/client |
| `$env:ARK_ML_ROOT="<数据根>"` | 训练管线所有输入/输出路径的根（机器路径不入库） |
| `uv run python -m ark_core.training.run build` | 构建模仿学习数据集（episodes → npz） |
| `uv run python -m ark_core.training.run train` | 训练 track_a（配置见 `configs/imitation_v0.yaml`） |
| `uv run python -m ark_core.training.run_v1 build` | 构建 **v1** 数据集（真机 battle_states ↔ 作业动作对 → npz，配置见 `configs/imitation_v1.yaml`） |
| `uv run python -m ark_core.training.run_v1 train` | 训练 v1（状态注入版 track_a；指标含 macro-F1 与同口径常数基线，链路冒烟不作能力证据） |
| `uv run python -m ark_core.training.all_fields_run --config configs/all_fields.yaml` | **当前最新训练入口**：全部资料按可用字段训练，家族轮换后全量拟合（见 `docs/all-fields.md`） |

torch 缺失时 `tests/unit/test_imitation.py` 自动 skip，故未装 train 组也能跑全部门禁。
训练任务定义、指标口径与**能力边界**见 `docs/adr/0005-imitation-v0.md`（v0 无战场状态，
不是自主作战，不得如此表述）。

## 代码风格

用户已明确（2026-10-27）：按设定执行的采集与采集者日常游玩留存从软件采集时开始分为两个数据集，导出、转换和训练保留用途区分；用途不等同于自动或手动执行方式。

用户已明确（2026-10-27）：系统默认设置与缓存允许在C盘，项目资料及产物输出由用户选择非C盘位置。静态数据构建未指定数据根或输出位置时不得回退写入仓库；旧输入可继续读取，已有资料不自动迁移或删除。

用户已确认（2026-10-27）的当前监督训练流程：轮换验证后最终全量训练，各份有标签数据均参与训练和折外评测，不再永久固定四关只做验证。流程说明见 `docs/rotation-full.md`；折外成绩与最终全量模型的已见数据成绩分别报告，预训练接触过的验证数据不能冒称完全未见。

用户进一步确认全部539份资料按各自可用字段利用：失败、未知、无状态资料也须进入适用的辅助训练及评测，共享权重进入最终策略；缺失字段不能造标，失败资料不能冒充成功动作。逐份实际优化次数与各任务分母必须可核对，流程见 `docs/all-fields.md`。

用户已确认的全量数据规则：默认不按动作、格子、出怪、编队、词表、网格边长或路线点数截断数据；预训练和评测不抽取前若干局/批。无标签观察和未配对原始流保留并注明用途，监督训练只使用可配对标签。新模型采用变长编队指针；旧固定头权重按原结构兼容加载。计算批大小不代表数据集条数上限。

- lint 强制走 ruff（配置见 `pyproject.toml`），提交前本地先跑 `uv run ruff check`。
- 所有公共 API 必须有类型注解；pyright（basic 模式）不得报错。
- docstring 与注释一律使用中文；每个模块首行 docstring 写清职责。
- 立项骨架期：占位 stub 用 `# TODO(Mx)` 标注所属里程碑，不写真实实现逻辑。
- 一切超参入 `configs/`（yaml），禁止代码内魔法数字。

## PR 约定

- 标题格式：`type(scope): 摘要`，`type ∈ {feat, fix, chore, docs, test, refactor, perf}`，scope 取模块名（如 `protocol`、`track_a`）。
- 所有 PR（人审或 agent 审）必须按 **ReviewBench 九类缺陷 × 三级严重度**打标：Correctness / Security / Reliability / Maintainability / Testing / Performance / API architecture / Accessibility / Documentation × High / Medium / Low。
- 本地测试全部通过、隐私检查通过才可合入；模型类改动须附评测报告。
- 协议改动走 RFC（`docs/rfc/`），必须升 `protocol/version.py` 版本号并在 `protocol/migrations/` 提供迁移器。

## 安全红线

- **禁止提交任何游戏素材**：截图、立绘、地图素材、解包数据（ArknightsGameData）版权归鹰角网络，一律不入库；`data/` 只放 schema 与合成样例。
- **跨目录解耦（历史沿革）**：三仓时代 core/client 禁止 import bridge（AGPL 隔离，由已删除的 `license-guard` 工作流强制）。2026-10-09 全项目统一 AGPL-3.0 后该隔离**已非必需**，`core/`、`bridge/`、`client/` 之间可自由 import（见 `docs/adr/0004-unify-agpl-monorepo.md`）。跨进程边界仍走版本化协议 / 落盘 JSON，理由是解耦与可复现性，不再是许可证。
- **禁止提交密钥与凭据**；权重与数据集只发布到 Hugging Face，不入 git。
- 评测划分最高准则：按关卡家族（章节 / 活动）划分训练 / 测试，严禁按对局随机划分；泄漏检查用例位于 `tests/leak/`。
