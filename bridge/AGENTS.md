# AGENTS.md —— bridge 子包协作说明

> 本文件面向 AI 协作者，说明 `bridge/` 的当前边界与开发规范。全局隐私门禁规则同时适用（见根目录 `AGENTS.md` 与 `docs/PRIVACY.md`）。

## 定位与现状（2026-12-15）

`bridge/` 现为开发期**纯视觉实机闭环评测**与**本地名册工具**子包。早期的外部协助采集助手（ArkCollector）、云端采集派单服务、玩家手动旁路采集、旧补丁 MAA 运行时说明与 `replay_controller` 已全部下线删除。

- **独立桌面端（`client/`）不依赖 `bridge/`**：严禁在 `client/` 中导入 `bridge`。
- **仅限 MuMu 模拟器基线**（1920×1080 / DPI 320）。
- **默认禁止源石与理智药自动消耗**：`resource_policy.allow_originite` 与 `allow_medicine` 缺省均为 `false`。
- **数据目录校验**：项目数据输出通过 `data_paths.py` 校验避开系统盘，常规软件设置/系统缓存保留默认位置。
- **严禁提交隐私内容**：真实机器配置放入已忽略的 `*.local.yaml`，个人路径、账号 UID、凭据、真实名册与截图严禁入库。

## 核心目录结构

```text
bridge/
├── src/bridge/
│   ├── loop_runner.py                 # 开发期纯视觉实机闭环与对局记录
│   ├── visual_tactical_perception.py  # <25ms 零内存 1080p 粗粒度态势感知
│   ├── pure_action_channel.py         # 纯触控执行通道（手牌/朝向/机关交互）
│   ├── pure_post_battle.py            # 纯 Python 战后 AVG 跳过与结算识别
│   ├── tactical_assistant.py          # M2 配队推荐与 Stage 4.5 诊断挂载
│   ├── adaptive_decision.py           # 复用 ark_core.runtime 的门控与里程碑追踪
│   ├── battle_state.py / v9_perception.py / battle_lifecycle.py / blocker_watchdog.py
│   ├── roster_state.py / operator_data.py / data_paths.py / resource_policy.py
│   ├── stage_modes.py / nav_maa.py / navigator.py / maa_driver.py / maa_stages.py
│   ├── episode_writer.py / live_trace.py / state_logger.py
│   └── convert_episodes.py / copilot_schema.py / candidate_coverage.py
├── tools/skland/                      # 森空岛一键扫码名册导出（Node.js 18+，零依赖）
├── configs/                           # 实例模板与主线导航点位配置
├── docs/adr/                          # 历史架构决策记录
└── tests/                             # 纯逻辑单测（零真机依赖）
```

## 环境与检查命令

在仓库根目录统一执行（勿在 `bridge/` 下单独运行不带 `--all-packages` 的 `uv sync`）：

```powershell
uv sync --all-packages --all-groups
uv run pytest bridge/tests -q
uv run ruff check bridge
node --test bridge/tools/skland/collect.test.mjs
uv run python scripts/check_private_paths.py --worktree
```
