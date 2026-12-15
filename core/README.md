# Arknights Autoplay — Core（核心底座）

`core/` 是整个工作区的算法、协议、特征与感知底座，同时为独立桌面端（`client/`）和开发期实机闭环（`bridge/`）提供无重型依赖的纯 Python / NumPy / ONNX Runtime 核心组件。

## 模块总览

| 子包 | 核心职责 |
|---|---|
| `ark_core.protocol` | 版本化状态—动作—轨迹协议（`state` / `action` / `episode` / `version`）与 `Deploy`/`Retreat` 冷却节流（`action_cooldown`） |
| `ark_core.features` | M1 统一特征构建器（`unified_builder`）：官方解包表精确干员面板与技能公式（`operator_stats`）、通用装置/机制注册表（`mechanics_registry`）、地形路径必经度与高台覆盖先验（`stage_geometry`）、离线中文文本语义包加载（`text_pack`） |
| `ark_core.perception` | 纯 Python 零 OCR 画面感知：顶栏 HUD 识别与物理滤波（`hud`）、手牌栏与冷却检测（`hand_bar`）、棋盘透视与纯白菱形检测（`tile_map`）、粗视觉敌情网格检测（`enemy_det`）、名册视觉解析（`roster_visual`） |
| `ark_core.runtime` | `bridge` 与 `client` 共用的自适应稀疏决策门控（`adaptive_decision`）、跨拍在场台账（`battle_ledger`）、纯视觉战后判定（`post_battle`）与独立运行隔离校验（`zero_maa`） |
| `ark_core.squad` | M2 关卡自适应配队器 `SquadBuilder v1` 契约与纯 NumPy/ONNX Runtime 推理（`schema` / `onnx_runner`） |
| `ark_core.stage45` | 阶段 4.5 卡关建议引擎：通关率估算器（`pass_rate`）、反事实最小代价建议器与高容错常规队排序（`advisor`）、紧凑参考包读写（`ref_pack`）、多镜像只读同步与全文件 SHA-256 验签（`remote_sync`） |
| `ark_core.evaluation` | 整章零泄漏家族切分与封存集 `sealed_holdout_v1` 防护（`splits`）、细粒度眼/手/脑归因器（`attribution`）、评测报告（`report`） |
| `ark_core.export` | 紧凑策略网络 ONNX 因果导出与 INT8 动态量化管线（`to_onnx` / `quantize` / `onnx_schema`） |
| `ark_core.datapipe` / `models` / `training` | 静态特征数据管线、基础策略网络与离线训练框架 |

## 常用命令

在仓库根目录执行（三个子包共用同一 `.venv`）：

```powershell
uv sync --all-packages --all-groups
uv run pytest core/tests -q
uv run ruff check core
```

## 许可证与合规

采用 **AGPL-3.0**（见 [LICENSE](LICENSE)）。本仓库不入库、不分发任何游戏原始截图、立绘或官方解包素材；`core/data/` 仅保留 schema 说明与合成测试样例。更多全局信息请见根目录 [README.md](../README.md) 与 [docs/PRIVACY.md](../docs/PRIVACY.md)。
