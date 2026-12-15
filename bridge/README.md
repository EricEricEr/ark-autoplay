# bridge —— 开发期纯视觉实机闭环与名册工具

本子包是 `ark-autoplay` 的开发期实机评测闭环与名册工具层（早期人工协助采集助手、云端派单服务与补丁运行时等过时组件已于 2026-12-15 清理移除）。

## 核心模块

| 模块 | 职责 |
|---|---|
| `loop_runner` | 开发期纯视觉模型实机闭环（`pure_visual_tick_stream`）、在场坐标台账与对局录制 |
| `visual_tactical_perception` | `<25 ms` 零内存 1080p 粗粒度敌情与我方血条态势感知 |
| `pure_action_channel` | 纯 Python 屏幕触控通道：高台透视校准、手牌槽位定位、二段朝向滑动、机关/障碍箱交互 |
| `pure_post_battle` | 纯 Python 战后 AVG 跳过、3 帧稳态结算星级识别与退回关外 |
| `tactical_assistant` | 统一挂载 M2 `SquadBuilder v1` 配队推荐与 Stage 4.5 战败反事实建议（支持 `from_synced_cache`） |
| `adaptive_decision` | 复用 `ark_core.runtime` 的自适应稀疏决策门控与双时间尺度情景里程碑追踪 |
| `roster_state` / `tools/skland/` | 本机干员名册统一解析，以及 [森空岛一键扫码导出工具](tools/skland/README.md)（Node.js 18+ 零第三方依赖） |
| `convert_episodes` / `copilot_schema` / `candidate_coverage` | 历史轨迹配对解析与训练数据读取兼容组件 |
| `data_paths` / `resource_policy` / `stage_modes` | 非系统盘数据目录校验、默认禁止源石策略与关卡模式解析 |

## 常用命令

在仓库根目录执行（与 `core` / `client` 共用 `.venv`）：

```powershell
# 运行 bridge 单元测试与代码检查
uv run pytest bridge/tests -q
uv run ruff check bridge

# 森空岛一键扫码导出本地名册（Node.js 18+，零依赖）
node bridge/tools/skland/collect.mjs --data-root <你的本地非系统盘目录>
node --test bridge/tools/skland/collect.test.mjs
```

## 许可证

全项目统一采用 **AGPL-3.0**（见 [LICENSE](LICENSE) 与 [NOTICE.md](NOTICE.md)）。真实账号名册、截图、凭据与私有配置严禁入库。
