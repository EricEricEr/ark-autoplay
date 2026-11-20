"""ark-bridge：Arknights Autoplay 开发期数据工厂与战场状态供给包。

本包经配套补丁 MaaCore 驱动 MuMu，负责：

- prts.plus 作业自动重放（replay_controller）
- 战场状态落盘（battle_state / state_logger）
- 通关轨迹写出（episode_writer）与采集端离线转换（convert_episodes）
- 面向玩家的采集助手（collector）与云端采集调度（cloud）
- 实验性模型闭环（loop_runner）
- MuMu 多开实例池管理（instance_pool，占位）

成品运行时不依赖 MAA（2026-11-20 裁决），本包只用于开发期采集与实验。
跨进程边界使用版本化协议 / 落盘 JSON。
"""

__version__ = "0.0.1"
