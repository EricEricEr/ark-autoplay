"""ark-client：Arknights Autoplay 玩家端客户端顶级包。

职责：
    - 面向玩家本机的可安装程序：屏幕抓取（capture）→ 本地 ONNX CPU 推理（runtime）
      → 子弹时间时序调度（scheduler）→ MuMu 模拟器模拟输入（input）；
    - 首次启动风险告知（risk_notice）、首次运行公开数据引导（bootstrap）与桌面界面（ui）。
    - 仅支持 MuMu 模拟器（Windows 10/11 x64）。

铁律：本包严禁 import 任何 bridge 仓库（ark-autoplay-maa-bridge，AGPL-3.0）的代码；
感知状态与决策权重一律通过版本化协议与发布 artifact 消费，且成品运行期零 MaaCore.dll。
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
