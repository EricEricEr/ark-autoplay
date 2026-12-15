# ark-autoplay-client

> Arknights Autoplay 独立桌面端：全屏 WebGL 实时物理天空毛玻璃界面、普通 PC CPU 毫秒级 ONNX 推理、M2 自适应配队与 Stage 4.5 卡关建议。

## 核心能力

- **现代桌面 UI（`client.ui`）**：基于轻量 `pywebview` 复用 Windows 原生 Edge WebView2 运行，内置 `127.0.0.1` 一次性令牌认证的纯标准库回环服务（保留 `--legacy-tk` 兼容兜底）。
  - 全屏 WebGL 实时物理天空（`sky_gl.js` + `sky_service.py`）：按系统时间秒级演算太阳高度与方位角，并支持「浅色 / 深色 / 跟随系统 / 随天空」四档毛玻璃主题；
  - 实时地点与当地天气联动**默认关闭**（纯离线演算），仅在「设置与数据」明确告知后由用户自行开启，开启后后台静默读取 Open-Meteo 气象光学参数驱动天空着色，前台绝不展示具体地点或天气文字。
- **纯视觉自主作战（`capture` / `input` / `perception_encoder` / `runtime` / `scheduler`）**：
  - 仅支持 MuMu 模拟器（1920×1080 / DPI 320 基线），通过 `NemuIpc` 共享内存 / `ADB` 截屏与 `NemuTouch` / `ADB` 二段朝向拖拽与免滑直投执行动作；
  - 本地 ONNX Runtime CPU 推理（`retrain_v10_4_int8.onnx`），普通 4 核无独显 PC 单帧耗时约 `10–16 ms`。
- **配队推荐与卡关建议**：
  - 内置 M2 `SquadBuilder v1`（`squad_builder_int8.onnx`）本地推荐编队；
  - 集成 Stage 4.5 本地反事实诊断与多镜像只读同步（魔搭 / GitHub Release，全文件强制 SHA-256 验签），名册仅留本机计算、绝不上传。
- **合规与安全边界**：首次启动展示不可跳过风险告知（`risk_notice.py`）；首次运行在玩家本机初始化公开游戏数据并离线生成数值特征（`bootstrap/data_init.py`），不随安装包分发任何游戏原始素材。

## 常用命令

在仓库根目录执行（共享同一 `uv` 工作区）：

```powershell
# 启动新版 WebGL 物理天空桌面端
uv run python -m client.ui.app

# 无窗口执行本地运行环境与 ONNX 模型推理自检
uv run python -m client.ui.app --self-check

# 使用旧版 Tkinter 界面兜底
uv run python -m client.ui.app --legacy-tk

# 运行 client 全部单元测试
uv run pytest client/tests -q

# 在仓库外目录打包 Windows x64 便携压缩包（<= 100 MiB）
uv run python client/installer/build_client.py --out E:\ark\_build\ark_client_dist_out --onnx <policy.onnx> --squad-onnx <squad.onnx> --text-pack <text_sem_pack.npz>
```

## 许可证与声明

采用 **AGPL-3.0**（见 [LICENSE](LICENSE)）。本项目与鹰角网络（Hypergryph）无任何关系，纯属非官方非商业研究项目；运行期不读取游戏内存、不修改客户端文件、不上传玩家名册。
