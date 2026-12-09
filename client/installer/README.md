# installer/ —— 玩家端桌面打包方案与分发说明

## 1. 打包目标与硬约束

- **分发压缩包体积硬门槛：`ArkClient-Windows-x64.zip <= 100 MiB`（含 ONNX 模型）**。
- **目标平台**：Windows 10/11 x64，普通 4 核 CPU / 核显或无独显 PC 即可本地运行，仅支持 **MuMu 模拟器**（ADB / `nemu_ipc` 通道）。
- **零 MAA / 零 `bridge` / 零内存读取**：
  - 成品运行时禁止导入 `bridge`（AGPL-3.0 隔离）、`asst`、`maacore`、`MaaCore`；
  - 进程动态库自检必须确认零 `MaaCore.dll`（`client.runtime.zero_maa.assert_zero_maacore_loaded()`）。

## 2. 工具链选型：PyInstaller (`--onedir --windowed --noupx`)

采用 **PyInstaller `--onedir --windowed --noupx`**（与同仓采集端验证的稳定方案一致）：

1. **为什么不用 `--onefile`**：`--onefile` 每次启动都会向 `%TEMP%`（通常位于 C 盘）解压约百兆临时运行文件，启动慢、容易残留临时目录，且违背避免 C 盘空间膨胀的原则；`--onedir` 解压一次即原地运行。
2. **为什么不用 UPX（`--noupx`）**：UPX 压缩极易触发 Windows Defender 及各类杀毒软件高误报率。
3. **CLI 与桌面双模式**：通过 `client_entry.py` 暴露 `ArkClient.exe`，支持直接启动 Tkinter 桌面界面，也支持 `--self-check` 无窗口输出 JSON 自检回执（便于隔离目录自动验收）。

## 3. 体积预算拆分（总计 `<= 100 MiB`）

| 组成部分 | 预估压缩后体积 | 说明 |
|---|---:|---|
| Python 3.12 + Tkinter (Tcl/Tk 8.6) | ~18 MiB | 标准库与桌面 GUI 运行时 |
| ONNX Runtime CPU (`onnxruntime`) | ~14 MiB | 本地 CPU 推理引擎 |
| NumPy + Pillow + PyYAML + Pydantic | ~16 MiB | 纯视觉感知、坐标换算与本地特征生成 |
| `ark-client` + `ark-core` 轻量子集 | ~1 MiB | 仅打包 `perception` / `stage45` / `protocol` / `export` |
| `retrain_v10_4_fp32.onnx` 模型权重 | ~26 MiB | 28.1 MiB FP32 ONNX 压缩后体积 |
| 许可证文本与清单 | <1 MiB | `LICENSE.txt`、`THIRD_PARTY_LICENSES/` |
| **合计（zip 包）** | **~75 MiB** | 远低于 `100 MiB` 红线（余量 >20 MiB） |

## 4. 强制剔除依赖清单（`--exclude-module`）

构建脚本 `build_client.py` 强制剔除以下重型训练依赖、开发工具与隔离模块（仅 `pyarrow` 一项即占 `85.08 MiB`）：

- **重型数据/训练库**：`pyarrow`、`torch`、`torchvision`、`torchaudio`、`polars`、`pandas`、`scipy`、`matplotlib`、`ultralytics`、`sympy`、`triton`、`cv2`
- **隔离/禁止运行期模块**：`bridge`、`asst`、`maacore`、`MaaCore`、`ark_core.datapipe`
- **开发/测试/非必要 GUI 库**：`pytest`、`ruff`、`pyright`、`IPython`、`jupyter`、`PyQt5`、`PyQt6`、`PySide2`、`PySide6`、`wx`

## 5. 合规与构建安全边界

- **严禁污染仓库工作树**：默认输出目录必须为仓库外路径（如 `E:\ark\_build\ark_client_dist`），脚本会主动拦截落在 Git 仓库树内的 `--out` 参数；
- **严禁打包敏感/游戏素材**：不打包账号凭据、个人路径、对局轨迹或游戏解包素材；公开游戏数据与轻量特征索引由 `client.bootstrap.data_init` 在玩家首次运行时在本机拉取/生成；
- **构建后自动门禁**：
  1. 校验无 `MaaCore.dll`、`pyarrow`、`torch`、`bridge`；
  2. 扫描构建产物中个人用户目录字面量，命中即中止；
  3. 生成 `build_report.json`（含全量文件 SHA-256 与总字节数）并校验 `ArkClient-Windows-x64.zip <= 100 MiB`；
  4. 隔离目录执行 `ArkClient.exe --self-check` 验证 exit 0 与 `zero_maacore_verified: true`。

## 6. 本地构建命令示例（PowerShell 5.1）

```powershell
$env:TEMP = 'E:\ark\_tmp'
$env:TMP  = 'E:\ark\_tmp'
Set-Location 'E:\dev\ark-autoplay-unified'
.venv\Scripts\python.exe client\installer\build_client.py `
    --out E:\ark\_build\ark_client_dist `
    --onnx "<path-to-retrain_v10_4_fp32.onnx>"
```
