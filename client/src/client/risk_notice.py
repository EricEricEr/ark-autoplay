"""首次启动风险告知模块（不可跳过）。

职责：
    - 首次启动客户端时，必须展示不可跳过的风险告知
      （内容含：使用本工具存在账号风险、后果由使用者自负；本项目为非官方开源项目，与鹰角网络无关；
      仅支持 MuMu 模拟器 ADB/IPC 通道）；
    - 用户完整阅读并主动确认后方可继续使用；
    - 展示记录与确认记录落盘保存（告知版本号 + 时间戳 + 确认方式 + 文案 SHA-256），供审计与排查。
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

RISK_NOTICE_VERSION = "1.0.0"

RISK_NOTICE_TEXT = (
    "【重要风险告知与免责声明（请完整阅读后确认）】\n\n"
    "1. 账号风险自负：使用本自动化辅助工具存在游戏账号风险（包括但不限于封禁、限制登录"
    "或其他处罚），由此产生的一切后果由使用者本人承担。\n"
    "2. 非官方开源声明：本项目为非官方独立开源项目（AGPL-3.0），与《明日方舟》及上海鹰角"
    "网络科技有限公司无任何关联、授权或背书关系。\n"
    "3. 唯一支持通道：本客户端仅支持在 Windows 10/11 x64 上通过 MuMu 模拟器的 ADB / "
    "nemu_ipc 通道与模拟输入运行，不支持官方 PC 客户端、其他模拟器或手机真机。\n"
    "4. 本地运行与数据边界：本程序仅使用屏幕截图识别与模拟触控，不读取或修改游戏进程内存，"
    "不分发游戏素材；首次运行所需公开游戏数据特征仅在本地生成。"
)


class RiskNoticeNotAcceptedError(RuntimeError):
    """尚未阅读并确认风险告知时拒绝启动或继续操作。"""


@dataclass(frozen=True)
class RiskNoticeRecord:
    """落盘的风险告知确认记录。"""

    version: str
    accepted_at: str
    method: str
    text_sha256: str


def compute_risk_notice_sha256(text: str = RISK_NOTICE_TEXT) -> str:
    """计算风险告知正文文本的 SHA-256 十六进制摘要。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def default_risk_notice_path() -> Path:
    """返回符合 OS 默认习惯的风险告知确认文件存储路径（Windows 优先 LOCALAPPDATA）。"""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "ArkClient" / "risk_notice_accepted.json"
    return Path.home() / ".config" / "ark_client" / "risk_notice_accepted.json"


class RiskNoticeStore:
    """不可跳过的风险告知确认状态持久化存储。"""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_risk_notice_path()

    def read_record(self) -> RiskNoticeRecord | None:
        """读取已落盘的确认记录；文件缺失或格式损坏时返回 ``None``。"""
        if not self.path.is_file():
            return None
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, dict):
            return None
        version = raw.get("version")
        accepted_at = raw.get("accepted_at")
        method = raw.get("method")
        text_sha256 = raw.get("text_sha256")
        if not all(
            isinstance(v, str) and v.strip()
            for v in (version, accepted_at, method, text_sha256)
        ):
            return None
        return RiskNoticeRecord(
            version=str(version),
            accepted_at=str(accepted_at),
            method=str(method),
            text_sha256=str(text_sha256),
        )

    def is_accepted(self, version: str = RISK_NOTICE_VERSION) -> bool:
        """判断当前指定版本且文案哈希一致的风险告知是否已被用户确认。"""
        rec = self.read_record()
        if rec is None:
            return False
        return rec.version == version and rec.text_sha256 == compute_risk_notice_sha256()

    def accept(
        self,
        method: str,
        *,
        version: str = RISK_NOTICE_VERSION,
        accepted_at: str | None = None,
    ) -> RiskNoticeRecord:
        """记录用户主动确认行为并原子写入磁盘。"""
        clean_method = method.strip()
        if not clean_method:
            raise ValueError("确认方式 method 不能为空")
        ts = accepted_at or datetime.now(UTC).isoformat()
        record = RiskNoticeRecord(
            version=version,
            accepted_at=ts,
            method=clean_method,
            text_sha256=compute_risk_notice_sha256(),
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(asdict(record), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(self.path)
        return record

    def require_accepted(self, version: str = RISK_NOTICE_VERSION) -> RiskNoticeRecord:
        """断言风险告知已确认，否则抛出 ``RiskNoticeNotAcceptedError``。"""
        rec = self.read_record()
        if rec is None or rec.version != version or rec.text_sha256 != compute_risk_notice_sha256():
            raise RiskNoticeNotAcceptedError(
                f"必须先阅读并确认风险告知（version={version}）后才能继续使用客户端"
            )
        return rec


__all__ = [
    "RISK_NOTICE_TEXT",
    "RISK_NOTICE_VERSION",
    "RiskNoticeNotAcceptedError",
    "RiskNoticeRecord",
    "RiskNoticeStore",
    "compute_risk_notice_sha256",
    "default_risk_notice_path",
]
