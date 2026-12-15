"""ui.web_window：基于 pywebview + 系统自带 Edge WebView2 的独立无地址栏桌面窗口。"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from typing import Any

from client.ui.sky_service import SkyService
from client.ui.web_server import WEB_ASSETS_DIR, LocalClientWebServer


def clear_bundled_dll_motw(root_dir: Path | None = None) -> int:
    """在 Windows 下静默清除随包 .NET / WebView2 DLL 的互联网下载标记（Zone.Identifier）。

    从浏览器下载 zip 并通过资源管理器解压后，Windows 会为解压文件附加
    ``:Zone.Identifier`` NTFS 备用数据流，导致 .NET Framework 默认拒绝加载
    ``Python.Runtime.dll`` 与 ``Microsoft.Web.WebView2.*.dll``。
    配合随包 ``ArkClient.exe.config`` 的 ``loadFromRemoteSources`` 形成双重防护。
    """
    if os.name != "nt":
        return 0
    base = root_dir
    if base is None:
        meipass = getattr(sys, "_MEIPASS", None)
        if not meipass:
            return 0
        base = Path(meipass)
    if not base.is_dir():
        return 0

    cleared = 0
    for sub in ("pythonnet", "clr_loader", "webview"):
        target_dir = base / sub
        if not target_dir.is_dir():
            continue
        for dll in target_dir.rglob("*.dll"):
            ads_path = f"{dll}:Zone.Identifier"
            try:
                if os.path.exists(ads_path):
                    os.remove(ads_path)
                    cleared += 1
            except OSError:
                continue
    return cleared


def resolve_web_assets_dir() -> Path:
    """定位 WebGL 前端静态资源目录（兼容源码运行与 PyInstaller 冻结打包）。"""
    if WEB_ASSETS_DIR.is_dir():
        return WEB_ASSETS_DIR
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "client" / "ui" / "web"
        if cand.is_dir():
            return cand
    return WEB_ASSETS_DIR


class ArkWebClientWindow:
    """Arknights Autoplay 新一代实时物理天空 + 毛玻璃原生桌面窗口。"""

    def __init__(
        self,
        controller: Any,
        *,
        sky_service: SkyService | None = None,
        title: str = "Arknights Autoplay · 自主作战战术终端",
        width: int = 1180,
        height: int = 760,
    ) -> None:
        self.controller = controller
        self.sky_service = sky_service or SkyService()
        self.title = title
        self.width = int(width)
        self.height = int(height)
        self.server = LocalClientWebServer(
            controller,
            sky_service=self.sky_service,
            assets_dir=resolve_web_assets_dir(),
        )
        self._window: Any = None

    def _pick_path(self, kind: str, title: str) -> list[str] | str | None:
        import webview

        if self._window is None:
            return None
        file_dialog = getattr(webview, "FileDialog", None)
        if kind == "folder":
            dlg_type = (
                file_dialog.FOLDER
                if file_dialog is not None
                else getattr(webview, "FOLDER_DIALOG")
            )
        else:
            dlg_type = (
                file_dialog.OPEN
                if file_dialog is not None
                else getattr(webview, "OPEN_DIALOG")
            )
        picked = self._window.create_file_dialog(dlg_type, allow_multiple=False)
        if not picked:
            return None
        if isinstance(picked, (list, tuple)):
            return [str(p) for p in picked]
        return str(picked)

    def run(self, *, debug: bool = False) -> None:
        clear_bundled_dll_motw()
        url = self.server.start()
        try:
            try:
                import webview

                self._window = webview.create_window(
                    self.title,
                    url=url,
                    width=self.width,
                    height=self.height,
                    min_size=(940, 620),
                    background_color="#161d31",
                )
                self.server.set_file_picker(self._pick_path)
                gui_backend = "edgechromium" if sys.platform == "win32" else None
                webview.start(gui=gui_backend, debug=debug)
            except Exception as exc:
                # 若极少数精简版 Windows 缺失 WebView2/.NET 运行时，回退兼容界面防崩溃弹窗
                with contextlib.suppress(Exception):
                    self.controller.append_log(
                        f"WebView2 窗口启动受限，已自动回退兼容界面: {type(exc).__name__}: {exc}"
                    )
                self.server.stop()
                from client.ui.app import ArkClientWindow

                ArkClientWindow(self.controller).run()
        finally:
            self.server.stop()
