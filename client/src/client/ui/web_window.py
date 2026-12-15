"""ui.web_window：基于 pywebview + 系统自带 Edge WebView2 的独立无地址栏桌面窗口。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from client.ui.sky_service import SkyService
from client.ui.web_server import WEB_ASSETS_DIR, LocalClientWebServer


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
        import webview

        url = self.server.start()
        try:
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
        finally:
            self.server.stop()
