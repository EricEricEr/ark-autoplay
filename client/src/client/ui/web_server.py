"""ui.web_server：仅绑定 127.0.0.1 的本地安全回环服务，驱动 WebGL 天空桌面 UI。

安全边界：
1. 仅绑定 ``127.0.0.1`` 随机空闲端口，绝不暴露给局域网或公网；
2. 每次启动生成 32 字节一次性 ``X-Ark-Token``（注入根 HTML 与写接口校验），
   防止本机其它网页跨站调用；
3. 严禁导入 ``bridge``、``asst``、``MaaCore``、``torch`` 或 ``pyarrow``；
4. 全部名册、练度评估与配队计算严格纯本地执行，绝不外传玩家名册。
"""

from __future__ import annotations

import importlib
import json
import mimetypes
import secrets
import threading
from collections.abc import Callable, Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from client.risk_notice import RISK_NOTICE_TEXT, RISK_NOTICE_VERSION
from client.scheduler import _resolve_default_bundled_onnx
from client.ui.sky_service import SKY_WEATHER_PRIVACY_NOTICE, SkyService

WEB_ASSETS_DIR = Path(__file__).resolve().parent / "web"

_STATIC_MIME_MAP = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


def _safe_error_payload(exc: Exception) -> dict[str, Any]:
    return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _serialize_advice_report(rep: Any) -> dict[str, Any]:
    if hasattr(rep, "to_dict"):
        return dict(rep.to_dict())
    return {
        "stage_id": getattr(rep, "stage_id", ""),
        "stage_code": getattr(rep, "stage_code", ""),
        "can_clear_now": bool(getattr(rep, "can_clear_now", False)),
        "confirmed_impossible": bool(getattr(rep, "confirmed_impossible", False)),
        "current_best_prob": float(getattr(rep, "current_best_prob", 0.0)),
        "suggestions": [
            s.to_dict() if hasattr(s, "to_dict") else dict(s.__dict__)
            for s in (getattr(rep, "suggestions", None) or ())
        ],
        "community_evidence": list(getattr(rep, "community_evidence", None) or ()),
    }


def _serialize_squad_recommendation(rec: Any, stage_code: str) -> dict[str, Any]:
    members = []
    for m in getattr(rec, "selected_members", ()) or ():
        members.append(
            {
                "char_id": getattr(m, "char_id", ""),
                "name": getattr(m, "name", ""),
                "skill_index": int(getattr(m, "skill_index", 0)),
                "skill_level": int(getattr(m, "skill_level", 7)),
                "module_id": str(getattr(m, "module_id", "") or ""),
                "module_stage": int(getattr(m, "module_stage", 0) or 0),
                "is_support": bool(getattr(m, "is_support", False)),
                "role_score": round(float(getattr(m, "role_score", 0.0)), 4),
                "predicted_compatibility": round(
                    float(getattr(m, "predicted_compatibility", 0.0)), 4
                ),
            }
        )
    return {
        "stage_code": stage_code,
        "stage_id": str(getattr(rec, "stage_id", stage_code)),
        "members": members,
        "member_count": len(members),
        "predicted_tolerance_score": round(
            float(getattr(rec, "predicted_tolerance_score", 0.0)), 4
        ),
        "diversity_coverage": {
            str(k): round(float(v), 4)
            for k, v in (getattr(rec, "diversity_coverage", None) or {}).items()
        },
        "stopped_by_model": bool(getattr(rec, "stopped_by_model", False)),
    }


class LocalClientWebServer:
    """运行在后台守护线程中的本地 127.0.0.1 HTTP API 与静态资源服务器。"""

    def __init__(
        self,
        controller: Any,
        *,
        sky_service: SkyService | None = None,
        assets_dir: Path | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        file_picker_fn: Callable[[str, str], list[str] | str | None] | None = None,
        stage45_sync_fn: Callable[..., Any] | None = None,
    ) -> None:
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError(f"安全限制：本地 UI 服务仅允许绑定回环地址，收到 {host!r}")
        self.controller = controller
        self.sky_service = sky_service or SkyService()
        self.assets_dir = Path(assets_dir) if assets_dir is not None else WEB_ASSETS_DIR
        self.token = secrets.token_urlsafe(32)
        self._file_picker_fn = file_picker_fn
        self._stage45_sync_fn = stage45_sync_fn
        self._last_sync_info: dict[str, Any] | None = None
        self._last_self_check: dict[str, Any] | None = None
        self._server = ThreadingHTTPServer((host, int(port)), self._make_handler())
        self._server.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def host(self) -> str:
        return str(self._server.server_address[0])

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def set_file_picker(
        self, fn: Callable[[str, str], list[str] | str | None] | None
    ) -> None:
        self._file_picker_fn = fn

    def start(self) -> str:
        if self._thread is not None and self._thread.is_alive():
            return self.url
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="ark-client-web-server",
            daemon=True,
        )
        self._thread.start()
        return self.url

    def stop(self) -> None:
        try:
            self._server.shutdown()
        finally:
            self._server.server_close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _build_full_state(self) -> dict[str, Any]:
        ctrl = self.controller
        zero_status = ctrl.refresh_zero_maacore_status()
        cfg = ctrl.battle_config
        default_onnx = cfg.onnx_path or str(_resolve_default_bundled_onnx() or "")
        roster = ctrl.stage45.roster
        roster_count = 0
        if isinstance(roster, Mapping):
            own = roster.get("own_opers")
            roster_count = len(own) if isinstance(own, list) else len(roster)

        from client.ui.app import _resolve_default_bundled_squad_onnx

        default_squad_onnx = (
            str(ctrl.squad_onnx_path)
            if ctrl.squad_onnx_path
            else str(_resolve_default_bundled_squad_onnx() or "")
        )
        return {
            "ok": True,
            "risk_accepted": ctrl.is_risk_accepted(),
            "risk_notice_version": RISK_NOTICE_VERSION,
            "risk_notice_text": RISK_NOTICE_TEXT,
            "sky_privacy_notice": SKY_WEATHER_PRIVACY_NOTICE,
            "zero_maacore": zero_status,
            "data_dir": str(ctrl.data_dir),
            "bootstrap_ready": ctrl.bootstrap_result is not None
            or (ctrl.data_dir / "raw" / "character_table.json").is_file(),
            "bootstrap_stats": (
                dict(ctrl.bootstrap_result.stats) if ctrl.bootstrap_result is not None else {}
            ),
            "battle": {
                "running": bool(ctrl.battle_running),
                "last_error": ctrl.last_battle_error,
                "stage_code": cfg.stage_code,
                "onnx_path": default_onnx,
                "mumu_instance": int(cfg.mumu_instance),
                "adb_addr": cfg.adb_addr,
                "enable_speedup": bool(cfg.enable_speedup),
                "enable_adaptive_gate": bool(cfg.enable_adaptive_gate),
                "enable_action_cooldown": bool(cfg.enable_action_cooldown),
                "enable_episodic_memory": bool(cfg.enable_episodic_memory),
                "ticks_count": len(ctrl.last_battle_ticks),
            },
            "stage45": {
                "loaded": bool(
                    ctrl.stage45.pack_reader is not None and ctrl.stage45.advisor is not None
                ),
                "pack_dir": str(ctrl.stage45.pack_dir) if ctrl.stage45.pack_dir else "",
                "model_dir": str(ctrl.stage45.model_dir) if ctrl.stage45.model_dir else "",
                "roster_loaded": roster is not None,
                "roster_count": roster_count,
                "last_sync": self._last_sync_info,
                "last_advice": (
                    _serialize_advice_report(ctrl.stage45.last_advice)
                    if ctrl.stage45.last_advice is not None
                    else None
                ),
            },
            "squad": {
                "squad_onnx_path": default_squad_onnx,
                "loaded": ctrl.squad_runner is not None,
                "last_recommendation": (
                    _serialize_squad_recommendation(
                        ctrl.last_squad_recommendation, cfg.stage_code
                    )
                    if ctrl.last_squad_recommendation is not None
                    else None
                ),
            },
            "self_check": self._last_self_check,
            "sky": self.sky_service.get_render_state(),
            "has_native_picker": self._file_picker_fn is not None,
            "logs": list(ctrl.logs[-120:]),
        }

    def _handle_api_post(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        ctrl = self.controller
        try:
            if path == "/api/risk/accept":
                rec = ctrl.accept_risk_notice(method="webview_modal_checkbox")
                return 200, {
                    "ok": True,
                    "version": rec.version,
                    "accepted_at": rec.accepted_at,
                }

            if path == "/api/sky/prefs":
                self.sky_service.update_prefs(body)
                return 200, {"ok": True, "sky": self.sky_service.get_render_state()}

            if path == "/api/data/init":
                data_dir_raw = str(body.get("data_dir") or "").strip()
                local_src_raw = str(body.get("local_source_dir") or "").strip()
                remote_url_raw = str(body.get("remote_base_url") or "").strip()
                res = ctrl.initialize_data(
                    data_dir=Path(data_dir_raw) if data_dir_raw else None,
                    local_source_dir=Path(local_src_raw) if local_src_raw else None,
                    remote_base_urls={"__base__": remote_url_raw} if remote_url_raw else None,
                    use_cache=bool(body.get("use_cache", True)),
                )
                return 200, {
                    "ok": True,
                    "data_dir": str(res.data_dir),
                    "cache_hit": bool(res.cache_hit),
                    "stats": dict(res.stats),
                }

            if path == "/api/battle/start":
                from client.ui.app import BattleSessionConfig

                cfg = BattleSessionConfig(
                    stage_code=str(body.get("stage_code") or "0-1").strip() or "0-1",
                    onnx_path=str(body.get("onnx_path") or "").strip(),
                    mumu_instance=int(body.get("mumu_instance", 0) or 0),
                    adb_addr=str(body.get("adb_addr") or "127.0.0.1:16416").strip(),
                    enable_speedup=bool(body.get("enable_speedup", True)),
                    enable_adaptive_gate=bool(body.get("enable_adaptive_gate", True)),
                    enable_action_cooldown=bool(body.get("enable_action_cooldown", True)),
                    enable_episodic_memory=bool(body.get("enable_episodic_memory", True)),
                )
                ctrl.start_battle(cfg, background=True)
                return 200, {"ok": True, "running": True}

            if path == "/api/battle/stop":
                ctrl.stop_battle()
                return 200, {"ok": True, "running": bool(ctrl.battle_running)}

            if path == "/api/stage45/sync":
                ctrl.require_risk_accepted()
                sync_fn = self._stage45_sync_fn
                if sync_fn is None:
                    s45_mod = importlib.import_module("ark_core.stage45")
                    sync_fn = getattr(s45_mod, "sync_stage45_bundle")
                custom_raw = str(body.get("custom_mirror_url") or "").strip()
                custom_mirrors = [custom_raw] if custom_raw else []
                cache_raw = str(body.get("cache_dir") or "").strip()
                res = sync_fn(
                    cache_dir=Path(cache_raw) if cache_raw else None,
                    mirrors=custom_mirrors,
                    include_public_defaults=bool(body.get("include_public_defaults", True)),
                    force_download=bool(body.get("force_download", False)),
                    allow_offline_cache=True,
                )
                bdir = Path(res.bundle_dir)
                ctrl.stage45.pack_reader = None
                ctrl.stage45.estimator = None
                ctrl.stage45.advisor = None
                ctrl.load_stage45_resources(
                    bdir / res.manifest.reference_pack_subdir,
                    model_dir=bdir / res.manifest.model_subdir,
                )
                self._last_sync_info = {
                    "status": res.status,
                    "bundle_version": res.bundle_version,
                    "mirror_used": res.mirror_used,
                    "bundle_dir": str(bdir),
                    "mirror_errors": list(res.mirror_errors),
                }
                ctrl.append_log(
                    f"阶段 4.5 远端同步完成: status={res.status}, version={res.bundle_version}, "
                    f"mirror={res.mirror_used}"
                )
                return 200, {"ok": True, "sync": self._last_sync_info}

            if path == "/api/stage45/load":
                pack_raw = str(body.get("pack_dir") or "").strip()
                model_raw = str(body.get("model_dir") or "").strip()
                if not pack_raw:
                    raise ValueError("请提供阶段 4.5 参考包或资产包目录")
                p_path = Path(pack_raw)
                # 兼容传入整包根目录（含 bundle_manifest.json / reference_pack / pass_rate_model）
                if (p_path / "reference_pack").is_dir():
                    m_path = (
                        Path(model_raw)
                        if model_raw
                        else (
                            p_path / "pass_rate_model"
                            if (p_path / "pass_rate_model").is_dir()
                            else None
                        )
                    )
                    p_path = p_path / "reference_pack"
                else:
                    m_path = Path(model_raw) if model_raw else None
                ctrl.stage45.pack_reader = None
                ctrl.stage45.estimator = None
                ctrl.stage45.advisor = None
                info = ctrl.load_stage45_resources(p_path, model_dir=m_path)
                return 200, {"ok": True, "loaded": info}

            if path == "/api/stage45/roster/import":
                r_path = str(body.get("json_path") or "").strip()
                if not r_path:
                    raise ValueError("请提供本地名册 JSON 路径")
                raw = ctrl.import_roster_json(r_path)
                own = raw.get("own_opers") if isinstance(raw, Mapping) else None
                cnt = len(own) if isinstance(own, list) else len(raw)
                return 200, {"ok": True, "roster_count": cnt}

            if path == "/api/stage45/roster/ocr":
                raw_paths = body.get("image_paths") or []
                if not isinstance(raw_paths, list) or not raw_paths:
                    raise ValueError("请提供至少一张名册截图路径")
                res = ctrl.recognize_roster_screenshots([Path(str(p)) for p in raw_paths])
                return 200, {
                    "ok": True,
                    "roster_count": len(res.get("own_opers") or ()),
                    "unresolved_count": len(res.get("unresolved") or ()),
                }

            if path == "/api/stage45/advise":
                stage_code = str(body.get("stage_code") or "").strip()
                if not stage_code:
                    raise ValueError("请输入要评估的关卡代号（如 2-3 或 5-6）")
                allow_sup = int(body.get("allow_support", 1))
                obs_fail = bool(body.get("observed_failure", False))
                active_raw = body.get("active_squad")
                active_list: list[str] | None = None
                if isinstance(active_raw, str) and active_raw.strip():
                    active_list = [
                        x.strip()
                        for x in active_raw.replace("，", ",").split(",")
                        if x.strip()
                    ]
                elif isinstance(active_raw, list):
                    active_list = [str(x).strip() for x in active_raw if str(x).strip()]

                ctrl.require_risk_accepted()
                if ctrl.stage45.pack_reader is None or ctrl.stage45.advisor is None:
                    raise RuntimeError("请先一键同步或加载阶段 4.5 资产包")
                if ctrl.stage45.roster is None:
                    raise RuntimeError("请先导入本地名册 JSON 或截图识别名册")
                stage_pack = ctrl.stage45.pack_reader.get_stage(stage_code)
                if stage_pack is None:
                    raise KeyError(f"参考包中未找到关卡: {stage_code}")
                advise_kwargs: dict[str, Any] = {
                    "target_prob": float(body.get("target_prob", 0.70)),
                    "allow_support": allow_sup,
                    "max_suggestions": int(body.get("max_suggestions", 5)),
                    "observed_failure": obs_fail,
                }
                if active_list:
                    advise_kwargs["active_squad"] = active_list
                rep = ctrl.stage45.advisor.advise(
                    stage_pack,
                    ctrl.stage45.roster,
                    **advise_kwargs,
                )
                ctrl.stage45.last_advice = rep
                ctrl.append_log(
                    f"阶段 4.5 评估 [{stage_code}]: prob={rep.current_best_prob:.2%}, "
                    f"impossible={getattr(rep, 'confirmed_impossible', False)}, "
                    f"suggestions={len(rep.suggestions)}"
                )
                return 200, {"ok": True, "report": _serialize_advice_report(rep)}

            if path == "/api/squad/recommend":
                stage_code = str(body.get("stage_code") or "0-1").strip() or "0-1"
                sq_onnx = str(body.get("squad_onnx_path") or "").strip() or None
                min_slots = max(1, min(12, int(body.get("min_slots", 11) or 11)))
                rec = ctrl.recommend_squad(
                    stage_code,
                    squad_onnx_path=sq_onnx,
                    min_slots=min_slots,
                    max_slots=12,
                )
                return 200, {
                    "ok": True,
                    "recommendation": _serialize_squad_recommendation(rec, stage_code),
                }

            if path == "/api/self-check":
                from client.ui.app import run_self_check

                onnx_raw = str(body.get("onnx_path") or "").strip()
                sq_raw = str(body.get("squad_onnx_path") or "").strip()
                rep = run_self_check(
                    onnx_path=Path(onnx_raw) if onnx_raw else None,
                    squad_onnx_path=Path(sq_raw) if sq_raw else None,
                    data_dir=ctrl.data_dir,
                    strict_heavy=False,
                )
                self._last_self_check = rep
                ctrl.append_log(
                    f"零 MAA 自检通过: onnx={rep['onnx_loaded']}, "
                    f"latency={rep['sample_latency_ms']}ms"
                )
                return 200, {"ok": True, "report": rep}

            if path == "/api/dialog/pick":
                if self._file_picker_fn is None:
                    return 400, {"ok": False, "error": "当前无原生窗口对话框，请直接输入路径"}
                kind = str(body.get("kind") or "file")
                title = str(body.get("title") or "选择路径")
                picked = self._file_picker_fn(kind, title)
                return 200, {"ok": True, "picked": picked}

            return 404, {"ok": False, "error": f"未知接口: {path}"}
        except Exception as exc:
            return 400, _safe_error_payload(exc)

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_bytes(
                self, status: int, data: bytes, content_type: str
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)

            def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send_bytes(status, raw, "application/json; charset=utf-8")

            def _check_token(self) -> bool:
                return self.headers.get("X-Ark-Token", "") == outer.token

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path

                if path == "/api/state":
                    if not self._check_token():
                        self._send_json(
                            HTTPStatus.FORBIDDEN, {"ok": False, "error": "invalid token"}
                        )
                        return
                    self._send_json(HTTPStatus.OK, outer._build_full_state())
                    return

                if path == "/api/sky/state":
                    if not self._check_token():
                        self._send_json(
                            HTTPStatus.FORBIDDEN, {"ok": False, "error": "invalid token"}
                        )
                        return
                    qs = parse_qs(parsed.query)
                    minute_val: int | None = None
                    if "minute" in qs and qs["minute"]:
                        try:
                            minute_val = int(qs["minute"][0])
                        except ValueError:
                            minute_val = None
                    w_ov = qs["weather"][0] if ("weather" in qs and qs["weather"]) else None
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "ok": True,
                            "sky": outer.sky_service.get_render_state(
                                minute_override=minute_val,
                                weather_override=w_ov,
                            ),
                        },
                    )
                    return

                # 静态资源服务（仅允许 assets_dir 内部文件）
                if path in ("/", "/index.html"):
                    idx = outer.assets_dir / "index.html"
                    if not idx.is_file():
                        self._send_bytes(404, b"missing index.html", "text/plain; charset=utf-8")
                        return
                    html = idx.read_text(encoding="utf-8").replace(
                        "__ARK_SESSION_TOKEN__", outer.token
                    )
                    self._send_bytes(200, html.encode("utf-8"), "text/html; charset=utf-8")
                    return

                rel = path.lstrip("/")
                if ".." in rel or rel.startswith("/") or ":" in rel:
                    self._send_bytes(403, b"forbidden", "text/plain; charset=utf-8")
                    return
                root = outer.assets_dir.resolve()
                target = (root / rel).resolve()
                try:
                    target.relative_to(root)
                except ValueError:
                    self._send_bytes(403, b"forbidden", "text/plain; charset=utf-8")
                    return
                if not target.is_file():
                    self._send_bytes(404, b"not found", "text/plain; charset=utf-8")
                    return
                ctype = (
                    _STATIC_MIME_MAP.get(target.suffix.lower())
                    or mimetypes.guess_type(str(target))[0]
                    or "application/octet-stream"
                )
                self._send_bytes(200, target.read_bytes(), ctype)

            def do_POST(self) -> None:  # noqa: N802
                if not self._check_token():
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "invalid token"})
                    return
                parsed = urlparse(self.path)
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(max(0, min(length, 2 * 1024 * 1024)))
                try:
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                    if not isinstance(body, dict):
                        body = {}
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid json"})
                    return
                status, resp = outer._handle_api_post(parsed.path, body)
                self._send_json(status, resp)

        return _Handler
