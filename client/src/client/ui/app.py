"""ui.app：客户端控制器（无头可测状态机）、Tkinter 桌面窗口与 ``--self-check`` CLI 入口。

铁律：
1. 严禁导入 ``bridge``、``asst``、``MaaCore``、``pyarrow`` 或 ``ark_core.datapipe``；
2. 首次启动必须展示不可跳过的风险告知（未确认前禁止启动作战调度）；
3. 阶段 4.5 模块（``ark_core.stage45`` 与 ``ark_core.perception.roster_visual``）采用优雅延迟导入
   与可注入接口，支持独立开发联调与单测。
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ark_core.perception.hud import HudRecognizer

from client.bootstrap.data_init import (
    BootstrapConfig,
    BootstrapResult,
    default_client_data_dir,
    initialize_public_game_data,
)
from client.capture.adb import AdbCaptureBackend
from client.capture.base import CaptureBackend
from client.capture.chain import FallbackCaptureChain
from client.capture.nemu_ipc import NemuCaptureBackend, NemuIpcClient, find_mumu_ipc_dll
from client.input.adb_touch import AdbTouchBackend
from client.input.base import InputError, TouchBackend
from client.input.chain import FallbackTouchChain
from client.input.controller import ArknightsTouchController, CoordinateMapper
from client.input.nemu_touch import NemuTouchBackend
from client.perception_encoder import FrameToV11ContextEncoder
from client.risk_notice import (
    RISK_NOTICE_TEXT,
    RISK_NOTICE_VERSION,
    RiskNoticeNotAcceptedError,
    RiskNoticeRecord,
    RiskNoticeStore,
)
from client.runtime.onnx_policy import OnnxUnifiedPolicyRunner
from client.runtime.zero_maa import assert_zero_maacore_loaded
from client.scheduler import (
    SchedulerConfig,
    TacticalScheduler,
    TickExecutionResult,
    _resolve_default_bundled_onnx,
)

_BUNDLED_SQUAD_CANDIDATES: tuple[str, ...] = (
    "squad_builder_int8.onnx",
    "squad_builder_fp32.onnx",
)
_BUNDLED_TEXT_PACK_NAME = "text_sem_pack.npz"


def _resolve_default_bundled_squad_onnx(base_dir: Path | None = None) -> Path | None:
    """探测随包分发的 SquadBuilder 配队器 ONNX 模型（INT8 优先）。"""
    roots: list[Path] = []
    if base_dir is not None:
        roots.append(Path(base_dir))
    elif getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).resolve().parent)

    candidates: list[Path] = []
    for root in roots:
        for fn in _BUNDLED_SQUAD_CANDIDATES:
            candidates.append(root / "models" / fn)
            candidates.append(root / "_internal" / "models" / fn)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _resolve_default_bundled_text_pack(
    base_dir: Path | None = None,
    *,
    data_dir: Path | None = None,
) -> Path | None:
    """探测随包分发或已初始化的离线中文文本语义包 ``text_sem_pack.npz``。"""
    roots: list[Path] = []
    if base_dir is not None:
        roots.append(Path(base_dir))
    elif getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).resolve().parent)

    candidates: list[Path] = []
    for root in roots:
        for sub in ("models", "_internal/models", "assets", "_internal/assets"):
            candidates.append(root / sub / _BUNDLED_TEXT_PACK_NAME)
    if data_dir is not None:
        candidates.append(Path(data_dir) / "features" / _BUNDLED_TEXT_PACK_NAME)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


@dataclass
class BattleSessionConfig:
    """主作战面板运行参数。"""

    stage_code: str = "0-1"
    onnx_path: str = ""
    mumu_instance: int = 0
    adb_addr: str = "127.0.0.1:16416"
    adb_path: str = "adb"
    mumu_path: str = ""
    enable_speedup: bool = True
    enable_adaptive_gate: bool = False
    enable_action_cooldown: bool = True
    enable_episodic_memory: bool = True
    max_ticks: int = 10000
    squad: list[str] = field(default_factory=list)


@dataclass
class Stage45State:
    """阶段 4.5 本地助战/练度建议面板状态。"""

    pack_dir: Path | None = None
    model_dir: Path | None = None
    roster: dict[str, Any] | None = None
    pack_reader: Any = None
    estimator: Any = None
    advisor: Any = None
    last_advice: Any = None


class ClientAppController:
    """与界面渲染解耦的客户端应用状态机控制器（支持无头单元测试）。"""

    def __init__(
        self,
        *,
        risk_store: RiskNoticeStore | None = None,
        data_dir: Path | None = None,
        scheduler_runner_fn: Callable[..., None] | None = None,
        capture_factory: Callable[[BattleSessionConfig], CaptureBackend] | None = None,
        touch_factory: Callable[[BattleSessionConfig], TouchBackend] | None = None,
        policy_runner_factory: Callable[[Path], OnnxUnifiedPolicyRunner] | None = None,
        stage45_pack_reader: Any = None,
        stage45_estimator: Any = None,
        stage45_advisor: Any = None,
        roster_visual_fn: Callable[..., dict[str, Any]] | None = None,
        squad_runner_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self.risk_store = risk_store or RiskNoticeStore()
        self.data_dir = Path(data_dir) if data_dir is not None else default_client_data_dir()
        self._scheduler_runner_fn = scheduler_runner_fn
        self._capture_factory = capture_factory
        self._touch_factory = touch_factory
        self._policy_runner_factory = policy_runner_factory
        self._roster_visual_fn = roster_visual_fn
        self._squad_runner_factory = squad_runner_factory
        self.battle_config = BattleSessionConfig()
        self.bootstrap_result: BootstrapResult | None = None
        self.battle_running: bool = False
        self.last_battle_error: str | None = None
        self.last_battle_ticks: list[TickExecutionResult] = []
        self.logs: list[str] = []
        self.zero_maacore_status: dict[str, Any] = assert_zero_maacore_loaded(
            check_bridge=self._should_check_bridge()
        )
        self.stage45 = Stage45State(
            pack_reader=stage45_pack_reader,
            estimator=stage45_estimator,
            advisor=stage45_advisor,
        )
        self.squad_onnx_path: Path | None = None
        self.text_pack_path: Path | None = None
        self.squad_runner: Any = None
        self.last_squad_recommendation: Any = None
        self._unified_builder: Any = None
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._log_listeners: list[Callable[[str], None]] = []

    @staticmethod
    def _should_check_bridge() -> bool:
        # 仅在全仓 pytest 同进程先跑过 bridge/tests 时放行已预载的 bridge；运行期/子进程严格检查
        if "pytest" in sys.modules and "bridge" in sys.modules:
            return False
        return True

    def add_log_listener(self, fn: Callable[[str], None]) -> None:
        self._log_listeners.append(fn)

    def append_log(self, msg: str) -> None:
        line = str(msg)
        self.logs.append(line)
        for listener in self._log_listeners:
            listener(line)

    def refresh_zero_maacore_status(self) -> dict[str, Any]:
        self.zero_maacore_status = assert_zero_maacore_loaded(
            check_bridge=self._should_check_bridge()
        )
        return self.zero_maacore_status

    def is_risk_accepted(self) -> bool:
        return self.risk_store.is_accepted(RISK_NOTICE_VERSION)

    def accept_risk_notice(self, method: str = "ui_checkbox") -> RiskNoticeRecord:
        record = self.risk_store.accept(method, version=RISK_NOTICE_VERSION)
        self.append_log(f"已确认风险告知 (version={record.version}, method={record.method})")
        return record

    def require_risk_accepted(self) -> RiskNoticeRecord:
        return self.risk_store.require_accepted(RISK_NOTICE_VERSION)

    def initialize_data(
        self,
        *,
        data_dir: Path | None = None,
        local_source_dir: Path | None = None,
        remote_base_urls: Mapping[str, str] | None = None,
        use_cache: bool = True,
        progress_cb: Callable[[str, float], None] | None = None,
    ) -> BootstrapResult:
        self.require_risk_accepted()
        target_dir = Path(data_dir) if data_dir is not None else self.data_dir
        cfg = BootstrapConfig(
            data_dir=target_dir,
            local_source_dir=local_source_dir,
            remote_base_urls=dict(remote_base_urls or {}),
            use_cache=use_cache,
        )
        result = initialize_public_game_data(cfg, progress_cb=progress_cb)
        self.data_dir = result.data_dir
        self.bootstrap_result = result
        self._unified_builder = None
        self.append_log(
            f"公开数据初始化完成 (cache_hit={result.cache_hit}, stats={result.stats})"
        )
        return result

    def _build_capture_backend(self, cfg: BattleSessionConfig) -> CaptureBackend:
        if self._capture_factory is not None:
            return self._capture_factory(cfg)
        backends: list[CaptureBackend] = []
        if cfg.mumu_path.strip() and find_mumu_ipc_dll(cfg.mumu_path.strip()) is not None:
            ipc = NemuIpcClient(cfg.mumu_path.strip(), instance_index=cfg.mumu_instance)
            backends.append(NemuCaptureBackend(ipc, target_size=(1280, 720)))
        backends.append(
            AdbCaptureBackend(
                adb_path=cfg.adb_path,
                serial=cfg.adb_addr,
                target_size=(1280, 720),
            )
        )
        return FallbackCaptureChain(backends)  # type: ignore[return-value]

    def _build_touch_backend(self, cfg: BattleSessionConfig) -> TouchBackend:
        if self._touch_factory is not None:
            return self._touch_factory(cfg)
        backends: list[TouchBackend] = []
        if cfg.mumu_path.strip() and find_mumu_ipc_dll(cfg.mumu_path.strip()) is not None:
            ipc = NemuIpcClient(cfg.mumu_path.strip(), instance_index=cfg.mumu_instance)
            backends.append(NemuTouchBackend(ipc))
        backends.append(AdbTouchBackend(adb_path=cfg.adb_path, serial=cfg.adb_addr))
        return FallbackTouchChain(backends)

    def _default_run_battle(
        self,
        cfg: BattleSessionConfig,
        log_fn: Callable[[str], None],
        stop_event: threading.Event,
    ) -> None:
        raw_onnx = cfg.onnx_path.strip()
        onnx_path = Path(raw_onnx) if raw_onnx else _resolve_default_bundled_onnx()
        if onnx_path is None or not onnx_path.is_file():
            raise FileNotFoundError(
                f"未找到可用 ONNX 模型文件（onnx_path={cfg.onnx_path!r}），无法启动战术推理调度。"
            )

        policy_runner = (
            self._policy_runner_factory(onnx_path)
            if self._policy_runner_factory is not None
            else OnnxUnifiedPolicyRunner(
                onnx_path,
                intra_op_num_threads=4,
                inter_op_num_threads=1,
            )
        )
        capture_backend = self._build_capture_backend(cfg)
        touch_backend = self._build_touch_backend(cfg)

        capture_backend.connect()
        try:
            if not touch_backend.is_available():
                raise InputError(f"触控后端不可用: adb_addr={cfg.adb_addr}")

            dev_w, dev_h = 1280, 720
            size_fn = getattr(capture_backend, "get_native_size", None)
            if not callable(size_fn):
                size_fn = getattr(capture_backend, "get_size", None)
            if callable(size_fn):
                size_res = size_fn()
                if (
                    isinstance(size_res, tuple)
                    and len(size_res) == 2
                    and int(size_res[0]) > 0
                    and int(size_res[1]) > 0
                ):
                    dev_w, dev_h = int(size_res[0]), int(size_res[1])

            controller = ArknightsTouchController(
                touch_backend,
                mapper=CoordinateMapper(1280, 720, dev_w, dev_h),
            )
            scheduler = TacticalScheduler(
                capture_backend,
                policy_runner,
                controller,
                config=SchedulerConfig(
                    enable_speedup=cfg.enable_speedup,
                    enable_adaptive_gate=cfg.enable_adaptive_gate,
                    enable_action_cooldown=cfg.enable_action_cooldown,
                    enable_episodic_memory=cfg.enable_episodic_memory,
                    context_mode="auto",
                    stage_code=cfg.stage_code,
                    data_dir=self.data_dir,
                    squad=tuple(cfg.squad),
                ),
            )
            try:
                log_fn(
                    f"调度闭环已就绪: stage={cfg.stage_code}, adb={cfg.adb_addr}, "
                    f"model={onnx_path.name}"
                )
                ticks: list[TickExecutionResult] = []
                limit = max(1, int(cfg.max_ticks))
                while len(ticks) < limit and not stop_event.is_set():
                    res = scheduler.step()
                    ticks.append(res)
                    self.last_battle_ticks = list(ticks)
                    log_fn(
                        f"tick={res.tick_index} state={res.state} action={res.action_taken} "
                        f"latency={res.latency_ms:.1f}ms"
                    )
                    if (
                        not stop_event.is_set()
                        and len(ticks) < limit
                        and scheduler.config.tick_interval_s > 0.0
                    ):
                        stop_event.wait(scheduler.config.tick_interval_s)
            finally:
                scheduler.close()
        finally:
            capture_backend.close()

    def _invoke_custom_runner(
        self,
        fn: Callable[..., None],
        cfg: BattleSessionConfig,
        log_fn: Callable[[str], None],
    ) -> None:
        sig = inspect.signature(fn)
        params = sig.parameters
        if "stop_event" in params:
            fn(cfg, log_fn, stop_event=self._stop_event)
            return
        if "stop_check" in params:
            fn(cfg, log_fn, stop_check=self._stop_event.is_set)
            return
        pos_params = [
            p
            for p in params.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == p.VAR_POSITIONAL for p in params.values())
        if has_varargs or len(pos_params) >= 3:
            fn(cfg, log_fn, self._stop_event)
        else:
            fn(cfg, log_fn)

    def start_battle(
        self,
        config: BattleSessionConfig | None = None,
        *,
        background: bool = False,
    ) -> None:
        self.require_risk_accepted()
        self.refresh_zero_maacore_status()
        if self.battle_running:
            raise RuntimeError("作战调度已在运行中")
        if config is not None:
            self.battle_config = config
        self._stop_event.clear()
        self.last_battle_error = None
        self.last_battle_ticks = []
        self.battle_running = True
        self.append_log(
            f"启动作战任务: stage={self.battle_config.stage_code}, "
            f"mumu={self.battle_config.mumu_instance}, adb={self.battle_config.adb_addr}"
        )

        def _run() -> None:
            try:
                if self._scheduler_runner_fn is not None:
                    self._invoke_custom_runner(
                        self._scheduler_runner_fn, self.battle_config, self.append_log
                    )
                else:
                    self._default_run_battle(
                        self.battle_config, self.append_log, self._stop_event
                    )
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                self.last_battle_error = err_msg
                self.append_log(f"作战任务异常: {err_msg}")
                if not background:
                    raise
            finally:
                self.battle_running = False

        if background:
            self._worker_thread = threading.Thread(target=_run, daemon=True)
            self._worker_thread.start()
        else:
            _run()

    def stop_battle(self) -> None:
        self._stop_event.set()
        self.battle_running = False
        self.append_log("已请求停止当前作战任务")

    def wait_battle(self, timeout: float | None = 5.0) -> bool:
        """等待后台作战线程结束（用于受控退出与测试验证）。"""
        t = self._worker_thread
        if t is None:
            return True
        t.join(timeout=timeout)
        return not t.is_alive()

    def load_stage45_resources(
        self,
        pack_dir: str | Path,
        *,
        model_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """加载阶段 4.5 参考作业包与通关率模型（优雅延迟导入 ``ark_core.stage45``）。"""
        self.require_risk_accepted()
        p_dir = Path(pack_dir)
        m_dir = Path(model_dir) if model_dir is not None else None
        self.stage45.pack_dir = p_dir
        self.stage45.model_dir = m_dir

        need_init = (
            self.stage45.pack_reader is None
            or self.stage45.estimator is None
            or self.stage45.advisor is None
        )
        if need_init:
            try:
                stage45_mod = importlib.import_module("ark_core.stage45")
            except ImportError as exc:
                raise RuntimeError(
                    "当前环境尚未包含 ark_core.stage45 模块，请待核心模块就绪或注入兼容适配器。"
                ) from exc

            if self.stage45.pack_reader is None:
                reader_cls = getattr(stage45_mod, "ReferencePackReader")
                self.stage45.pack_reader = reader_cls.load(p_dir)
            if self.stage45.estimator is None:
                est_cls = getattr(stage45_mod, "PassRateEstimator")
                self.stage45.estimator = (
                    est_cls.load(m_dir)
                    if m_dir is not None
                    else est_cls.heuristic_default()
                )
            if self.stage45.advisor is None:
                adv_cls = getattr(stage45_mod, "StageAdvisor")
                self.stage45.advisor = adv_cls(self.stage45.estimator)

        self.append_log(f"已加载阶段 4.5 参考包: {p_dir}")
        return {"pack_dir": str(p_dir), "model_dir": str(m_dir) if m_dir else None}

    def import_roster_json(self, json_path: str | Path) -> dict[str, Any]:
        """导入标准 ``roster_state/1.0`` 或干员映射 JSON 名册（不上传任何云端服务器）。"""
        self.require_risk_accepted()
        path = Path(json_path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"名册 JSON 顶层必须是对象: {path}")
        self.stage45.roster = raw
        count = len(raw.get("own_opers") or raw)
        self.append_log(f"已导入本地名册 JSON ({count} 条): {path.name}")
        return raw

    def recognize_roster_screenshots(
        self,
        image_paths: Sequence[str | Path],
        *,
        ocr_fn: Callable[[np.ndarray], tuple[str, float]] | None = None,
        ocr_model_dir: Path | None = None,
        known_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """调用纯视觉名册识别器解析多张干员列表/详情截图。"""
        self.require_risk_accepted()
        from PIL import Image

        images = [Image.open(Path(p)).convert("RGB") for p in image_paths]
        fn = self._roster_visual_fn
        if fn is None:
            try:
                rv_mod = importlib.import_module("ark_core.perception.roster_visual")
                fn = getattr(rv_mod, "recognize_roster_from_screenshots")
            except ImportError as exc:
                raise RuntimeError(
                    "当前环境尚未包含 ark_core.perception.roster_visual 模块。"
                ) from exc
        result = fn(
            images,
            ocr_fn=ocr_fn,
            ocr_model_dir=ocr_model_dir,
            known_names=known_names,
        )
        self.stage45.roster = result
        n_ok = len(result.get("own_opers") or ())
        n_unres = len(result.get("unresolved") or ())
        self.append_log(f"截图识别名册完成: 已识别 {n_ok} 名, 未确定 {n_unres} 项")
        return result

    def advise_for_stage(
        self,
        stage_id_or_code: str,
        *,
        target_prob: float = 0.70,
        allow_support: int = 1,
        max_suggestions: int = 5,
        observed_failure: bool = False,
    ) -> Any:
        """基于本机名册与阶段 4.5 参考包估算通关率并生成“一次改一处”练度/获取建议。"""
        self.require_risk_accepted()
        if self.stage45.pack_reader is None or self.stage45.advisor is None:
            raise RuntimeError("请先加载阶段 4.5 参考包与通关率评估器")
        if self.stage45.roster is None:
            raise RuntimeError("请先导入本地名册 JSON 或通过截图识别名册")

        stage_pack = self.stage45.pack_reader.get_stage(stage_id_or_code)
        if stage_pack is None:
            raise KeyError(f"参考包中未找到关卡: {stage_id_or_code}")
        advise_kwargs: dict[str, Any] = {
            "target_prob": float(target_prob),
            "allow_support": int(allow_support),
            "max_suggestions": int(max_suggestions),
        }
        if observed_failure:
            advise_kwargs["observed_failure"] = True
        report = self.stage45.advisor.advise(
            stage_pack,
            self.stage45.roster,
            **advise_kwargs,
        )
        self.stage45.last_advice = report
        self.append_log(
            f"阶段 4.5 评估 [{stage_id_or_code}]: best_prob={report.current_best_prob:.2%}, "
            f"can_clear={report.can_clear_now}, suggestions={len(report.suggestions)}"
        )
        return report

    def load_squad_builder(
        self,
        squad_onnx_path: str | Path | None = None,
        *,
        text_pack_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """加载 M2 ``SquadBuilder v1`` 配队器 ONNX 模型与可选离线文本语义包。"""
        self.require_risk_accepted()
        if squad_onnx_path is not None and str(squad_onnx_path).strip():
            resolved_squad = Path(squad_onnx_path).expanduser().resolve()
        else:
            resolved_squad = _resolve_default_bundled_squad_onnx()
        if resolved_squad is None or not resolved_squad.is_file():
            raise FileNotFoundError(
                f"未找到可用的 SquadBuilder ONNX 模型文件（squad_onnx_path={squad_onnx_path!r}）"
            )

        if self._squad_runner_factory is not None:
            self.squad_runner = self._squad_runner_factory(resolved_squad)
        else:
            squad_mod = importlib.import_module("ark_core.squad")
            runner_cls = getattr(squad_mod, "SquadBuilderRunner")
            self.squad_runner = runner_cls(
                resolved_squad,
                intra_op_num_threads=4,
                inter_op_num_threads=1,
            )

        self.squad_onnx_path = resolved_squad
        if text_pack_path is not None and str(text_pack_path).strip():
            tp = Path(text_pack_path).expanduser().resolve()
            if not tp.is_file():
                raise FileNotFoundError(f"指定的 text_sem_pack.npz 不存在: {tp}")
            self.text_pack_path = tp
        else:
            self.text_pack_path = _resolve_default_bundled_text_pack(data_dir=self.data_dir)
        self._unified_builder = None
        self.append_log(
            f"已加载 SquadBuilder 配队器: {resolved_squad.name}"
            + (f" (text_pack={self.text_pack_path.name})" if self.text_pack_path else "")
        )
        return {
            "loaded": True,
            "squad_onnx_path": str(resolved_squad),
            "text_pack_path": str(self.text_pack_path) if self.text_pack_path else None,
        }

    def _get_or_create_unified_builder(self, *, text_pack_path: Path | None = None) -> Any:
        eff_tp = text_pack_path or self.text_pack_path or _resolve_default_bundled_text_pack(
            data_dir=self.data_dir
        )
        if self._unified_builder is not None and (eff_tp is None or eff_tp == self.text_pack_path):
            return self._unified_builder
        raw_ct = self.data_dir / "raw" / "character_table.json"
        if not raw_ct.is_file():
            raise FileNotFoundError(
                f"未找到已初始化的公开数据 ({raw_ct})，请先执行“初始化公开数据”。"
            )
        feat_mod = importlib.import_module("ark_core.features")
        builder_cls = getattr(feat_mod, "UnifiedFeatureBuilder")
        self._unified_builder = builder_cls.from_client_data_dir(
            self.data_dir,
            text_pack_path=eff_tp if (eff_tp is not None and eff_tp.is_file()) else None,
        )
        if eff_tp is not None and eff_tp.is_file():
            self.text_pack_path = eff_tp
        return self._unified_builder

    @staticmethod
    def _build_default_roster_fallback(builder: Any, *, max_ops: int = 48) -> dict[str, Any]:
        """当用户尚未导入个人名册时，从已初始化公开数据构建均衡常规主力兜底名册。"""
        ref_mod = importlib.import_module("ark_core.stage45.ref_pack")
        op_cls = getattr(ref_mod, "NormalizedRosterOp")
        rarity_order = {
            "TIER_6": 6,
            "TIER_5": 5,
            "TIER_4": 4,
            "TIER_3": 3,
            "TIER_2": 2,
            "TIER_1": 1,
        }

        scored: list[tuple[int, str, dict[str, Any]]] = []
        for cid in getattr(builder, "playable_char_ids", ()):
            cdata = builder.character_table.get(cid)
            if not isinstance(cdata, Mapping):
                continue
            r_raw = str(cdata.get("rarity") or "TIER_3").upper()
            r_val = rarity_order.get(r_raw, 3)
            scored.append((r_val, str(cid), dict(cdata)))

        # 按职业均衡抽样高星常规主力，兼顾推图覆盖与 4 核 CPU 耗时 (<80ms)
        by_prof: dict[str, list[tuple[int, str, dict[str, Any]]]] = {}
        for item in scored:
            prof = str(item[2].get("profession") or "WARRIOR").upper()
            by_prof.setdefault(prof, []).append(item)
        for items in by_prof.values():
            items.sort(key=lambda x: (-x[0], x[1]))

        picked: list[tuple[int, str, dict[str, Any]]] = []
        prof_keys = sorted(by_prof.keys())
        round_idx = 0
        while len(picked) < max_ops:
            added = False
            for pk in prof_keys:
                bucket = by_prof[pk]
                if round_idx < len(bucket):
                    picked.append(bucket[round_idx])
                    added = True
                    if len(picked) >= max_ops:
                        break
            if not added:
                break
            round_idx += 1

        out: dict[str, Any] = {}
        for _, cid, cdata in picked:
            phases = [ph for ph in (cdata.get("phases") or ()) if isinstance(ph, Mapping)]
            max_el = max(0, len(phases) - 1)
            max_lvl = 1
            if phases:
                kfs = phases[max_el].get("attributesKeyFrames") or ()
                if kfs and isinstance(kfs[-1], Mapping):
                    max_lvl = max(1, int(kfs[-1].get("level") or 1))
            name = str(cdata.get("name") or cid)
            out[name] = op_cls(
                name=name,
                char_id=cid,
                elite=max_el,
                level=max_lvl,
                potential=1,
                skill_level=7 if max_el >= 1 else 4,
                skill_verified=True,
                provenance="default_fallback",
            )
        return out

    def recommend_squad(
        self,
        stage_code: str,
        *,
        roster: Mapping[str, Any] | Sequence[Any] | None = None,
        support_roster: Mapping[str, Any] | Sequence[Any] | None = None,
        squad_onnx_path: str | Path | None = None,
        text_pack_path: str | Path | None = None,
        max_slots: int | None = None,
        min_slots: int = 1,
        stop_threshold: float = 0.5,
        allow_default_roster_fallback: bool = True,
    ) -> Any:
        """战前自适应配队建议（仅作本机参考展示，仍由玩家自行进关确认选阵）。"""
        self.require_risk_accepted()
        need_load = self.squad_runner is None or (
            squad_onnx_path is not None and str(squad_onnx_path).strip()
        )
        if need_load:
            self.load_squad_builder(squad_onnx_path, text_pack_path=text_pack_path)

        tp_override = (
            Path(text_pack_path).expanduser().resolve()
            if (text_pack_path is not None and str(text_pack_path).strip())
            else None
        )
        builder = self._get_or_create_unified_builder(text_pack_path=tp_override)
        squad_mod = importlib.import_module("ark_core.squad")
        ref_mod = importlib.import_module("ark_core.stage45.ref_pack")
        normalize_fn = getattr(ref_mod, "normalize_roster")
        build_profile_fn = getattr(squad_mod, "build_stage_squad_profile")
        expand_fn = getattr(squad_mod, "expand_roster_to_candidates")

        raw_roster = roster if roster is not None else self.stage45.roster
        if raw_roster is None:
            if not allow_default_roster_fallback:
                raise RuntimeError("请先导入本地名册 JSON 或截图识别名册")
            norm_roster = self._build_default_roster_fallback(builder)
        else:
            norm_roster = normalize_fn(raw_roster)

        norm_support = normalize_fn(support_roster) if support_roster is not None else None
        stage_profile = build_profile_fn(builder, stage_code)
        candidates = expand_fn(
            norm_roster,
            builder,
            support_roster=norm_support,
            stage_profile=stage_profile,
            expand_all_modules=True,
        )
        if not candidates:
            raise ValueError(
                f"关卡 {stage_code} 无可用候选干员配置（请检查公开数据与名册/禁选条件）"
            )

        if self.squad_runner is None:
            raise RuntimeError("SquadBuilderRunner 尚未就绪")
        rec = self.squad_runner.recommend(
            stage_profile,
            candidates,
            max_slots=max_slots,
            min_slots=min_slots,
            stop_threshold=stop_threshold,
        )
        self.last_squad_recommendation = rec
        self.append_log(
            f"战前自适应配队建议 [{stage_code}]: 推荐 {len(rec.selected_members)} 人, "
            f"容错评分={rec.predicted_tolerance_score:.3f}"
        )
        return rec


class ArkClientWindow:
    """基于 Tkinter 的玩家端桌面主窗口（含不可跳过风险告知、数据引导、作战与阶段 4.5 面板）。"""

    def __init__(self, controller: ClientAppController | None = None) -> None:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk

        self._tk = tk
        self._ttk = ttk
        self._filedialog = filedialog
        self._messagebox = messagebox
        self.controller = controller or ClientAppController()
        self.root = tk.Tk()
        self.root.title("Arknights Autoplay 玩家端客户端 (仅限 MuMu 模拟器)")
        self.root.geometry("920x680")
        self._build_widgets()
        self.controller.add_log_listener(self._append_log_widget)
        self._refresh_zero_maa_badge()
        if not self.controller.is_risk_accepted():
            self._set_main_controls_enabled(False)
            self.root.after(50, self._show_blocking_risk_dialog)
        else:
            self._set_main_controls_enabled(True)

    def _build_widgets(self) -> None:
        tk = self._tk
        ttk = self._ttk

        # 顶部零 MaaCore.dll 状态徽标
        top_bar = ttk.Frame(self.root, padding=8)
        top_bar.pack(fill="x")
        self._zero_maa_var = tk.StringVar(value="检查中...")
        self._zero_maa_label = tk.Label(
            top_bar,
            textvariable=self._zero_maa_var,
            bg="#15803d",
            fg="white",
            padx=10,
            pady=4,
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        self._zero_maa_label.pack(side="left")

        self._risk_badge_var = tk.StringVar(
            value="风险告知已确认" if self.controller.is_risk_accepted() else "待确认风险告知"
        )
        ttk.Label(top_bar, textvariable=self._risk_badge_var).pack(side="right")

        # 1. 首次公开数据初始化引导栏
        boot_frame = ttk.LabelFrame(self.root, text="首次运行公开数据初始化引导", padding=8)
        boot_frame.pack(fill="x", padx=8, pady=4)
        self._data_dir_var = tk.StringVar(value=str(self.controller.data_dir))
        self._local_src_var = tk.StringVar(value="")
        self._remote_url_var = tk.StringVar(value="")
        self._boot_status_var = tk.StringVar(value="未初始化")

        ttk.Label(boot_frame, text="数据目录:").grid(row=0, column=0, sticky="w")
        ttk.Entry(boot_frame, textvariable=self._data_dir_var, width=42).grid(
            row=0, column=1, padx=4, sticky="ew"
        )
        ttk.Label(boot_frame, text="本地源目录:").grid(row=0, column=2, sticky="w")
        ttk.Entry(boot_frame, textvariable=self._local_src_var, width=28).grid(
            row=0, column=3, padx=4, sticky="ew"
        )
        ttk.Label(boot_frame, text="远程基础 URL:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(boot_frame, textvariable=self._remote_url_var, width=42).grid(
            row=1, column=1, padx=4, sticky="ew", pady=4
        )
        self._btn_init_data = ttk.Button(
            boot_frame, text="一键初始化公开数据", command=self._on_init_data
        )
        self._btn_init_data.grid(row=1, column=2, padx=4, pady=4)
        ttk.Label(boot_frame, textvariable=self._boot_status_var).grid(
            row=1, column=3, sticky="w", pady=4
        )
        boot_frame.columnconfigure(1, weight=1)

        # 2. 主作战面板
        battle_frame = ttk.LabelFrame(self.root, text="主作战控制（仅支持 MuMu 模拟器）", padding=8)
        battle_frame.pack(fill="x", padx=8, pady=4)
        self._stage_var = tk.StringVar(value=self.controller.battle_config.stage_code)
        self._onnx_var = tk.StringVar(
            value=str(_resolve_default_bundled_onnx() or "")
        )
        self._mumu_idx_var = tk.StringVar(value=str(self.controller.battle_config.mumu_instance))
        self._adb_addr_var = tk.StringVar(value=self.controller.battle_config.adb_addr)

        ttk.Label(battle_frame, text="关卡代号:").grid(row=0, column=0, sticky="w")
        ttk.Entry(battle_frame, textvariable=self._stage_var, width=12).grid(
            row=0, column=1, padx=4
        )
        ttk.Label(battle_frame, text="ONNX 模型:").grid(row=0, column=2, sticky="w")
        ttk.Entry(battle_frame, textvariable=self._onnx_var, width=36).grid(
            row=0, column=3, padx=4, sticky="ew"
        )
        ttk.Label(battle_frame, text="MuMu 实例:").grid(row=0, column=4, sticky="w")
        ttk.Entry(battle_frame, textvariable=self._mumu_idx_var, width=5).grid(
            row=0, column=5, padx=4
        )
        ttk.Label(battle_frame, text="ADB 地址:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(battle_frame, textvariable=self._adb_addr_var, width=20).grid(
            row=1, column=1, columnspan=2, padx=4, pady=4, sticky="w"
        )
        self._btn_start = ttk.Button(battle_frame, text="启动作战", command=self._on_start_battle)
        self._btn_start.grid(row=1, column=4, padx=4, pady=4)
        self._btn_stop = ttk.Button(battle_frame, text="停止", command=self._on_stop_battle)
        self._btn_stop.grid(row=1, column=5, padx=4, pady=4)
        battle_frame.columnconfigure(3, weight=1)

        # 3. 阶段 4.5 辅助面板
        s45_frame = ttk.LabelFrame(
            self.root, text="阶段 4.5 通关率评估与练度建议（纯本地计算）", padding=8
        )
        s45_frame.pack(fill="x", padx=8, pady=4)
        self._pack_dir_var = tk.StringVar(value="")
        self._s45_model_dir_var = tk.StringVar(value="")
        self._s45_stage_var = tk.StringVar(value="0-1")

        ttk.Label(s45_frame, text="参考包目录:").grid(row=0, column=0, sticky="w")
        ttk.Entry(s45_frame, textvariable=self._pack_dir_var, width=28).grid(
            row=0, column=1, padx=4
        )
        ttk.Label(s45_frame, text="评估模型目录:").grid(row=0, column=2, sticky="w")
        ttk.Entry(s45_frame, textvariable=self._s45_model_dir_var, width=24).grid(
            row=0, column=3, padx=4
        )
        self._btn_load_s45 = ttk.Button(
            s45_frame, text="加载参考包", command=self._on_load_s45
        )
        self._btn_load_s45.grid(row=0, column=4, padx=4)
        self._btn_import_roster = ttk.Button(
            s45_frame, text="导入名册 JSON", command=self._on_import_roster
        )
        self._btn_import_roster.grid(row=1, column=0, padx=4, pady=4)
        self._btn_ocr_roster = ttk.Button(
            s45_frame, text="截图识别名册", command=self._on_ocr_roster
        )
        self._btn_ocr_roster.grid(row=1, column=1, padx=4, pady=4, sticky="w")
        ttk.Label(s45_frame, text="评估关卡:").grid(row=1, column=2, sticky="w")
        ttk.Entry(s45_frame, textvariable=self._s45_stage_var, width=12).grid(
            row=1, column=3, padx=4, sticky="w"
        )
        self._btn_advise = ttk.Button(s45_frame, text="生成建议", command=self._on_advise)
        self._btn_advise.grid(row=1, column=4, padx=4, pady=4)

        self._squad_onnx_var = tk.StringVar(
            value=str(_resolve_default_bundled_squad_onnx() or "")
        )
        ttk.Label(s45_frame, text="配队模型:").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Entry(s45_frame, textvariable=self._squad_onnx_var, width=28).grid(
            row=2, column=1, columnspan=3, padx=4, sticky="ew", pady=2
        )
        self._btn_recommend_squad = ttk.Button(
            s45_frame,
            text="AI 自适应配队建议（供进关参考）",
            command=self._on_recommend_squad,
        )
        self._btn_recommend_squad.grid(row=2, column=4, padx=4, pady=2)

        self._s45_output = tk.Text(s45_frame, height=6, state="disabled")
        self._s45_output.grid(row=3, column=0, columnspan=5, sticky="ew", pady=4)
        s45_frame.columnconfigure(1, weight=1)

        # 4. 实时日志文本框
        log_frame = ttk.LabelFrame(self.root, text="运行日志", padding=8)
        log_frame.pack(fill="both", expand=True, padx=8, pady=4)
        self._log_text = tk.Text(log_frame, height=10, state="disabled")
        self._log_text.pack(fill="both", expand=True)

        self._guarded_widgets = [
            self._btn_init_data,
            self._btn_start,
            self._btn_stop,
            self._btn_load_s45,
            self._btn_import_roster,
            self._btn_ocr_roster,
            self._btn_advise,
            self._btn_recommend_squad,
        ]

    def _set_main_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for widget in self._guarded_widgets:
            widget.configure(state=state)

    def _refresh_zero_maa_badge(self) -> None:
        try:
            status = self.controller.refresh_zero_maacore_status()
            if status.get("zero_maacore_verified"):
                self._zero_maa_var.set("零 MaaCore.dll 已验证 · 零 bridge 隔离")
                self._zero_maa_label.configure(bg="#15803d")
                return
        except RuntimeError as exc:
            self._zero_maa_var.set(f"零 MAA 校验失败: {exc}")
            self._zero_maa_label.configure(bg="#b91c1c")

    def _append_log_widget(self, line: str) -> None:
        def _do() -> None:
            self._log_text.configure(state="normal")
            self._log_text.insert("end", line + "\n")
            self._log_text.see("end")
            self._log_text.configure(state="disabled")

        self.root.after(0, _do)

    def _show_blocking_risk_dialog(self) -> None:
        tk = self._tk
        ttk = self._ttk
        dlg = tk.Toplevel(self.root)
        dlg.title("首次启动风险告知（不可跳过）")
        dlg.geometry("580x360")
        dlg.transient(self.root)
        dlg.grab_set()

        text_box = tk.Text(dlg, wrap="word", height=14, padx=10, pady=10)
        text_box.insert("1.0", RISK_NOTICE_TEXT)
        text_box.configure(state="disabled")
        text_box.pack(fill="both", expand=True, padx=10, pady=8)

        agreed_var = tk.BooleanVar(value=False)
        confirm_btn = ttk.Button(dlg, text="确认继续", state="disabled")

        def _on_toggle() -> None:
            confirm_btn.configure(state="normal" if agreed_var.get() else "disabled")

        def _on_confirm() -> None:
            if not agreed_var.get():
                return
            self.controller.accept_risk_notice(method="tk_modal_checkbox")
            self._risk_badge_var.set(f"风险告知已确认 (v{RISK_NOTICE_VERSION})")
            self._set_main_controls_enabled(True)
            dlg.grab_release()
            dlg.destroy()

        def _on_close_attempt() -> None:
            self._messagebox.showwarning(
                "不可跳过",
                "必须阅读并勾选确认风险告知后方可使用；若不同意请点击“退出程序”。",
                parent=dlg,
            )

        chk = ttk.Checkbutton(
            dlg,
            text="我已完整阅读并知晓上述账号风险与非官方声明",
            variable=agreed_var,
            command=_on_toggle,
        )
        chk.pack(anchor="w", padx=12, pady=4)

        btn_row = ttk.Frame(dlg)
        btn_row.pack(fill="x", padx=12, pady=8)
        confirm_btn.configure(command=_on_confirm)
        confirm_btn.pack(side="right", padx=4)
        ttk.Button(btn_row, text="退出程序", command=self.root.destroy).pack(side="right")
        dlg.protocol("WM_DELETE_WINDOW", _on_close_attempt)

    def _on_init_data(self) -> None:
        try:
            local_raw = self._local_src_var.get().strip()
            url_raw = self._remote_url_var.get().strip()
            res = self.controller.initialize_data(
                data_dir=Path(self._data_dir_var.get().strip()),
                local_source_dir=Path(local_raw) if local_raw else None,
                remote_base_urls={"__base__": url_raw} if url_raw else None,
            )
            n_ops = res.stats.get("n_operators", 0)
            n_stg = res.stats.get("n_stages", 0)
            self._boot_status_var.set(f"完成 (干员 {n_ops} / 关卡 {n_stg})")
        except Exception as exc:
            self._boot_status_var.set(f"失败: {exc}")
            self._messagebox.showerror("初始化失败", str(exc), parent=self.root)

    def _on_start_battle(self) -> None:
        try:
            cfg = BattleSessionConfig(
                stage_code=self._stage_var.get().strip() or "0-1",
                onnx_path=self._onnx_var.get().strip(),
                mumu_instance=int(self._mumu_idx_var.get().strip() or "0"),
                adb_addr=self._adb_addr_var.get().strip() or "127.0.0.1:16416",
            )
            self.controller.start_battle(cfg, background=True)
        except Exception as exc:
            self._messagebox.showerror("启动失败", str(exc), parent=self.root)

    def _on_stop_battle(self) -> None:
        self.controller.stop_battle()

    def _on_load_s45(self) -> None:
        try:
            pack = self._pack_dir_var.get().strip()
            if not pack:
                pack = self._filedialog.askdirectory(title="选择阶段 4.5 参考包目录")
                self._pack_dir_var.set(pack)
            if not pack:
                return
            model_raw = self._s45_model_dir_var.get().strip()
            self.controller.load_stage45_resources(
                pack,
                model_dir=Path(model_raw) if model_raw else None,
            )
        except Exception as exc:
            self._messagebox.showerror("加载阶段 4.5 失败", str(exc), parent=self.root)

    def _on_import_roster(self) -> None:
        path = self._filedialog.askopenfilename(
            title="选择名册 JSON 文件",
            filetypes=[("JSON", "*.json")],
        )
        if not path:
            return
        try:
            self.controller.import_roster_json(path)
        except Exception as exc:
            self._messagebox.showerror("导入名册失败", str(exc), parent=self.root)

    def _on_ocr_roster(self) -> None:
        paths = self._filedialog.askopenfilenames(
            title="选择名册截图（可多选）",
            filetypes=[("Images", "*.png;*.jpg;*.jpeg")],
        )
        if not paths:
            return
        try:
            self.controller.recognize_roster_screenshots([Path(p) for p in paths])
        except Exception as exc:
            self._messagebox.showerror("截图识别失败", str(exc), parent=self.root)

    def _on_advise(self) -> None:
        try:
            rep = self.controller.advise_for_stage(self._s45_stage_var.get().strip())
            lines = [
                f"关卡 {rep.stage_code} ({rep.stage_id}) | "
                f"估算通关率: {rep.current_best_prob:.2%} | 可直接过关: {rep.can_clear_now}"
            ]
            for idx, s in enumerate(rep.suggestions, start=1):
                lines.append(
                    f"  {idx}. [{s.kind}] {s.operator_name}: "
                    f"{s.current_prob:.2%} -> {s.projected_prob:.2%} ({s.reason})"
                )
            self._s45_output.configure(state="normal")
            self._s45_output.delete("1.0", "end")
            self._s45_output.insert("1.0", "\n".join(lines))
            self._s45_output.configure(state="disabled")
        except Exception as exc:
            self._messagebox.showerror("生成建议失败", str(exc), parent=self.root)

    def _on_recommend_squad(self) -> None:
        try:
            stage_code = self._s45_stage_var.get().strip() or self._stage_var.get().strip() or "0-1"
            squad_onnx = self._squad_onnx_var.get().strip()
            rec = self.controller.recommend_squad(
                stage_code,
                squad_onnx_path=squad_onnx or None,
            )
            lines = [
                f"[战前推荐参考 - 请自行进关确认选人] 关卡 {stage_code} ({rec.stage_id}) | "
                f"推荐 {len(rec.selected_members)} 人 | "
                f"容错评分: {rec.predicted_tolerance_score:.3f}"
            ]
            for idx, m in enumerate(rec.selected_members, start=1):
                mod_txt = f" 模组:{m.module_id}(Lv.{m.module_stage})" if m.module_id else ""
                sup_txt = " [助战]" if m.is_support else ""
                lines.append(
                    f"  {idx:2d}. {m.name}{sup_txt} | 技能{m.skill_index} (Lv.{m.skill_level})"
                    f"{mod_txt} | 适配={m.predicted_compatibility:.3f}"
                )
            cov_str = " / ".join(f"{k}:{v:.2f}" for k, v in rec.diversity_coverage.items())
            lines.append(f"职能覆盖: {cov_str}")
            self._s45_output.configure(state="normal")
            self._s45_output.delete("1.0", "end")
            self._s45_output.insert("1.0", "\n".join(lines))
            self._s45_output.configure(state="disabled")
        except Exception as exc:
            self._messagebox.showerror("战前配队推荐失败", str(exc), parent=self.root)

    def run(self) -> None:
        self.root.mainloop()


def run_self_check(
    *,
    onnx_path: Path | None = None,
    squad_onnx_path: Path | None = None,
    text_pack_path: Path | None = None,
    data_dir: Path | None = None,
    strict_heavy: bool = True,
) -> dict[str, Any]:
    """执行无窗口客户端运行期自检（零 MaaCore.dll / 零 bridge / 零 pyarrow / 可选 ONNX 校验）。"""
    zero_status = assert_zero_maacore_loaded(
        check_bridge=strict_heavy or ("pytest" not in sys.modules)
    )
    always_forbidden = sorted(
        m for m in ("pyarrow", "ark_core.datapipe") if m in sys.modules
    )
    if strict_heavy and always_forbidden:
        raise RuntimeError(f"运行期自检检测到禁止数据管线模块: {always_forbidden}")
    forbidden_heavy = sorted(
        m for m in ("pyarrow", "torch", "ark_core.datapipe", "polars") if m in sys.modules
    )
    if strict_heavy and forbidden_heavy:
        raise RuntimeError(f"运行期自检检测到重型禁载模块: {forbidden_heavy}")

    resolved_onnx = onnx_path if onnx_path is not None else _resolve_default_bundled_onnx()
    onnx_loaded = False
    v11_ready = False
    model_variant: str | None = None
    sample_latency_ms: float | None = None
    onnx_error: str | None = None

    if resolved_onnx is not None:
        runner = OnnxUnifiedPolicyRunner(
            resolved_onnx,
            intra_op_num_threads=4,
            inter_op_num_threads=1,
        )
        compat = "v11" if runner.is_v11 else "v10_4"
        encoder = FrameToV11ContextEncoder(data_dir=data_dir, compat_mode=compat)
        probe = np.full((720, 1280, 3), 78, dtype=np.uint8)
        probe[250:258, 420:470] = (14, 14, 14)
        probe[252:255, 422:454] = (232, 62, 36)
        hud = HudRecognizer().recognize(probe)
        encoded = encoder(probe, hud, {"in_battle": True, "costs": 10.0, "life": 3})
        runner.warmup(encoded.state_tensors, runs=1)
        decision = runner.infer(
            encoded.state_tensors,
            legal_action_mask=encoded.legal_action_mask,
            legal_slot_mask=encoded.legal_slot_mask,
            legal_cell_mask=encoded.legal_cell_mask,
        )
        onnx_loaded = True
        v11_ready = bool(runner.is_v11)
        model_variant = runner.model_variant
        sample_latency_ms = round(float(decision.latency_ms), 3)

    resolved_squad = (
        squad_onnx_path
        if squad_onnx_path is not None
        else _resolve_default_bundled_squad_onnx()
    )
    squad_builder_ready = False
    squad_latency_ms: float | None = None
    if resolved_squad is not None and Path(resolved_squad).is_file():
        import time as _time

        squad_mod = importlib.import_module("ark_core.squad")
        sq_runner = squad_mod.SquadBuilderRunner(
            resolved_squad,
            intra_op_num_threads=4,
            inter_op_num_threads=1,
        )
        probe_profile = squad_mod.StageSquadProfile(stage_id="self_check_probe")
        probe_cand = squad_mod.SquadCandidateLoadout(
            char_id="probe_char",
            name="探针干员",
            profession="WARRIOR",
            sub_profession="fearless",
            position="MELEE",
            rarity_tier=6,
            elite=2,
            level=90,
            potential=1,
            trust=100.0,
            skill_index=1,
            skill_id="probe_skill",
            skill_level=7,
            module_id="",
            module_stage=0,
            is_support=False,
            cost=18.0,
            block_cnt=1.0,
            can_anti_stealth=False,
            loadout_vec=np.zeros((squad_mod.CANDIDATE_LOADOUT_DIM,), dtype=np.float32),
            role_probs_16=np.zeros((16,), dtype=np.float32),
            combat_flags_6=np.zeros((6,), dtype=np.float32),
            damage_type_5=np.zeros((5,), dtype=np.float32),
        )
        t0_sq = _time.perf_counter()
        sq_rec = sq_runner.recommend(probe_profile, [probe_cand])
        squad_latency_ms = round((_time.perf_counter() - t0_sq) * 1000.0, 3)
        squad_builder_ready = len(sq_rec.selected_members) >= 1

    resolved_text = (
        text_pack_path
        if text_pack_path is not None
        else _resolve_default_bundled_text_pack(data_dir=data_dir)
    )
    text_pack_ready = False
    if resolved_text is not None and Path(resolved_text).is_file():
        tp_mod = importlib.import_module("ark_core.features.text_pack")
        tp_obj = tp_mod.TextSemPack.load(resolved_text)
        text_pack_ready = bool(tp_obj.is_loaded or Path(resolved_text).stat().st_size > 0)

    return {
        **zero_status,
        "risk_notice_version": RISK_NOTICE_VERSION,
        "heavy_modules_loaded": forbidden_heavy,
        "onnx_loaded": onnx_loaded,
        "v11_ready": v11_ready,
        "onnx_path": str(resolved_onnx) if resolved_onnx is not None else None,
        "model_variant": model_variant,
        "sample_latency_ms": sample_latency_ms,
        "onnx_error": onnx_error,
        "squad_builder_ready": squad_builder_ready,
        "squad_onnx_path": str(resolved_squad) if resolved_squad is not None else None,
        "squad_latency_ms": squad_latency_ms,
        "text_pack_ready": text_pack_ready,
        "text_pack_path": str(resolved_text) if resolved_text is not None else None,
        "data_dir": str(data_dir) if data_dir is not None else str(default_client_data_dir()),
    }


def main(argv: list[str] | None = None) -> int:
    """``ark-client`` 主 CLI 与桌面 UI 入口。"""
    parser = argparse.ArgumentParser(description="Arknights Autoplay 玩家端客户端")
    parser.add_argument(
        "--self-check", action="store_true", help="无窗口执行零 MAA 与 ONNX 运行期自检"
    )
    parser.add_argument("--onnx", type=Path, default=None, help="可选 ONNX 模型路径")
    parser.add_argument(
        "--squad-onnx", type=Path, default=None, help="可选 SquadBuilder 配队器 ONNX 模型路径"
    )
    parser.add_argument(
        "--text-pack", type=Path, default=None, help="可选离线文本语义包 text_sem_pack.npz 路径"
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="可选公开数据初始化目录")
    parser.add_argument(
        "--risk-notice-path",
        type=Path,
        default=None,
        help="可选风险告知确认落盘文件路径",
    )
    parser.add_argument(
        "--legacy-tk",
        action="store_true",
        help="回退使用旧版 Tkinter 调试界面",
    )
    parser.add_argument(
        "--web-only",
        action="store_true",
        help="仅启动 127.0.0.1 回环服务并打印地址（用于浏览器调试或无头视觉验证）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="配合 --web-only 使用的本地回环端口（默认 0 自动分配）",
    )
    args = parser.parse_args(argv)

    if args.self_check:
        report = run_self_check(
            onnx_path=args.onnx,
            squad_onnx_path=args.squad_onnx,
            text_pack_path=args.text_pack,
            data_dir=args.data_dir,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return 0

    risk_store = RiskNoticeStore(args.risk_notice_path) if args.risk_notice_path else None
    controller = ClientAppController(risk_store=risk_store, data_dir=args.data_dir)
    if args.onnx is not None:
        controller.battle_config.onnx_path = str(args.onnx)
    if args.squad_onnx is not None:
        controller.squad_onnx_path = args.squad_onnx

    if args.web_only:
        import time as _time

        from client.ui.web_server import LocalClientWebServer

        srv = LocalClientWebServer(controller, port=int(args.port))
        url = srv.start()
        print(f"[ark-client] WebGL UI listening at {url}", flush=True)
        try:
            while True:
                _time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            srv.stop()
        return 0

    if args.legacy_tk:
        window = ArkClientWindow(controller=controller)
        window.run()
        return 0

    from client.ui.web_window import ArkWebClientWindow

    web_window = ArkWebClientWindow(controller=controller)
    web_window.run()
    return 0


__all__ = [
    "ArkClientWindow",
    "BattleSessionConfig",
    "ClientAppController",
    "FrameToV11ContextEncoder",
    "RiskNoticeNotAcceptedError",
    "Stage45State",
    "_resolve_default_bundled_onnx",
    "_resolve_default_bundled_squad_onnx",
    "_resolve_default_bundled_text_pack",
    "main",
    "run_self_check",
]


if __name__ == "__main__":
    raise SystemExit(main())
