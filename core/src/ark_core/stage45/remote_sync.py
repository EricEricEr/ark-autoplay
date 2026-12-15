"""阶段 4.5 只读远端版本检查与多镜像回退下载器（纯标准库、零重型依赖）。

安全与隐私契约：
1. 仅发起只读 HTTP(S) GET 请求，绝不上传玩家名册或任何本地账号数据；
2. 严禁硬编码私有服务器 IP/凭据；内置镜像仅含公开只读源（魔搭公开数据集、GitHub Release），
   用户自建静态服务器仅通过显式参数或环境变量 ``ARK_STAGE45_SERVER_URL`` /
   ``ARK_STAGE45_MIRROR_URLS`` 在本机注入；
3. 强制核验 ``contains_game_raw_assets=False``、``roster_upload_enabled=False``、
   相对路径防穿越、全文件 SHA-256（``verify_stage45_bundle_dir``）与模型/参考包可加载性，
   全部通过后才原子切换本机缓存，任何失败绝不破坏已有可用缓存。
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import tarfile
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ark_core.stage45.pass_rate import PassRateEstimator
from ark_core.stage45.ref_pack import (
    ReferencePackReader,
    Stage45BundleManifest,
    compute_file_sha256,
    verify_stage45_bundle_dir,
)

MirrorKind = Literal["static_root", "github_release"]
SyncStatus = Literal["downloaded", "up_to_date", "offline_cached"]

_SAFE_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_USER_AGENT = "ark-autoplay-stage45-sync/1.0"

DEFAULT_MODELSCOPE_MIRROR_URL = (
    "https://www.modelscope.cn/datasets/ericericer/ark-autoplay-stage45-bundles/resolve/master"
)
DEFAULT_GITHUB_RELEASE_MIRROR_URL = (
    "https://github.com/EricEricEr/ark-autoplay/releases/latest/download"
)


@dataclass(frozen=True)
class Stage45MirrorSpec:
    """单个只读阶段 4.5 分发镜像定义。"""

    name: str
    base_url: str
    kind: MirrorKind = "static_root"

    def normalized_base_url(self) -> str:
        return self.base_url.strip().rstrip("/")


DEFAULT_PUBLIC_MIRRORS: tuple[Stage45MirrorSpec, ...] = (
    Stage45MirrorSpec(
        name="modelscope",
        base_url=DEFAULT_MODELSCOPE_MIRROR_URL,
        kind="static_root",
    ),
    Stage45MirrorSpec(
        name="github_release",
        base_url=DEFAULT_GITHUB_RELEASE_MIRROR_URL,
        kind="github_release",
    ),
)


@dataclass
class Stage45ReleaseIndex:
    """远端 ``latest.json`` 版本指针结构。"""

    latest_version: str
    bundle_relpath: str
    manifest_relpath: str
    manifest_sha256: str
    total_bytes: int = 0
    updated_at: str = ""
    contains_game_raw_assets: bool = False
    roster_upload_enabled: bool = False
    schema: str = "stage45_release_index/1.0"
    audit_summary: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Stage45ReleaseIndex:
        ver = str(data.get("latest_version") or "").strip()
        if not _SAFE_VERSION_RE.match(ver):
            raise ValueError(f"非法的阶段 4.5 版本号: {ver!r}")
        contains_raw = bool(data.get("contains_game_raw_assets", False))
        roster_up = bool(data.get("roster_upload_enabled", False))
        if contains_raw:
            raise ValueError("远端版本指针违规声明含游戏原始数据")
        if roster_up:
            raise ValueError("远端版本指针违规开启名册上传")

        bundle_rel = _validate_safe_relpath(
            str(data.get("bundle_relpath") or f"bundles/{ver}")
        )
        manifest_rel = _validate_safe_relpath(
            str(data.get("manifest_relpath") or f"{bundle_rel}/bundle_manifest.json")
        )
        manifest_sha = str(data.get("manifest_sha256") or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", manifest_sha):
            raise ValueError("远端版本指针缺少合法的 64 位 SHA-256 manifest_sha256")

        raw_audit = data.get("audit_summary")
        return cls(
            latest_version=ver,
            bundle_relpath=bundle_rel,
            manifest_relpath=manifest_rel,
            manifest_sha256=manifest_sha,
            total_bytes=int(data.get("total_bytes") or 0),
            updated_at=str(data.get("updated_at") or ""),
            contains_game_raw_assets=False,
            roster_upload_enabled=False,
            schema=str(data.get("schema") or "stage45_release_index/1.0"),
            audit_summary=dict(raw_audit) if isinstance(raw_audit, Mapping) else {},
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Stage45SyncResult:
    """远端检查/同步结果回执。"""

    status: SyncStatus
    bundle_dir: Path
    bundle_version: str
    manifest: Stage45BundleManifest
    mirror_used: str | None = None
    mirror_url: str | None = None
    remote_index: Stage45ReleaseIndex | None = None
    mirror_errors: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "bundle_dir": str(self.bundle_dir),
            "bundle_version": self.bundle_version,
            "mirror_used": self.mirror_used,
            "mirror_url": self.mirror_url,
            "manifest": self.manifest.to_dict(),
            "remote_index": self.remote_index.to_dict() if self.remote_index else None,
            "mirror_errors": list(self.mirror_errors),
        }


def _validate_safe_relpath(relpath: str) -> str:
    """校验相对路径无盘符、无绝对前缀、无 ``..`` 路径穿越。"""
    cleaned = relpath.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or ":" in cleaned:
        raise ValueError(f"非法相对路径: {relpath!r}")
    parts = [p for p in cleaned.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"检测到路径穿越或空段: {relpath!r}")
    return "/".join(parts)


def _infer_mirror_kind(url: str) -> MirrorKind:
    low = url.lower()
    if "github.com/" in low and "/releases/" in low:
        return "github_release"
    return "static_root"


def resolve_stage45_mirrors(
    *,
    custom_mirrors: Sequence[Stage45MirrorSpec | str] = (),
    include_public_defaults: bool = True,
    env: Mapping[str, str] | None = None,
) -> list[Stage45MirrorSpec]:
    """按优先级组合镜像列表：显式参数 > 本机环境变量 > 公开默认镜像（魔搭 → GitHub Release）。"""
    env_map = os.environ if env is None else env
    specs: list[Stage45MirrorSpec] = []
    seen_urls: set[str] = set()

    def _add(spec: Stage45MirrorSpec) -> None:
        norm = spec.normalized_base_url()
        if not norm or norm in seen_urls:
            return
        if not norm.startswith(("https://", "http://")):
            raise ValueError(f"镜像 URL 必须以 http:// 或 https:// 开头: {norm!r}")
        seen_urls.add(norm)
        specs.append(Stage45MirrorSpec(name=spec.name, base_url=norm, kind=spec.kind))

    for idx, item in enumerate(custom_mirrors):
        if isinstance(item, Stage45MirrorSpec):
            _add(item)
        else:
            url = str(item).strip()
            if url:
                _add(
                    Stage45MirrorSpec(
                        name=f"custom_{idx}",
                        base_url=url,
                        kind=_infer_mirror_kind(url),
                    )
                )

    env_single = str(env_map.get("ARK_STAGE45_SERVER_URL") or "").strip()
    if env_single:
        _add(
            Stage45MirrorSpec(
                name="custom_server",
                base_url=env_single,
                kind=_infer_mirror_kind(env_single),
            )
        )

    env_multi = str(env_map.get("ARK_STAGE45_MIRROR_URLS") or "").strip()
    if env_multi:
        for idx, raw_u in enumerate(env_multi.split(",")):
            u = raw_u.strip()
            if u:
                _add(
                    Stage45MirrorSpec(
                        name=f"env_mirror_{idx}",
                        base_url=u,
                        kind=_infer_mirror_kind(u),
                    )
                )

    if include_public_defaults:
        for pub in DEFAULT_PUBLIC_MIRRORS:
            _add(pub)

    return specs


def default_stage45_cache_dir() -> Path:
    """返回符合 OS 标准的本机阶段 4.5 资产缓存目录（默认位于 LOCALAPPDATA / ~/.cache）。"""
    override = str(os.environ.get("ARK_STAGE45_CACHE_DIR") or "").strip()
    if override:
        return Path(override)
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "ArkAutoplay" / "stage45_bundles"
    return Path.home() / ".cache" / "ark_autoplay" / "stage45_bundles"


def _default_http_get(url: str, timeout_sec: float) -> bytes:
    """纯标准库只读 HTTP(S) GET，不携带任何玩家名册或凭据。"""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _USER_AGENT, "Accept": "*/*"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        status = getattr(resp, "status", 200)
        if int(status) != 200:
            raise urllib.error.HTTPError(url, int(status), f"HTTP {status}", resp.headers, None)
        return resp.read()


def _extract_bundle_from_tarball(
    tar_bytes: bytes,
    *,
    bundle_relpath: str,
    dst_bundle_dir: Path,
) -> None:
    """从 GitHub Release 压缩包中安全提取受控分版本目录（严格防路径穿越）。"""
    prefix = _validate_safe_relpath(bundle_relpath) + "/"
    dst_root = dst_bundle_dir.resolve()
    extracted = 0

    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            member_rel = member.name.lstrip("./").replace("\\", "/")
            if not member_rel.startswith(prefix):
                continue
            inner_rel = _validate_safe_relpath(member_rel[len(prefix) :])
            target = (dst_root / inner_rel).resolve()
            target.relative_to(dst_root)
            fh = tf.extractfile(member)
            if fh is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(fh.read())
            extracted += 1

    if extracted == 0:
        raise ValueError(f"Release 压缩包中未找到版本目录 {prefix!r}")


def _verify_bundle_loadable(bundle_dir: Path) -> Stage45BundleManifest:
    """三重门禁：SHA-256/合规标记验签 + PassRateEstimator 加载 + ReferencePackReader 加载。"""
    manifest = verify_stage45_bundle_dir(bundle_dir)
    PassRateEstimator.load(bundle_dir / manifest.model_subdir)
    reader = ReferencePackReader.load(bundle_dir / manifest.reference_pack_subdir)
    if not reader.list_stages():
        raise ValueError("参考包关卡列表为空")
    return manifest


def get_cached_stage45_bundle(
    cache_dir: Path | str,
) -> tuple[Path, Stage45BundleManifest] | None:
    """检查本机缓存中是否存在完好且通过 SHA-256 验签的现役资产包。"""
    root = Path(cache_dir)
    ptr = root / "current_version.json"
    candidates: list[Path] = []
    if ptr.is_file():
        try:
            meta = json.loads(ptr.read_text(encoding="utf-8"))
            ver = str(meta.get("bundle_version") or "").strip()
            if ver and _SAFE_VERSION_RE.match(ver):
                candidates.append(root / "versions" / ver)
        except (OSError, ValueError):
            pass
    candidates.append(root / "current")

    for cand in candidates:
        if not cand.is_dir():
            continue
        try:
            manifest = verify_stage45_bundle_dir(cand)
            return cand, manifest
        except (OSError, ValueError):
            continue
    return None


class Stage45BundleSyncClient:
    """阶段 4.5 只读远端版本检查与多镜像回退同步客户端。"""

    def __init__(
        self,
        *,
        cache_dir: Path | str | None = None,
        mirrors: Sequence[Stage45MirrorSpec | str] = (),
        include_public_defaults: bool = True,
        timeout_sec: float = 30.0,
        fetcher: Callable[[str, float], bytes] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.cache_dir = (
            Path(cache_dir) if cache_dir is not None else default_stage45_cache_dir()
        )
        self.mirrors = resolve_stage45_mirrors(
            custom_mirrors=mirrors,
            include_public_defaults=include_public_defaults,
            env=env,
        )
        self.timeout_sec = float(timeout_sec)
        self._fetcher = fetcher or _default_http_get

    def fetch_remote_index(
        self, mirror: Stage45MirrorSpec
    ) -> Stage45ReleaseIndex:
        url = f"{mirror.normalized_base_url()}/latest.json"
        raw = self._fetcher(url, self.timeout_sec)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError("远端 latest.json 根对象必须为 JSON 映射")
        return Stage45ReleaseIndex.from_dict(data)

    def _download_from_mirror(
        self,
        mirror: Stage45MirrorSpec,
        index: Stage45ReleaseIndex,
        staging_bundle_dir: Path,
    ) -> Stage45BundleManifest:
        base = mirror.normalized_base_url()
        staging_bundle_dir.mkdir(parents=True, exist_ok=True)

        if mirror.kind == "github_release":
            tar_name = f"stage45_release_v{index.latest_version}.tar.gz"
            tar_bytes = self._fetcher(f"{base}/{tar_name}", self.timeout_sec)
            _extract_bundle_from_tarball(
                tar_bytes,
                bundle_relpath=index.bundle_relpath,
                dst_bundle_dir=staging_bundle_dir,
            )
            manifest_path = staging_bundle_dir / "bundle_manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError("压缩包解压后缺少 bundle_manifest.json")
            actual_msha = compute_file_sha256(manifest_path)
            if actual_msha != index.manifest_sha256:
                raise ValueError(
                    f"bundle_manifest.json SHA-256 与 latest.json 不符: "
                    f"expected={index.manifest_sha256}, actual={actual_msha}"
                )
        else:
            manifest_bytes = self._fetcher(
                f"{base}/{index.manifest_relpath}", self.timeout_sec
            )
            manifest_path = staging_bundle_dir / "bundle_manifest.json"
            manifest_path.write_bytes(manifest_bytes)
            actual_msha = compute_file_sha256(manifest_path)
            if actual_msha != index.manifest_sha256:
                raise ValueError(
                    f"bundle_manifest.json SHA-256 与 latest.json 不符: "
                    f"expected={index.manifest_sha256}, actual={actual_msha}"
                )
            parsed_manifest = Stage45BundleManifest.from_dict(
                json.loads(manifest_bytes.decode("utf-8"))
            )
            if parsed_manifest.bundle_version != index.latest_version:
                raise ValueError(
                    f"bundle_manifest 版本 ({parsed_manifest.bundle_version}) "
                    f"与 latest.json ({index.latest_version}) 不一致"
                )
            for rel in sorted(parsed_manifest.files_sha256):
                safe_rel = _validate_safe_relpath(rel)
                file_url = f"{base}/{index.bundle_relpath}/{safe_rel}"
                raw_file = self._fetcher(file_url, self.timeout_sec)
                dst_file = staging_bundle_dir / safe_rel
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                dst_file.write_bytes(raw_file)

        manifest = _verify_bundle_loadable(staging_bundle_dir)
        if manifest.bundle_version != index.latest_version:
            raise ValueError(
                f"验签后版本不一致: manifest={manifest.bundle_version}, "
                f"index={index.latest_version}"
            )
        return manifest

    def _commit_verified_bundle(
        self,
        staging_bundle_dir: Path,
        manifest: Stage45BundleManifest,
        *,
        mirror: Stage45MirrorSpec,
        index: Stage45ReleaseIndex,
    ) -> Path:
        """将已通过三重门禁的暂存目录原子落盘到 versions/<ver> 并更新指针。"""
        versions_dir = self.cache_dir / "versions"
        versions_dir.mkdir(parents=True, exist_ok=True)
        final_ver_dir = versions_dir / manifest.bundle_version

        if final_ver_dir.exists():
            backup_dir = versions_dir / f".old_{manifest.bundle_version}_{uuid.uuid4().hex[:8]}"
            final_ver_dir.rename(backup_dir)
            try:
                staging_bundle_dir.rename(final_ver_dir)
            except Exception:
                backup_dir.rename(final_ver_dir)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            staging_bundle_dir.rename(final_ver_dir)

        # 原子写入 current_version.json（先写同目录临时文件再 os.replace）
        ptr_payload = {
            "schema": "stage45_local_cache_pointer/1.0",
            "bundle_version": manifest.bundle_version,
            "updated_at": datetime.now(UTC).isoformat(),
            "mirror_used": mirror.name,
            "manifest_sha256": index.manifest_sha256,
        }
        tmp_ptr = self.cache_dir / f".current_version.{uuid.uuid4().hex[:8]}.tmp"
        tmp_ptr.write_text(
            json.dumps(ptr_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_ptr, self.cache_dir / "current_version.json")
        return final_ver_dir

    def sync(
        self,
        *,
        force_download: bool = False,
        allow_offline_cache: bool = True,
    ) -> Stage45SyncResult:
        """按镜像顺序检查最新版本、下载验签并原子更新本机缓存。"""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached = get_cached_stage45_bundle(self.cache_dir)
        errors: list[dict[str, str]] = []

        for mirror in self.mirrors:
            staging_dir = self.cache_dir / f".staging_{uuid.uuid4().hex[:10]}"
            try:
                index = self.fetch_remote_index(mirror)
                if (
                    not force_download
                    and cached is not None
                    and cached[1].bundle_version == index.latest_version
                    and compute_file_sha256(cached[0] / "bundle_manifest.json")
                    == index.manifest_sha256
                ):
                    return Stage45SyncResult(
                        status="up_to_date",
                        bundle_dir=cached[0],
                        bundle_version=cached[1].bundle_version,
                        manifest=cached[1],
                        mirror_used=mirror.name,
                        mirror_url=mirror.normalized_base_url(),
                        remote_index=index,
                        mirror_errors=errors,
                    )

                manifest = self._download_from_mirror(mirror, index, staging_dir)
                final_dir = self._commit_verified_bundle(
                    staging_dir, manifest, mirror=mirror, index=index
                )
                return Stage45SyncResult(
                    status="downloaded",
                    bundle_dir=final_dir,
                    bundle_version=manifest.bundle_version,
                    manifest=manifest,
                    mirror_used=mirror.name,
                    mirror_url=mirror.normalized_base_url(),
                    remote_index=index,
                    mirror_errors=errors,
                )
            except Exception as exc:
                errors.append(
                    {
                        "mirror": mirror.name,
                        "url": mirror.normalized_base_url(),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
            finally:
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)

        if allow_offline_cache and cached is not None:
            return Stage45SyncResult(
                status="offline_cached",
                bundle_dir=cached[0],
                bundle_version=cached[1].bundle_version,
                manifest=cached[1],
                mirror_used=None,
                mirror_url=None,
                remote_index=None,
                mirror_errors=errors,
            )

        raise RuntimeError(
            f"全部阶段 4.5 镜像同步失败且无可用本机缓存: {json.dumps(errors, ensure_ascii=False)}"
        )


def sync_stage45_bundle(
    *,
    cache_dir: Path | str | None = None,
    mirrors: Sequence[Stage45MirrorSpec | str] = (),
    include_public_defaults: bool = True,
    timeout_sec: float = 30.0,
    force_download: bool = False,
    allow_offline_cache: bool = True,
    fetcher: Callable[[str, float], bytes] | None = None,
    env: Mapping[str, str] | None = None,
) -> Stage45SyncResult:
    """便捷函数：按多镜像顺序同步并验签最新阶段 4.5 资产包。"""
    client = Stage45BundleSyncClient(
        cache_dir=cache_dir,
        mirrors=mirrors,
        include_public_defaults=include_public_defaults,
        timeout_sec=timeout_sec,
        fetcher=fetcher,
        env=env,
    )
    return client.sync(
        force_download=force_download,
        allow_offline_cache=allow_offline_cache,
    )
