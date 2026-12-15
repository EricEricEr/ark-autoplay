"""阶段 4.5 只读远端版本检查与多镜像回退下载器离线单测（零外网请求）。"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ark_core.stage45 import (
    DEFAULT_PUBLIC_MIRRORS,
    FEATURE_NAMES,
    PackManifest,
    ReferenceJob,
    ReferenceLineupMember,
    Stage45MirrorSpec,
    StageReferencePack,
    build_stage45_bundle_manifest,
    compute_file_sha256,
    get_cached_stage45_bundle,
    resolve_stage45_mirrors,
    sync_stage45_bundle,
)


def _make_sample_bundle_bytes(version: str = "2.1.0") -> tuple[dict[str, bytes], bytes]:
    """在内存中构造一套与线上同构的纯净 Stage 4.5 分版本资产与 tar.gz 压缩包。"""
    pack = StageReferencePack(
        stage_id="main_02-03",
        stage_code="2-3",
        name="预设防线",
        category="MAIN",
        chapter=2,
        jobs=[
            ReferenceJob(
                job_id=20978,
                stage_id="main_02-03",
                source="copilot",
                tier_tag="forgiving_balanced",
                views=200,
                like=20,
                rating_ratio=0.95,
                lineup=[
                    ReferenceLineupMember(
                        char_id="char_017_huang",
                        name="煌",
                        req_elite=2,
                        req_level=60,
                        req_skill_level=7,
                    ),
                    ReferenceLineupMember(
                        char_id="char_202_demkni",
                        name="塞雷娅",
                        req_elite=2,
                        req_level=60,
                        req_skill_level=7,
                    ),
                ],
            )
        ],
    )

    npz_buf = io.BytesIO()
    np.savez(
        npz_buf,
        weights=np.zeros(len(FEATURE_NAMES), dtype=np.float32),
        bias=np.array([0.5], dtype=np.float32),
        mean=np.zeros(len(FEATURE_NAMES), dtype=np.float32),
        std=np.ones(len(FEATURE_NAMES), dtype=np.float32),
    )
    npz_bytes = npz_buf.getvalue()
    schema_bytes = json.dumps(
        {"feature_names": list(FEATURE_NAMES), "temperature": 1.0}
    ).encode("utf-8")

    gz_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=gz_buf, mode="wb") as gz:
        gz.write(json.dumps({"stages": [pack.to_dict()]}, ensure_ascii=False).encode("utf-8"))
    gz_bytes = gz_buf.getvalue()

    pack_manifest_bytes = json.dumps(
        PackManifest(
            pack_version=version,
            created_at="2026-12-15T00:00:00Z",
            stage_count=1,
            job_count=1,
            sha256=hashlib.sha256(gz_bytes).hexdigest(),
        ).to_dict(),
        ensure_ascii=False,
    ).encode("utf-8")

    files_rel: dict[str, bytes] = {
        "pass_rate_model/pass_rate_model.npz": npz_bytes,
        "pass_rate_model/pass_rate_schema.json": schema_bytes,
        "reference_pack/manifest.json": pack_manifest_bytes,
        "reference_pack/stages_ref_pack.json.gz": gz_bytes,
    }
    manifest_dict: dict[str, Any] = {
        "bundle_version": version,
        "created_at": "2026-12-15T00:00:00Z",
        "model_subdir": "pass_rate_model",
        "reference_pack_subdir": "reference_pack",
        "files_sha256": {
            rel: hashlib.sha256(raw).hexdigest() for rel, raw in files_rel.items()
        },
        "contains_game_raw_assets": False,
        "roster_upload_enabled": False,
        "schema": "stage45_bundle_manifest/1.0",
        "notes": f"unit-test v{version}",
    }
    manifest_bytes = json.dumps(manifest_dict, ensure_ascii=False, indent=2).encode("utf-8")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    bundle_rel = f"bundles/{version}"
    latest_bytes = json.dumps(
        {
            "schema": "stage45_release_index/1.0",
            "latest_version": version,
            "updated_at": "2026-12-15T00:00:00Z",
            "bundle_relpath": bundle_rel,
            "manifest_relpath": f"{bundle_rel}/bundle_manifest.json",
            "manifest_sha256": manifest_sha,
            "total_bytes": sum(len(v) for v in files_rel.values()) + len(manifest_bytes),
            "contains_game_raw_assets": False,
            "roster_upload_enabled": False,
        },
        ensure_ascii=False,
    ).encode("utf-8")

    static_tree: dict[str, bytes] = {
        "latest.json": latest_bytes,
        f"{bundle_rel}/bundle_manifest.json": manifest_bytes,
        **{f"{bundle_rel}/{rel}": raw for rel, raw in files_rel.items()},
    }

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        for rel, raw in static_tree.items():
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    return static_tree, tar_buf.getvalue()


def test_resolve_mirrors_priority_and_no_hardcoded_private_ip() -> None:
    """内置默认镜像零硬编码私有 IP，显式参数与本机环境变量严格优先于公开镜像。"""
    ipv4_re = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
    assert len(DEFAULT_PUBLIC_MIRRORS) >= 2
    for m in DEFAULT_PUBLIC_MIRRORS:
        assert not ipv4_re.search(m.base_url), f"默认公开镜像不得含私有 IP: {m.base_url}"

    resolved = resolve_stage45_mirrors(
        custom_mirrors=["https://custom.example.invalid/stage45/"],
        env={
            "ARK_STAGE45_SERVER_URL": "https://server.example.invalid/stage45",
            "ARK_STAGE45_MIRROR_URLS": "https://m1.example.invalid,https://m2.example.invalid",
        },
    )
    assert [m.base_url for m in resolved[:4]] == [
        "https://custom.example.invalid/stage45",
        "https://server.example.invalid/stage45",
        "https://m1.example.invalid",
        "https://m2.example.invalid",
    ]
    assert resolved[-2].name == "modelscope"
    assert resolved[-1].name == "github_release"


def test_sync_static_root_download_and_up_to_date_cache_hit(tmp_path: Path) -> None:
    """首次从 static_root 拉取验签并原子落盘，再次同步同版本直接命中 up_to_date 不重复下载。"""
    static_tree, _ = _make_sample_bundle_bytes("2.1.0")
    requested_urls: list[str] = []

    def _fetcher(url: str, _timeout: float) -> bytes:
        requested_urls.append(url)
        prefix = "https://mirror-a.example.invalid/"
        rel = url.removeprefix(prefix)
        if rel not in static_tree:
            raise FileNotFoundError(url)
        return static_tree[rel]

    cache_dir = tmp_path / "cache"
    mirror = Stage45MirrorSpec(
        name="mirror_a", base_url="https://mirror-a.example.invalid", kind="static_root"
    )
    res1 = sync_stage45_bundle(
        cache_dir=cache_dir,
        mirrors=[mirror],
        include_public_defaults=False,
        fetcher=_fetcher,
    )
    assert res1.status == "downloaded"
    assert res1.bundle_version == "2.1.0"
    assert res1.mirror_used == "mirror_a"
    assert len(requested_urls) == 6  # latest + manifest + 4 bundle files

    cached = get_cached_stage45_bundle(cache_dir)
    assert cached is not None and cached[1].bundle_version == "2.1.0"

    requested_urls.clear()
    res2 = sync_stage45_bundle(
        cache_dir=cache_dir,
        mirrors=[mirror],
        include_public_defaults=False,
        fetcher=_fetcher,
    )
    assert res2.status == "up_to_date"
    assert res2.bundle_version == "2.1.0"
    assert requested_urls == ["https://mirror-a.example.invalid/latest.json"]


def test_sync_fallback_from_failing_static_to_github_release_tarball(tmp_path: Path) -> None:
    """首站静态镜像故障时自动回退至 GitHub Release 压缩包镜像并完成验签。"""
    static_tree, tar_bytes = _make_sample_bundle_bytes("2.1.0")

    def _fetcher(url: str, _timeout: float) -> bytes:
        if url.startswith("https://down.example.invalid/"):
            raise ConnectionError("503 Service Unavailable")
        if url == "https://github.com/org/repo/releases/latest/download/latest.json":
            return static_tree["latest.json"]
        if url == "https://github.com/org/repo/releases/latest/download/stage45_release_v2.1.0.tar.gz":
            return tar_bytes
        raise FileNotFoundError(url)

    res = sync_stage45_bundle(
        cache_dir=tmp_path / "cache",
        mirrors=[
            Stage45MirrorSpec("primary_down", "https://down.example.invalid", "static_root"),
            Stage45MirrorSpec(
                "github_release",
                "https://github.com/org/repo/releases/latest/download",
                "github_release",
            ),
        ],
        include_public_defaults=False,
        fetcher=_fetcher,
    )
    assert res.status == "downloaded"
    assert res.mirror_used == "github_release"
    assert res.bundle_version == "2.1.0"
    assert len(res.mirror_errors) == 1
    assert res.mirror_errors[0]["mirror"] == "primary_down"


def test_sync_rejects_tampered_file_and_preserves_existing_cache(tmp_path: Path) -> None:
    """远端文件被篡改 1 字节必须拒收、清理暂存目录，并保护已有完好缓存优雅回退。"""
    v20_tree, _ = _make_sample_bundle_bytes("2.0.0")
    v21_tree, _ = _make_sample_bundle_bytes("2.1.0")
    # 篡改 v2.1.0 资产包内 schema 文件 1 字节
    tampered_tree = dict(v21_tree)
    tampered_tree["bundles/2.1.0/pass_rate_model/pass_rate_schema.json"] += b" "

    cache_dir = tmp_path / "cache"
    m_v20 = Stage45MirrorSpec("good_v20", "https://v20.example.invalid", "static_root")
    res_init = sync_stage45_bundle(
        cache_dir=cache_dir,
        mirrors=[m_v20],
        include_public_defaults=False,
        fetcher=lambda u, _t: v20_tree[u.removeprefix("https://v20.example.invalid/")],
    )
    assert res_init.status == "downloaded"
    assert res_init.bundle_version == "2.0.0"

    m_bad = Stage45MirrorSpec("tampered_v21", "https://bad.example.invalid", "static_root")
    res_fb = sync_stage45_bundle(
        cache_dir=cache_dir,
        mirrors=[m_bad],
        include_public_defaults=False,
        allow_offline_cache=True,
        fetcher=lambda u, _t: tampered_tree[u.removeprefix("https://bad.example.invalid/")],
    )
    assert res_fb.status == "offline_cached"
    assert res_fb.bundle_version == "2.0.0"
    assert res_fb.mirror_errors and "校验失败" in res_fb.mirror_errors[0]["error"]
    # 确认没有残留 .staging_* 垃圾目录
    assert not list(cache_dir.glob(".staging_*"))
    # 若禁止离线回退，必须明确抛错
    with pytest.raises(RuntimeError, match="镜像同步失败"):
        sync_stage45_bundle(
            cache_dir=cache_dir,
            mirrors=[m_bad],
            include_public_defaults=False,
            allow_offline_cache=False,
            fetcher=lambda u, _t: tampered_tree[u.removeprefix("https://bad.example.invalid/")],
        )


@pytest.mark.parametrize(
    "bad_patch,err_match",
    [
        ({"contains_game_raw_assets": True}, "游戏原始数据"),
        ({"roster_upload_enabled": True}, "名册上传"),
        ({"latest_version": "../evil"}, "版本号"),
        ({"bundle_relpath": "../../etc"}, "路径穿越"),
    ],
)
def test_sync_blocks_compliance_violation_and_path_traversal(
    tmp_path: Path,
    bad_patch: dict[str, Any],
    err_match: str,
) -> None:
    """违规声明含游戏原数据/开启名册上传或路径穿越必须立即拦截。"""
    static_tree, _ = _make_sample_bundle_bytes("2.1.0")
    bad_latest = json.loads(static_tree["latest.json"].decode("utf-8"))
    bad_latest.update(bad_patch)
    bad_bytes = json.dumps(bad_latest).encode("utf-8")

    with pytest.raises(RuntimeError, match=err_match):
        sync_stage45_bundle(
            cache_dir=tmp_path / "cache",
            mirrors=[Stage45MirrorSpec("evil", "https://evil.example.invalid", "static_root")],
            include_public_defaults=False,
            allow_offline_cache=False,
            fetcher=lambda _u, _t: bad_bytes,
        )


def test_build_manifest_helper_roundtrip_with_sync(tmp_path: Path) -> None:
    """确认 sync 产出的本机目录与 build_stage45_bundle_manifest SHA-256 完全一致。"""
    static_tree, _ = _make_sample_bundle_bytes("2.1.0")
    res = sync_stage45_bundle(
        cache_dir=tmp_path / "cache",
        mirrors=[Stage45MirrorSpec("m", "https://m.example.invalid", "static_root")],
        include_public_defaults=False,
        fetcher=lambda u, _t: static_tree[u.removeprefix("https://m.example.invalid/")],
    )
    rebuilt = build_stage45_bundle_manifest(
        res.bundle_dir, bundle_version="2.1.0", created_at=res.manifest.created_at
    )
    assert rebuilt.files_sha256 == res.manifest.files_sha256
    assert compute_file_sha256(res.bundle_dir / "bundle_manifest.json") == (
        res.remote_index.manifest_sha256 if res.remote_index else ""
    )
