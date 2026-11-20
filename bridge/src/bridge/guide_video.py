"""攻略视频的来源索引、公开分P下载和完整解码；推断标签与真实操作日志分开。"""

from __future__ import annotations

import argparse
import base64
import errno
import hashlib
import json
import math
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from collections.abc import Callable

from bridge.data_paths import data_path

CATALOG_SCHEMA = "guide_video_catalog/1"
SOURCE_SCHEMA = "guide_video_source/1"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 Chrome/130.0.0.0 Safari/537.36"
)
# Bilibili is a domestic source in this workflow. Keep its API and CDN
# requests off ambient proxy settings; this does not use cookies or bypass
# access controls.
BILIBILI_DIRECT_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({})
)


def digest(path: Path) -> str:
    """原件与帧分别校验，防止标注落到另一版本视频上。"""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path: Path, value: Any) -> None:
    """复用既有原子写入器，重试Windows短暂共享冲突，避免状态读取中断任务。"""
    from bridge.collector.storage import write_json as atomic_write_json

    atomic_write_json(path, value)


def read_rows(path: Path) -> list[dict[str, Any]]:
    """完整读取索引，不对局数或动作数截断。"""
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def video_identity(url: str) -> dict[str, Any]:
    """合集按分P区分；其他来源也保留，暂不自动下载。"""
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme not in ("http", "https"):
        return {
            "platform": "unsupported",
            "canonical_url": url,
            "reason": "invalid_url",
        }
    match = re.fullmatch(r"/video/(BV[0-9A-Za-z]{10})/?", parsed.path)
    if parsed.hostname in ("www.bilibili.com", "bilibili.com") and match:
        values = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        pages = values.get("p", ["1"])
        if len(pages) != 1 or not re.fullmatch(r"[1-9][0-9]*", pages[0]):
            return {
                "platform": "unsupported",
                "canonical_url": url,
                "reason": "invalid_page",
            }
        bvid, page = match[1], int(pages[0])
        return {
            "platform": "bilibili",
            "bvid": bvid,
            "page": page,
            "canonical_url": f"https://www.bilibili.com/video/{bvid}?p={page}",
        }
    return {
        "platform": "unsupported",
        "canonical_url": urllib.parse.urlunsplit(parsed._replace(fragment="")),
        "reason": "no_downloader_for_source",
    }


def build_catalog(records: Path, out: Path) -> dict[str, Any]:
    """全量保留记录；重复视频合并下载身份，保留全部关卡及队伍关联。"""
    out = data_path(out, label="攻略视频索引位置")
    if out.exists():
        raise ValueError("索引输出目录已存在，请选择新目录")
    groups: dict[str, dict[str, Any]] = {}
    count = 0
    for record in read_rows(records):
        count += 1
        identity = video_identity(str(record.get("video_url") or ""))
        key = hashlib.sha256(identity["canonical_url"].encode()).hexdigest()[:24]
        if key not in groups:
            groups[key] = {
                "schema": CATALOG_SCHEMA,
                "video_id": key,
                **identity,
                "records": [],
                "license_status": "not_declared_by_index",
                "training_labels": "none",
            }
        groups[key]["records"].append(record)
    out.mkdir(parents=True)
    with (out / "catalog.jsonl").open("w", encoding="utf-8") as stream:
        for item in groups.values():
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    report = {
        "schema": CATALOG_SCHEMA,
        "input_sha256": digest(records),
        "records": count,
        "unique_video_parts": len(groups),
        "platforms": dict(Counter(item["platform"] for item in groups.values())),
        "multi_record_video_parts": sum(
            len(item["records"]) > 1 for item in groups.values()
        ),
        "record_associations_preserved": sum(
            len(item["records"]) for item in groups.values()
        ),
        "roster_note": (
            "索引只含队伍与技能线索；等级、专精、模组等级须从视频取证，不能猜填"
        ),
        "licenses_note": "公开可见及原创标记不等同于作者已授予训练或再分发许可",
    }
    write_json(out / "report.json", report)
    return report


def _json_request(endpoint: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """只调用已有公开视频源，不读取浏览器账号或Cookie。"""
    url = (
        "https://api.bilibili.com/"
        + endpoint
        + "?"
        + urllib.parse.urlencode(parameters)
    )
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Referer": "https://www.bilibili.com/"}
    )
    with BILIBILI_DIRECT_OPENER.open(request, timeout=30) as response:
        value = json.load(response)
    if value.get("code") != 0:
        raise ValueError(
            f"公开视频接口返回 {value.get('code')}: {value.get('message')}"
        )
    return value["data"]


def acquire(
    item: dict[str, Any], root: Path, *, write_guard: Callable[[], None] | None = None
) -> dict[str, Any]:
    """下载明确选中的一个公开视频分P；保留原件和完整来源，不绕过登录或付费限制。"""
    if write_guard:
        write_guard()
    root = data_path(root, label="攻略视频保存位置")
    if item.get("platform") != "bilibili":
        raise ValueError("该来源仅保留索引，当前下载入口只处理B站公开分P")
    identity = video_identity(item["canonical_url"])
    key = hashlib.sha256(identity["canonical_url"].encode()).hexdigest()[:24]
    if identity.get("platform") != "bilibili" or item.get("video_id") != key:
        raise ValueError("视频身份与规范链接不一致")
    directory = root / key
    directory.mkdir(parents=True, exist_ok=True)
    source_path, media = directory / "source.json", directory / "original.mp4"
    if source_path.exists() and media.exists():
        source = json.loads(source_path.read_text(encoding="utf-8"))
        if (
            source.get("download_complete")
            and source.get("video_id") == key
            and source.get("source", {}).get("canonical_url") == item["canonical_url"]
            and source.get("video_sha256") == digest(media)
        ):
            return source
        raise ValueError("已有原件与摘要不符，保留原件并停止该视频")
    if media.exists():
        raise ValueError("发现没有完整来源记录的原件，保留并停止该视频")
    view = _json_request("x/web-interface/view", {"bvid": identity["bvid"]})
    pages = [page for page in view.get("pages", []) if page["page"] == identity["page"]]
    if len(pages) != 1:
        raise ValueError("请求分P不存在，禁止回退下载第一P")
    page = pages[0]
    playback = _json_request(
        "x/player/playurl",
        {
            "bvid": identity["bvid"],
            "cid": page["cid"],
            "qn": 80,
            "fnval": 1,
            "fourk": 0,
        },
    )
    if not str(playback.get("format", "")).startswith("mp4"):
        playback = _json_request(
            "x/player/playurl",
            {
                "bvid": identity["bvid"],
                "cid": page["cid"],
                "qn": 32,
                "fnval": 1,
                "fourk": 0,
            },
        )
    streams = playback.get("durl") or []
    if len(streams) != 1 or not str(playback.get("format", "")).startswith("mp4"):
        raise ValueError("当前分P未提供单文件公开MP4，保留索引，不拼接或绕过限制")
    stream = streams[0]
    expected_size = int(stream.get("size") or 0)
    if expected_size and shutil.disk_usage(directory).free < expected_size:
        raise OSError(errno.ENOSPC, "目标盘剩余空间不足以保存这份完整原片")
    parsed = urllib.parse.urlsplit(stream["url"])
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("无效媒体地址")
    temporary = directory / "original.mp4.part"
    if temporary.exists():
        raise ValueError("存在未完成下载，保留以供复核，请使用新的输出根重试")
    # Bilibili can return a stale primary CDN URL while a supplied mirror is
    # still valid. Try every public URL in order and record the selected one.
    stream_urls = [stream.get("url")] + list(stream.get("backup_url") or [])
    attempts: list[str] = []
    selected_url: str | None = None
    expected = 0
    actual = 0
    for index, stream_url in enumerate(stream_urls):
        if not stream_url:
            continue
        candidate = urllib.parse.urlsplit(stream_url)
        if candidate.scheme not in ("http", "https") or not candidate.hostname:
            attempts.append(f"candidate_{index}: invalid media URL")
            continue
        candidate_temporary = directory / f"original.mp4.part.{index}"
        if candidate_temporary.exists():
            attempts.append(f"candidate_{index}: existing partial preserved")
            continue
        request = urllib.request.Request(
            stream_url,
            headers={"User-Agent": USER_AGENT, "Referer": item["canonical_url"]},
        )
        try:
            if write_guard:
                write_guard()
            with (
                BILIBILI_DIRECT_OPENER.open(request, timeout=30) as response,
                candidate_temporary.open("xb") as output,
            ):
                expected = int(response.headers.get("Content-Length") or 0)
                while block := response.read(1024 * 1024):
                    if write_guard:
                        write_guard()
                    output.write(block)
            actual = candidate_temporary.stat().st_size
            if (expected and actual != expected) or (
                stream.get("size") and actual != stream["size"]
            ):
                attempts.append(
                    f"candidate_{index}: length mismatch expected={expected or stream.get('size') or 0} actual={actual}"
                )
                continue
            candidate_temporary.replace(temporary)
            selected_url = stream_url
            break
        except Exception as exc:
            if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                raise
            attempts.append(f"candidate_{index}: {type(exc).__name__}: {exc}")
            # Keep partials for diagnosis; another mirror may still succeed.
    if selected_url is None:
        raise ValueError("所有公开媒体地址均失败；" + " | ".join(attempts))
    if write_guard:
        write_guard()
    source = {
        "schema": SOURCE_SCHEMA,
        "dataset": "guide_video",
        "video_id": key,
        "source": item,
        "view": view,
        "page": page,
        "playback": {k: playback.get(k) for k in ("format", "quality", "timelength")},
        "media_url_host": urllib.parse.urlsplit(selected_url).netloc,
        "media_url_attempts": attempts,
        "video_sha256": digest(temporary),
        "bytes": actual,
        "download_complete": True,
        "downloaded_at": datetime.now(UTC).isoformat(),
        "labels": "unannotated",
        "license_status": item.get("license_status", "unknown"),
    }
    temporary.replace(media)
    write_json(source_path, source)
    return source


def extract_frames(directory: Path, *, sample_fps: float = 2.0) -> dict[str, Any]:
    """顺序解码整部视频并保存带原始时间戳的分析帧；采样频率不改变视频原件。"""
    import cv2

    directory = data_path(directory, label="视频分析位置")
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("分析采样频率必须为正数")
    source = json.loads((directory / "source.json").read_text(encoding="utf-8"))
    media = directory / "original.mp4"
    if not source.get("download_complete") or digest(media) != source["video_sha256"]:
        raise ValueError("原件不完整或摘要变化")
    analysis = directory / f"analysis-{sample_fps:g}fps"
    if analysis.exists():
        raise ValueError("分析目录已存在，请保留已有资料并使用另一分析采样频率或新目录")
    frames = analysis / "frames"
    frames.mkdir(parents=True)
    capture = cv2.VideoCapture(str(media))
    if not capture.isOpened():
        raise ValueError("无法打开视频原件")
    nominal_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    decoded = sampled = 0
    next_ms = 0.0
    previous_ms = -1.0
    last_ms = 0.0
    manifest = []
    try:
        with (analysis / "frames.jsonl").open("w", encoding="utf-8") as output:
            while True:
                okay, frame = capture.read()
                if not okay:
                    break
                timestamp = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                if (
                    not math.isfinite(timestamp)
                    or timestamp < 0
                    or timestamp < previous_ms
                ):
                    raise ValueError("解码时间戳无效或倒退，禁止按固定帧率猜填")
                if decoded > 0 and timestamp == previous_ms:
                    raise ValueError("解码时间戳冻结，无法确认动作时序")
                previous_ms = last_ms = timestamp
                decoded += 1
                if timestamp + 1e-6 < next_ms:
                    continue
                next_ms = timestamp + 1000.0 / sample_fps
                name = f"frame-{decoded - 1:08d}.jpg"
                image_path = frames / name
                success, encoded = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 96]
                )
                if not success:
                    raise ValueError("视频帧编码失败")
                image_path.write_bytes(encoded.tobytes())
                row = {
                    "frame_id": decoded - 1,
                    "t_ms": round(timestamp, 3),
                    "path": f"frames/{name}",
                    "sha256": digest(image_path),
                    "width": int(frame.shape[1]),
                    "height": int(frame.shape[0]),
                }
                output.write(json.dumps(row) + "\n")
                manifest.append(row)
                sampled += 1
    finally:
        capture.release()
    complete = decoded > 0 and nominal_count > 0 and decoded == nominal_count
    report = {
        "schema": "guide_video_frames/1",
        "video_id": source["video_id"],
        "video_sha256": source["video_sha256"],
        "nominal_fps": fps,
        "nominal_frames": nominal_count,
        "decoded_frames": decoded,
        "last_t_ms": round(last_ms, 3),
        "analysis_fps": sample_fps,
        "analysis_frames": sampled,
        "complete_decode": complete,
        "timestamps": "decoder_pts_ms",
        "training_action_labels": 0,
    }
    write_json(analysis / "report.json", report)
    _contact_sheets(analysis, manifest)
    if not complete:
        raise ValueError("视频未完整解码，报告及已解码画面保留，不计完整对局")
    return report


def _contact_sheets(analysis: Path, rows: list[dict[str, Any]]) -> None:
    """生成开头、中段和结尾预览，便于直接核对练度、战斗与结算。"""
    from PIL import Image, ImageDraw

    if not rows:
        return
    indices = (
        sorted(
            {
                round(i * (len(rows) - 1) / min(35, len(rows) - 1))
                for i in range(min(36, len(rows)))
            }
        )
        if len(rows) > 1
        else [0]
    )
    cell_w, cell_h = 384, 240
    sheet = Image.new(
        "RGB", (cell_w * 4, cell_h * math.ceil(len(indices) / 4)), "#171717"
    )
    draw = ImageDraw.Draw(sheet)
    for slot, index in enumerate(indices):
        row = rows[index]
        with Image.open(analysis / row["path"]) as original:
            original.thumbnail((cell_w, cell_h - 22))
            x, y = (slot % 4) * cell_w, (slot // 4) * cell_h
            sheet.paste(original, (x, y + 22))
            draw.text(
                (x + 5, y + 4),
                f"f={row['frame_id']}  {row['t_ms'] / 1000:.3f}s",
                fill="white",
            )
    sheet.save(analysis / "contact-sheet.jpg", quality=92)


def run_windows_ocr(analysis: Path, *, scale: float = 2.0) -> None:
    """以Unicode命令调用既有Windows OCR；不修改脚本执行策略或系统设置。"""
    analysis = data_path(analysis, label="视频OCR分析位置")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("OCR缩放比例必须为正数")
    script = Path(__file__).with_name("guide_video_ocr.ps1")
    quoted = str(analysis).replace("'", "''")
    command = (
        "& {\n"
        + script.read_text(encoding="utf-8")
        + f"\n}} -Analysis '{quoted}' -Scale {scale}"
    )
    encoded = base64.b64encode(command.encode("utf-16-le")).decode("ascii")
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        check=True,
    )


def main(argv: list[str] | None = None) -> None:
    """按明确选中的视频执行；单个失败记账后继续，不启动全库批量下载。"""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    catalog = sub.add_parser("catalog")
    catalog.add_argument("--records", type=Path, required=True)
    catalog.add_argument("--out", type=Path, required=True)
    download = sub.add_parser("acquire")
    download.add_argument("--catalog", type=Path, required=True)
    download.add_argument("--root", type=Path, required=True)
    selection = download.add_mutually_exclusive_group(required=True)
    selection.add_argument("--bvid", action="append")
    selection.add_argument("--video-id", action="append")
    decode = sub.add_parser("extract")
    decode.add_argument("--directory", type=Path, required=True)
    decode.add_argument("--sample-fps", type=float, default=2.0)
    ocr = sub.add_parser("ocr")
    ocr.add_argument("--analysis", type=Path, required=True)
    ocr.add_argument("--scale", type=float, default=2.0)
    proposals = sub.add_parser("propose")
    proposals.add_argument("--analysis", type=Path, required=True)
    proposals.add_argument("--layout", type=Path, required=True)
    proposals.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "catalog":
        result = build_catalog(args.records, args.out)
    elif args.command == "extract":
        result = extract_frames(args.directory, sample_fps=args.sample_fps)
    elif args.command == "ocr":
        run_windows_ocr(args.analysis, scale=args.scale)
        result = json.loads(
            (args.analysis / "ocr-report.json").read_text(encoding="utf-8-sig")
        )
        if not result.get("recognized_frames"):
            raise ValueError("OCR未识别任何帧，错误材料已保留")
    elif args.command == "propose":
        from bridge.guide_video_annotations import propose_ocr

        result = propose_ocr(args.analysis, args.layout, args.out)
    else:
        key_name = "bvid" if args.bvid else "video_id"
        requested = set(args.bvid or args.video_id)
        selected = [
            item for item in read_rows(args.catalog) if item.get(key_name) in requested
        ]
        if not selected:
            raise ValueError("索引中没有选中的视频")
        # 按BV选择可能覆盖全部分P，调用者必须先查看完整候选清单。
        if requested != {item[key_name] for item in selected}:
            raise ValueError("部分选中的视频身份在索引中不存在")
        if args.bvid and any(
            sum(item["bvid"] == bvid for item in selected) > 1 for bvid in requested
        ):
            raise ValueError("选中的BV含多个分P，请用--video-id明确选择分P")
        root = data_path(args.root, label="攻略视频保存位置")
        root.mkdir(parents=True, exist_ok=True)
        previous = root / "acquisition.json"
        results = (
            json.loads(previous.read_text(encoding="utf-8"))["results"]
            if previous.exists()
            else []
        )
        run_results = []
        for item in selected:
            try:
                source = acquire(item, root)
                row = {
                    "video_id": item["video_id"],
                    "phase": "downloaded",
                    "bytes": source["bytes"],
                }
            except Exception as exc:
                row = {
                    "video_id": item["video_id"],
                    "phase": "failed",
                    "error": str(exc),
                }
            results.append(row)
            run_results.append(row)
            write_json(root / "acquisition.json", {"results": results})
            print(json.dumps(row, ensure_ascii=False), flush=True)
            time.sleep(0.5)
        result = {"results": run_results}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command == "acquire" and any(
        row["phase"] == "failed" for row in result["results"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
