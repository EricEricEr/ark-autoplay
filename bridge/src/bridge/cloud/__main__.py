"""维护者本地配置、导入作业、启动服务和取回资料；不自动连接生产服务器。"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import secrets
import urllib.request
from pathlib import Path

from bridge.collector.storage import read_json, write_json
from bridge.data_paths import data_path

from . import SERVER_VERSION
from .httpd import CHUNK_BYTES, CloudHTTPServer, configure_tls
from .protocol import Transport, file_hash, safe_id
from .store import CloudStore


def pull(url: str, token: str, output: Path) -> list[str]:
    """逐批断点取回、校验、刷盘后确认；已有主存储文件不盲目覆盖。"""
    output = data_path(output, label="主存储接收位置")
    output.mkdir(parents=True, exist_ok=True)
    transport = Transport(url, token)
    received = []
    for batch in transport.request("/v1/admin/batches", method="GET")["batches"]:
        batch_id = safe_id(batch["id"])
        directory = output / batch["dataset"]
        directory.mkdir(exist_ok=True)
        final = directory / f"{batch_id}.zip"
        partial = final.with_suffix(".part")
        if final.exists():
            if file_hash(final) != batch["hash"]:
                raise ValueError("已有主存储文件校验不符，原件保留")
        else:
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {
                "Authorization": f"Bearer {token}",
                "User-Agent": f"ArkCollector/{SERVER_VERSION}",
            }
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(
                transport.url + f"/v1/admin/batches/{batch_id}", headers=headers
            )
            with transport.opener.open(request, timeout=30) as response:
                if offset and response.status != 206:
                    raise ValueError("服务器未确认断点位置")
                with partial.open("ab") as stream:
                    while chunk := response.read(CHUNK_BYTES):
                        stream.write(chunk)
                    stream.flush()
                    os.fsync(stream.fileno())
            if (
                partial.stat().st_size != batch["bytes"]
                or file_hash(partial) != batch["hash"]
            ):
                raise ValueError("取回资料尚未完整，保留断点")
            partial.replace(final)
        transport.request(
            f"/v1/admin/batches/{batch_id}/retrieved", {"sha256": batch["hash"]}
        )
        received.append(batch_id)
    return received


def main(argv=None):
    """配置和资料位置均由维护者显式指定。"""
    parser = argparse.ArgumentParser(description="方舟采集云端服务")
    parser.add_argument(
        "operation",
        choices=(
            "init",
            "serve",
            "import",
            "import-stages",
            "baseline",
            "stats",
            "cleanup",
            "pull",
        ),
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--stages", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--url")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--token-env", default="ARK_CLOUD_ADMIN_TOKEN")
    args = parser.parse_args(argv)
    if args.operation == "pull":
        if not args.url or not args.out or not os.environ.get(args.token_env):
            parser.error("取回须提供--url、--out和指定环境变量中的维护者凭据")
        result = {"received": pull(args.url, os.environ[args.token_env], args.out)}
    elif args.operation == "init":
        if not args.config or not args.data_dir:
            parser.error("初始化须指定--config和--data-dir")
        if args.config.exists():
            parser.error("配置已存在，保留原配置")
        write_json(
            args.config,
            {
                "data_dir": str(data_path(args.data_dir)),
                "host": "127.0.0.1",
                "port": 8765,
                "enrollment_key": secrets.token_urlsafe(32),
                "admin_token": secrets.token_urlsafe(32),
                "certificate": "",
                "private_key": "",
            },
        )
        result = {"configured": True}
    else:
        if not args.config:
            parser.error("须指定--config")
        config = read_json(args.config)
        store = CloudStore(
            Path(config["data_dir"]),
            enrollment_key=config["enrollment_key"],
            admin_token=config["admin_token"],
        )
        if args.operation == "import":
            if not args.queue:
                parser.error("导入须指定--queue")
            if args.queue.name.endswith((".jsonl", ".jsonl.gz")):
                open_stream = gzip.open if args.queue.suffix == ".gz" else open
                with open_stream(args.queue, "rt", encoding="utf-8-sig") as stream:
                    result = store.import_catalog(
                        json.loads(line) for line in stream if line.strip()
                    )
            else:
                document = read_json(args.queue)
                entries = (
                    document.get("jobs") if isinstance(document, dict) else document
                )
                if not isinstance(entries, list):
                    parser.error("云端目录须为包含完整source与maa_job的作业队列JSON")
                result = store.import_catalog(entries)
        elif args.operation == "import-stages":
            if not args.stages:
                parser.error("导入关卡目录须指定--stages")
            if args.stages.name.endswith((".jsonl", ".jsonl.gz")):
                open_stream = gzip.open if args.stages.suffix == ".gz" else open
                with open_stream(args.stages, "rt", encoding="utf-8-sig") as stream:
                    result = store.import_stages(
                        json.loads(line) for line in stream if line.strip()
                    )
            else:
                entries = read_json(args.stages)
                if not isinstance(entries, list):
                    parser.error("关卡目录须为列表或JSONL，每项含stage_id与code")
                result = store.import_stages(entries)
        elif args.operation == "baseline":
            if not args.baseline:
                parser.error("基线须指定--baseline")
            store.seed_counts(read_json(args.baseline))
            result = {"confirmed": True}
        elif args.operation == "stats":
            result = store.stats()
        elif args.operation == "cleanup":
            result = {"purged": store.cleanup()}
        else:
            host = config.get("host", "127.0.0.1")
            if host not in ("127.0.0.1", "::1", "localhost") and not config.get(
                "certificate"
            ):
                parser.error("对外监听须先配置HTTPS证书；本机验收可使用回环地址")
            server = CloudHTTPServer((host, int(config.get("port", 8765))), store)
            if config.get("certificate"):
                configure_tls(server, config["certificate"], config["private_key"])
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
