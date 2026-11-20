"""采集云端HTTP入口；TLS可使用已有证书，测试仅绑定回环地址。"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import ssl
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import PROTOCOL, SERVER_VERSION
from .protocol import encoded, safe_id
from .store import CloudStore

CHUNK_BYTES = 1024 * 1024


class CloudHTTPServer(ThreadingHTTPServer):
    """连接线程由服务拥有；每个请求使用独立数据库事务。"""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], store: CloudStore):
        self.store = store
        super().__init__(address, Handler)

    def get_request(self):
        """在读取首行和TLS握手前设置连接超时，不影响战斗或资料长度。"""
        connection, address = super().get_request()
        connection.settimeout(30)
        return connection, address


class Handler(BaseHTTPRequestHandler):
    """身份验证和资料操作集中校验；请求日志不记录令牌及名册。"""

    def log_message(self, format, *args):
        return

    def do_GET(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch()

    def do_PUT(self):
        self.dispatch()

    def respond(self, value, code=200):
        payload = encoded({"schema": PROTOCOL, **value})
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def dispatch(self):
        """只接受已定义的操作，上传分块大小不限制整批资料长度。"""
        try:
            self.connection.settimeout(30)
            path = urlsplit(self.path).path.rstrip("/")
            store = self.server.store
            if self.command == "GET" and path in ("", "/progress.css", "/progress.js"):
                names = {
                    "": ("index.html", "text/html; charset=utf-8"),
                    "/progress.css": ("progress.css", "text/css; charset=utf-8"),
                    "/progress.js": ("progress.js", "text/javascript; charset=utf-8"),
                }
                name, content_type = names[path]
                payload = (Path(__file__).with_name("web") / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; frame-ancestors 'none'; "
                    "object-src 'none'; base-uri 'none'",
                )
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.command == "GET" and path == "/progress/data":
                self.respond(store.public_stats())
                return
            if self.command == "GET" and path == "/health":
                self.respond({"status": "ok", "version": SERVER_VERSION})
                return
            length = int(self.headers.get("Content-Length", 0))
            if length < 0 or (self.command == "PUT" and length > CHUNK_BYTES):
                raise ValueError("分块长度无效，可按块继续传输")
            if path == "/v1/register" and self.command == "POST":
                account = None
            else:
                account = store.authenticate(
                    self.headers.get("Authorization", "").removeprefix("Bearer ")
                )
            payload = self.rfile.read(length) if length else b""
            if len(payload) != length:
                raise ValueError("请求数据尚未完整")
            value = json.loads(payload) if payload and self.command != "PUT" else {}
            if path == "/v1/register" and self.command == "POST":
                result = store.register(value)
            elif path == "/v1/stats" and self.command == "GET":
                result = {"datasets": store.stats()}
            elif path.startswith("/v1/admin/"):
                if account != "admin":
                    raise PermissionError("需要维护者权限")
                parts = path.split("/")
                if path == "/v1/admin/batches" and self.command == "GET":
                    result = {"batches": store.received_batches()}
                elif path == "/v1/admin/baseline" and self.command == "POST":
                    store.seed_counts(value["rows"])
                    result = {"confirmed": True}
                elif (
                    len(parts) == 5 and parts[3] == "batches" and self.command == "GET"
                ):
                    self.download(store, safe_id(parts[4]))
                    return
                elif (
                    len(parts) == 6
                    and parts[3] == "batches"
                    and parts[5] == "retrieved"
                    and self.command == "POST"
                ):
                    result = store.acknowledge_retrieval(
                        safe_id(parts[4]), value["sha256"]
                    )
                else:
                    raise ValueError("未知管理操作")
            elif account == "admin":
                raise PermissionError("维护者凭据不能作为采集账号")
            elif path == "/v1/roster" and self.command == "POST":
                result = store.update_roster(account, value)
            elif path == "/v1/tasks" and self.command == "POST":
                result = store.tasks(account, value)
            elif path == "/v1/tasks/complete" and self.command == "POST":
                result = store.complete_tasks(account, value["tasks"])
            elif path == "/v1/tasks/release" and self.command == "POST":
                result = store.release_tasks(account)
            elif path == "/v1/uploads/begin" and self.command == "POST":
                result = store.begin_batch(account, value)
            elif path.startswith("/v1/uploads/"):
                parts = path.split("/")
                batch = safe_id(parts[3])
                if len(parts) == 5 and parts[4] == "commit" and self.command == "POST":
                    result = store.commit_batch(account, batch)
                elif len(parts) == 5 and self.command == "PUT":
                    result = store.append_chunk(account, batch, int(parts[4]), payload)
                else:
                    raise ValueError("未知上传操作")
            else:
                raise ValueError("未知云端操作")
            self.respond(result)
        except PermissionError:
            self.respond({"error": "访问凭据或权限无效"}, 403)
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
            self.respond({"error": "报文、版本、校验或操作无效"}, 400)
        except (OSError, RuntimeError, sqlite3.Error, zipfile.BadZipFile):
            with contextlib.suppress(OSError):
                self.respond({"error": "存储或连接暂不可用，资料未确认"}, 503)

    def download(self, store, batch):
        """维护者流式取回原包；不因下载开始而标记已安全取回。"""
        known = {row["id"] for row in store.received_batches()}
        if batch not in known:
            raise ValueError("没有可取回批次")
        path = store.batch_path(batch)
        offset = 0
        if self.headers.get("Range"):
            text = self.headers["Range"]
            if not text.startswith("bytes=") or not text.endswith("-"):
                raise ValueError("下载范围无效")
            offset = int(text[6:-1])
        size = path.stat().st_size
        if not 0 <= offset <= size:
            raise ValueError("下载范围无效")
        self.send_response(206 if offset else 200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Length", str(size - offset))
        self.send_header("Cache-Control", "no-store")
        if offset:
            self.send_header("Content-Range", f"bytes {offset}-{size - 1}/{size}")
        self.end_headers()
        with path.open("rb") as stream:
            stream.seek(offset)
            while chunk := stream.read(CHUNK_BYTES):
                self.wfile.write(chunk)


def configure_tls(server, certificate: str, key: str):
    """加载用户提供的证书；不申请新账号或修改系统证书。"""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(certificate, key)
    server.socket = context.wrap_socket(
        server.socket, server_side=True, do_handshake_on_connect=False
    )
