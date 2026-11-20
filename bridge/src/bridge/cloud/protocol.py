"""云端报文与传输校验；不向其他地址转发身份凭据。"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from . import SERVER_VERSION


def encoded(value: Any) -> bytes:
    """稳定序列化，用于练度版本和批次内容身份。"""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def digest(value: Any) -> str:
    """返回完整内容摘要，不截断业务序列。"""
    return hashlib.sha256(encoded(value)).hexdigest()


def file_hash(path: Path) -> str:
    """流式校验大文件，避免把两天资料读入内存。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_id(value: str) -> str:
    """报文ID只能作为单个文件名或数据库标识。"""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("云端标识格式无效")
    return value


def endpoint(value: str) -> str:
    """正式通信要求HTTPS；仅回环地址允许本地HTTP验收。"""
    parts = urllib.parse.urlsplit(value.strip())
    if (
        parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or not parts.hostname
    ):
        raise ValueError("服务器地址不能含密码、查询参数或片段")
    try:
        loopback = ipaddress.ip_address(parts.hostname).is_loopback
    except ValueError:
        loopback = parts.hostname == "localhost"
    if parts.scheme != "https" and not (parts.scheme == "http" and loopback):
        raise ValueError("远程服务器须使用HTTPS地址")
    return value.strip().rstrip("/")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """服务器重定向不能把账号令牌带到另一个服务。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Transport:
    """只访问明确配置的服务；网络错误保留待上传资料。"""

    def __init__(self, url: str, token: str = "", *, timeout: float = 30):
        self.url, self.token, self.timeout = endpoint(url), token, timeout
        self.opener = urllib.request.build_opener(NoRedirect())

    def request(
        self,
        path: str,
        value: Any = None,
        *,
        raw: bytes | None = None,
        method: str = "POST",
    ) -> Any:
        """JSON与分块二进制共用身份验证，拒绝重定向。"""
        payload = (
            raw if raw is not None else encoded(value) if value is not None else None
        )
        headers = {
            "User-Agent": f"ArkCollector/{SERVER_VERSION}",
            "Content-Type": "application/octet-stream"
            if raw is not None
            else "application/json",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(
            self.url + path, data=payload, headers=headers, method=method
        )
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise RuntimeError(
                f"云端请求未确认（HTTP {error.code}），资料保留，可重试"
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise RuntimeError("暂时无法连接云端，资料保留，可重试") from error
