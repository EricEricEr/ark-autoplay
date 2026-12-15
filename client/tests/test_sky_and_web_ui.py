"""WebGL 实时物理天空服务、隐私开关与本地回环 Web UI 安全单测。"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from client.risk_notice import RiskNoticeStore
from client.ui.app import ClientAppController
from client.ui.sky_service import SKY_WEATHER_PRIVACY_NOTICE, SkyService, compute_solar_position
from client.ui.web_server import LocalClientWebServer


def test_sky_service_default_offline_privacy_and_solar_cycle(tmp_path: Path) -> None:
    """默认关闭实时天气定位（零外网请求），前台脱敏绝不暴露经纬度或城市，昼夜太阳高度正确。"""
    fetched_urls: list[str] = []

    def _forbidden_fetcher(url: str, _timeout: float) -> dict[str, Any]:
        fetched_urls.append(url)
        raise AssertionError(f"默认关闭时严禁发起任何网络请求: {url}")

    tz8 = timezone(timedelta(hours=8))
    fixed_dt = datetime(2026, 6, 21, 13, 0, 0, tzinfo=tz8)
    svc = SkyService(
        prefs_path=tmp_path / "sky_prefs.json",
        json_fetcher=_forbidden_fetcher,
        now_fn=lambda: fixed_dt,
    )

    assert svc.prefs.live_weather_enabled is False
    noon = svc.get_render_state(minute_override=13 * 60)
    night = svc.get_render_state(minute_override=23 * 60)
    dawn = svc.get_render_state(minute_override=6 * 60)

    assert fetched_urls == []
    assert noon["is_live_weather"] is False
    assert noon["sun_elevation_deg"] > 40.0
    assert noon["suggested_surface_theme"] == "light"
    assert night["sun_elevation_deg"] < -10.0
    assert night["suggested_surface_theme"] == "dark"
    assert -15.0 < dawn["sun_elevation_deg"] < 25.0
    assert "默认关闭" in noon["privacy_notice"]
    assert noon["privacy_notice"] == SKY_WEATHER_PRIVACY_NOTICE

    # 严格隐私核验：前台渲染状态绝不含经纬度、城市名或 IP 字段
    for forbidden_key in ("latitude", "longitude", "city", "region", "ip", "location"):
        assert forbidden_key not in noon
        assert forbidden_key not in noon["prefs"]


def test_sky_service_opt_in_silent_weather_and_redacted_output(tmp_path: Path) -> None:
    """用户在设置中手动开启后才后台静默读取 Open-Meteo，前台仍不显示地点文字。"""
    called: list[str] = []

    def _mock_fetcher(url: str, _timeout: float) -> dict[str, Any]:
        called.append(url)
        if "ipwho.is" in url:
            return {"latitude": 39.90, "longitude": 116.40, "city": "SecretCity"}
        if "air-quality-api.open-meteo.com" in url:
            return {"current": {"us_aqi": 120, "aerosol_optical_depth": 0.55}}
        if "api.open-meteo.com" in url:
            return {
                "current": {
                    "cloud_cover": 92,
                    "cloud_cover_low": 88,
                    "cloud_cover_mid": 76,
                    "cloud_cover_high": 40,
                    "wind_speed_10m": 25.2,
                    "wind_direction_10m": 180,
                    "weather_code": 63,
                },
                "hourly": {"visibility": [4500]},
            }
        if "air-quality-api.open-meteo.com" in url:
            return {"current": {"us_aqi": 120, "aerosol_optical_depth": 0.55}}
        return {}

    tz8 = timezone(timedelta(hours=8))
    svc = SkyService(
        prefs_path=tmp_path / "sky_prefs.json",
        json_fetcher=_mock_fetcher,
        now_fn=lambda: datetime(2026, 10, 29, 13, 0, 0, tzinfo=tz8),
    )
    svc.update_prefs({"live_weather_enabled": True, "notice_acknowledged": True})
    st = svc.get_render_state()

    assert st["is_live_weather"] is True
    assert any("open-meteo.com" in u for u in called)
    assert st["cloud_total"] == pytest.approx(0.92, abs=1e-3)
    assert st["rain_intensity"] > 0.5
    assert st["aod"] == pytest.approx(0.55, abs=1e-3)
    assert st["suggested_surface_theme"] == "dark"  # 正午大雨阴天自动切深色玻璃
    # 城市名绝不得泄露进返回 JSON
    assert "SecretCity" not in json.dumps(st, ensure_ascii=False)

    # 校验正午与深夜太阳高度辅助函数
    e_noon, _ = compute_solar_position(
        latitude=35.0,
        longitude=120.0,
        local_dt=datetime(2026, 6, 21, 12, 0, tzinfo=tz8),
        utc_offset_hours=8.0,
        minute_override=12 * 60,
    )
    assert e_noon > 65.0


def test_local_web_server_security_token_and_api_flow(tmp_path: Path) -> None:
    """校验仅绑定 127.0.0.1、会话令牌防跨站、风险告知守门与天空/路径穿越防护。"""
    ctrl = ClientAppController(
        risk_store=RiskNoticeStore(tmp_path / "risk.json"),
        data_dir=tmp_path / "data",
    )
    sky = SkyService(prefs_path=tmp_path / "sky_prefs.json")

    with pytest.raises(ValueError, match="回环"):
        LocalClientWebServer(ctrl, sky_service=sky, host="0.0.0.0")

    srv = LocalClientWebServer(ctrl, sky_service=sky, host="127.0.0.1", port=0)
    url = srv.start()
    try:
        # 1) 根 HTML 正常返回且已注入一次性会话令牌
        with urllib.request.urlopen(url, timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert srv.token in html
            assert "__ARK_SESSION_TOKEN__" not in html
            assert "sky-time-slider" not in html

        # 2) 无令牌访问 API 必须 403 拒绝
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{url}api/state", timeout=5)
        assert exc_info.value.code == 403

        # 3) 静态路径穿越必须拦截
        with pytest.raises(urllib.error.HTTPError) as exc_trav:
            urllib.request.urlopen(f"{url}../app.py", timeout=5)
        assert exc_trav.value.code in (403, 404)

        def _req(
            path: str, method: str = "GET", payload: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            headers = {"X-Ark-Token": srv.token, "Content-Type": "application/json"}
            data = json.dumps(payload).encode("utf-8") if payload is not None else None
            r = urllib.request.Request(
                f"{url}{path.lstrip('/')}", data=data, headers=headers, method=method
            )
            with urllib.request.urlopen(r, timeout=5) as resp:
                return json.loads(resp.read().decode("utf-8"))

        st0 = _req("/api/state")
        assert st0["risk_accepted"] is False
        assert st0["zero_maacore"]["zero_maacore_verified"] is True
        assert st0["sky"]["prefs"]["live_weather_enabled"] is False

        # 4) 确认风险告知
        acc = _req("/api/risk/accept", method="POST", payload={})
        assert acc["ok"] is True
        assert _req("/api/state")["risk_accepted"] is True

        # 5) 切换主题与 24h 时间滑块预览
        up = _req(
            "/api/sky/prefs",
            method="POST",
            payload={"theme_mode": "light", "manual_weather": "rain"},
        )
        assert up["sky"]["prefs"]["theme_mode"] == "light"
        assert up["sky"]["rain_intensity"] > 0.5

        prev = _req("/api/sky/state?minute=1380")
        assert prev["sky"]["is_preview_time"] is True
        assert prev["sky"]["time_label"] == "23:00"
    finally:
        srv.stop()


def test_sky_continuous_second_solar_hourly_interp_and_hysteresis(tmp_path: Path) -> None:
    """验证秒级连续太阳演进、小时级气象序列分钟线性插值与随天空滞回防抖。"""
    tz8 = timezone(timedelta(hours=8))
    clock = [datetime(2026, 6, 21, 13, 30, 0, tzinfo=tz8)]

    def _fake_fetch(url: str, _timeout: float) -> dict[str, Any]:
        if "ipwho.is" in url:
            return {"latitude": 31.23, "longitude": 121.47}
        if "air-quality-api.open-meteo.com" in url:
            return {"current": {"us_aqi": 42, "aerosol_optical_depth": 0.22}}
        if "api.open-meteo.com" in url:
            vis = [10000.0] * 24
            vis[13] = 12000.0
            vis[14] = 20000.0
            direct = [0.0] * 24
            direct[13] = 600.0
            direct[14] = 400.0
            diffuse = [0.0] * 24
            diffuse[13] = 200.0
            diffuse[14] = 200.0
            shortwave = [d + f for d, f in zip(direct, diffuse, strict=True)]
            return {
                "current": {
                    "cloud_cover": 20,
                    "cloud_cover_low": 10,
                    "cloud_cover_mid": 15,
                    "cloud_cover_high": 25,
                    "wind_speed_10m": 10.8,
                    "wind_direction_10m": 355.0,
                    "relative_humidity_2m": 64.0,
                    "weather_code": 1,
                },
                "hourly": {
                    "visibility": vis,
                    "direct_radiation": direct,
                    "diffuse_radiation": diffuse,
                    "shortwave_radiation": shortwave,
                },
            }
        raise AssertionError(f"unexpected url: {url}")

    svc = SkyService(
        prefs_path=tmp_path / "sky_prefs.json",
        json_fetcher=_fake_fetch,
        now_fn=lambda: clock[0],
    )
    svc.update_prefs({"live_weather_enabled": True, "notice_acknowledged": True})

    st_a = svc.get_render_state()
    # 13:30 位于 hourly[13]=12km 与 hourly[14]=20km 正中 -> 16.0 km（绝非 hourly[0]=10km）
    assert st_a["visibility_km"] == pytest.approx(16.0, abs=0.05)
    # 13:30 direct=500, diffuse=200, shortwave=700 -> diffuse_ratio=200/700≈0.2857
    assert st_a["diffuse_ratio"] == pytest.approx(200.0 / 700.0, abs=0.01)
    assert st_a["radiation_norm"] == pytest.approx(700.0 / 850.0, abs=0.01)
    assert st_a["humidity"] == pytest.approx(0.64, abs=0.01)
    assert st_a["suggested_surface_theme"] == "light"

    # 同一分钟内前进 45 秒：实时太阳高度角/方位角必须连续微调而非整分钟截断
    clock[0] = datetime(2026, 6, 21, 13, 30, 45, tzinfo=tz8)
    st_b = svc.get_render_state()
    assert (
        st_b["sun_elevation_deg"] != st_a["sun_elevation_deg"]
        or st_b["sun_azimuth_deg"] != st_a["sun_azimuth_deg"]
    )
    assert st_b["visibility_km"] > st_a["visibility_km"]

    # 滞回防抖：从正午 light 缓降至临界带（17:40, 亮度介于 0.42~0.48）仍保持 light 不乱闪
    clock[0] = datetime(2026, 6, 21, 17, 40, 0, tzinfo=tz8)
    st_c = svc.get_render_state()
    assert 11.5 < st_c["sun_elevation_deg"] < 16.0
    assert 0.42 < st_c["sky_luminance"] < 0.48
    assert st_c["suggested_surface_theme"] == "light"

    # 继续落至黄昏低阈值以下才平滑切回 dark
    clock[0] = datetime(2026, 6, 21, 18, 25, 0, tzinfo=tz8)
    st_d = svc.get_render_state()
    assert st_d["suggested_surface_theme"] == "dark"


def test_clear_bundled_dll_motw_removes_zone_identifier(tmp_path: Path) -> None:
    """在 Windows NTFS 上模拟浏览器下载附加 Zone.Identifier 流后可被静默清理。"""
    import os

    from client.ui.web_window import clear_bundled_dll_motw

    dll = tmp_path / "pythonnet" / "runtime" / "Python.Runtime.dll"
    dll.parent.mkdir(parents=True)
    dll.write_bytes(b"stub-dll")
    if os.name == "nt":
        ads = f"{dll}:Zone.Identifier"
        with open(ads, "w", encoding="utf-8") as fh:
            fh.write("[ZoneTransfer]\r\nZoneId=3\r\n")
        assert os.path.exists(ads)
        cleared = clear_bundled_dll_motw(tmp_path)
        assert cleared == 1
        assert not os.path.exists(ads)
    else:
        assert clear_bundled_dll_motw(tmp_path) == 0
