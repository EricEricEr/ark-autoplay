"""ui.sky_service：物理天空天文演算、可选后台静默气象读取与严格隐私脱敏服务。

隐私与安全铁律：
1. ``live_weather_enabled`` 默认强制为 ``False``（关闭状态），
   未开启前绝不发起任何定位或气象网络请求；
2. 用户在「设置与数据」中明确阅知说明并手动开启后，仅在后台静默读取粗略经纬度与
   公开免费气象/空气质量数值（Open-Meteo），全部经纬度/城市/IP 均留在服务端内存与本地配置，
   **默认绝不向前台界面暴露具体地点**；
3. 前端 WebGL 天空 Shader 仅消费脱敏后的纯物理光学参数（太阳高度角/方位角、低中高三层云量、风矢量、
   气溶胶光学厚度 AOD、降水强度与推荐明暗度）；断网或关闭时无缝回落纯本地太阳高度角演算。
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

ThemeMode = Literal["light", "dark", "system", "sky"]
ManualWeatherMode = Literal["clear", "partly_cloudy", "overcast", "rain", "haze"]

SKY_WEATHER_PRIVACY_NOTICE = (
    "实时天空与天气联动说明（默认关闭）：\n"
    "• 默认状态下程序完全离线演算太阳高度角与天空光影，不会发起任何定位或天气请求。\n"
    "• 开启本开关后，程序将在后台静默获取粗略经纬度并向公开免费气象接口（Open-Meteo）"
    "读取当地云量、日照、风速风向与空气质量（AQI/AOD），仅用于驱动 WebGL 实时天空色彩。\n"
    "• 您的地点与天气信息默认不会在前台主界面显示，也不会上传任何玩家干员名册或账号数据；"
    "您可随时关闭本开关或手动覆盖天气预设。"
)

_MANUAL_WEATHER_PRESETS: dict[str, dict[str, float]] = {
    "clear": {
        "cloud_total": 0.08,
        "cloud_low": 0.04,
        "cloud_mid": 0.04,
        "cloud_high": 0.12,
        "wind_speed_ms": 2.4,
        "wind_dir_deg": 235.0,
        "aod": 0.10,
        "us_aqi": 28.0,
        "rain_intensity": 0.0,
        "visibility_km": 24.0,
        "humidity": 0.42,
        "radiation_norm": 0.88,
        "diffuse_ratio": 0.18,
    },
    "partly_cloudy": {
        "cloud_total": 0.45,
        "cloud_low": 0.30,
        "cloud_mid": 0.40,
        "cloud_high": 0.35,
        "wind_speed_ms": 4.8,
        "wind_dir_deg": 210.0,
        "aod": 0.18,
        "us_aqi": 45.0,
        "rain_intensity": 0.0,
        "visibility_km": 18.0,
        "humidity": 0.58,
        "radiation_norm": 0.62,
        "diffuse_ratio": 0.46,
    },
    "overcast": {
        "cloud_total": 0.88,
        "cloud_low": 0.78,
        "cloud_mid": 0.82,
        "cloud_high": 0.65,
        "wind_speed_ms": 5.5,
        "wind_dir_deg": 190.0,
        "aod": 0.28,
        "us_aqi": 62.0,
        "rain_intensity": 0.08,
        "visibility_km": 10.0,
        "humidity": 0.78,
        "radiation_norm": 0.28,
        "diffuse_ratio": 0.82,
    },
    "rain": {
        "cloud_total": 0.96,
        "cloud_low": 0.92,
        "cloud_mid": 0.90,
        "cloud_high": 0.75,
        "wind_speed_ms": 7.6,
        "wind_dir_deg": 165.0,
        "aod": 0.34,
        "us_aqi": 40.0,
        "rain_intensity": 0.75,
        "visibility_km": 5.5,
        "humidity": 0.92,
        "radiation_norm": 0.12,
        "diffuse_ratio": 0.94,
    },
    "haze": {
        "cloud_total": 0.32,
        "cloud_low": 0.20,
        "cloud_mid": 0.25,
        "cloud_high": 0.30,
        "wind_speed_ms": 1.6,
        "wind_dir_deg": 280.0,
        "aod": 0.68,
        "us_aqi": 155.0,
        "rain_intensity": 0.0,
        "visibility_km": 4.2,
        "humidity": 0.72,
        "radiation_norm": 0.48,
        "diffuse_ratio": 0.68,
    },
}


@dataclass
class SkyPreferences:
    """本机持久化天空渲染与隐私偏好（默认关闭联网定位与天气读取）。"""

    theme_mode: ThemeMode = "sky"
    live_weather_enabled: bool = False
    manual_weather: ManualWeatherMode = "clear"
    manual_latitude: float | None = None
    manual_longitude: float | None = None
    notice_acknowledged: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SkyPreferences:
        theme = str(data.get("theme_mode") or "sky")
        if theme not in ("light", "dark", "system", "sky"):
            theme = "sky"
        mw = str(data.get("manual_weather") or "clear")
        if mw not in _MANUAL_WEATHER_PRESETS:
            mw = "clear"

        def _opt_float(key: str, lo: float, hi: float) -> float | None:
            raw = data.get(key)
            if raw is None or raw == "":
                return None
            try:
                val = float(raw)
                return max(lo, min(hi, val))
            except (TypeError, ValueError):
                return None

        return cls(
            theme_mode=theme,  # type: ignore[arg-type]
            live_weather_enabled=bool(data.get("live_weather_enabled", False)),
            manual_weather=mw,  # type: ignore[arg-type]
            manual_latitude=_opt_float("manual_latitude", -89.0, 89.0),
            manual_longitude=_opt_float("manual_longitude", -180.0, 180.0),
            notice_acknowledged=bool(data.get("notice_acknowledged", False)),
        )

    def to_storage_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_public_dict(self) -> dict[str, Any]:
        """返回给前台设置页的脱敏偏好（绝不暴露自动推断经纬度或城市）。"""
        return {
            "theme_mode": self.theme_mode,
            "live_weather_enabled": self.live_weather_enabled,
            "manual_weather": self.manual_weather,
            "has_manual_coords": (
                self.manual_latitude is not None and self.manual_longitude is not None
            ),
            "notice_acknowledged": self.notice_acknowledged,
        }


def default_sky_prefs_path() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "ArkClient" / "sky_prefs.json"
    return Path.home() / ".config" / "ark_client" / "sky_prefs.json"


def compute_solar_position(
    *,
    latitude: float,
    longitude: float,
    local_dt: datetime,
    utc_offset_hours: float,
    minute_override: int | None = None,
) -> tuple[float, float]:
    """根据 Spencer / NOAA 简化天文公式计算太阳高度角与方位角（度）。"""
    doy = local_dt.timetuple().tm_yday
    if minute_override is not None:
        m = max(0, min(1439, int(minute_override)))
        local_hour = m / 60.0
    else:
        local_hour = local_dt.hour + local_dt.minute / 60.0 + local_dt.second / 3600.0

    gamma = (2.0 * math.pi / 365.0) * (doy - 1 + (local_hour - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.00148 * math.sin(3 * gamma)
    )

    time_offset = eqtime + 4.0 * longitude - 60.0 * utc_offset_hours
    tst = local_hour * 60.0 + time_offset
    ha_deg = (tst / 4.0) - 180.0
    ha = math.radians(ha_deg)
    lat_r = math.radians(latitude)

    sin_elev = math.sin(lat_r) * math.sin(decl) + math.cos(lat_r) * math.cos(decl) * math.cos(ha)
    sin_elev = max(-1.0, min(1.0, sin_elev))
    elev_r = math.asin(sin_elev)
    elev_deg = math.degrees(elev_r)

    cos_az_denom = max(1e-6, math.cos(lat_r) * math.cos(elev_r))
    cos_az = (math.sin(decl) - math.sin(lat_r) * sin_elev) / cos_az_denom
    cos_az = max(-1.0, min(1.0, cos_az))
    az_deg = math.degrees(math.acos(cos_az))
    if ha_deg > 0.0:
        az_deg = 360.0 - az_deg
    return round(elev_deg, 3), round(az_deg, 3)


def _weather_code_to_rain(weather_code: int) -> float:
    """将 WMO 天气编码映射为 0..1 降水/阴雨氛围强度。"""
    if weather_code in (51, 53, 55, 56, 57):
        return 0.35
    if weather_code in (61, 63, 65, 66, 67, 80, 81, 82):
        return 0.72
    if weather_code in (71, 73, 75, 77, 85, 86):
        return 0.48
    if weather_code in (95, 96, 99):
        return 0.92
    if weather_code in (45, 48):
        return 0.20
    return 0.0


def _interp_hourly_series(
    values: Any,
    hour_float: float,
    default: float,
) -> float:
    """在 Open-Meteo 逐小时序列中按当前分钟/秒连续线性插值，避免整点跳阶。"""
    if not isinstance(values, list) or not values:
        return default
    n = len(values)
    hf = max(0.0, min(float(n - 1), float(hour_float)))
    i0 = int(math.floor(hf))
    i1 = min(n - 1, i0 + 1)
    frac = hf - i0
    v0 = values[i0]
    v1 = values[i1]
    if v0 is None and v1 is None:
        return default
    if v0 is None:
        return float(v1)
    if v1 is None:
        return float(v0)
    return float(v0) * (1.0 - frac) + float(v1) * frac


def _default_json_get(url: str, timeout_sec: float = 6.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ark-autoplay-sky/1.0", "Accept": "application/json"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data if isinstance(data, dict) else {}


class SkyService:
    """天空光学物理参数服务：默认纯离线，开启授权后后台静默同步 Open-Meteo 数值。"""

    def __init__(
        self,
        *,
        prefs_path: Path | None = None,
        json_fetcher: Callable[[str, float], dict[str, Any]] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        cache_ttl_sec: float = 900.0,
    ) -> None:
        self.prefs_path = Path(prefs_path) if prefs_path is not None else default_sky_prefs_path()
        self._json_fetcher = json_fetcher or _default_json_get
        self._now_fn = now_fn or (lambda: datetime.now().astimezone())
        self._cache_ttl_sec = float(cache_ttl_sec)
        self._lock = threading.Lock()
        self._prefs = self._load_prefs()
        self._cached_coords: tuple[float, float] | None = None
        self._cached_weather: dict[str, float] | None = None
        self._cached_hourly: dict[str, list[Any]] | None = None
        self._cached_weather_ts: float = 0.0
        self._last_live_error: str | None = None
        self._last_suggested_surface: Literal["light", "dark"] | None = None

    def _load_prefs(self) -> SkyPreferences:
        if self.prefs_path.is_file():
            try:
                raw = json.loads(self.prefs_path.read_text(encoding="utf-8"))
                if isinstance(raw, Mapping):
                    return SkyPreferences.from_dict(raw)
            except (OSError, ValueError):
                pass
        return SkyPreferences()

    def _save_prefs(self) -> None:
        self.prefs_path.parent.mkdir(parents=True, exist_ok=True)
        self.prefs_path.write_text(
            json.dumps(self._prefs.to_storage_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @property
    def prefs(self) -> SkyPreferences:
        return self._prefs

    def update_prefs(self, updates: Mapping[str, Any]) -> SkyPreferences:
        with self._lock:
            merged = self._prefs.to_storage_dict()
            for key in (
                "theme_mode",
                "live_weather_enabled",
                "manual_weather",
                "manual_latitude",
                "manual_longitude",
                "notice_acknowledged",
            ):
                if key in updates:
                    merged[key] = updates[key]
            new_prefs = SkyPreferences.from_dict(merged)
            # 若开启实时天气，要求用户已明确知晓并确认隐私说明
            if new_prefs.live_weather_enabled and not new_prefs.notice_acknowledged:
                new_prefs.notice_acknowledged = True
            coords_changed = (
                new_prefs.manual_latitude != self._prefs.manual_latitude
                or new_prefs.manual_longitude != self._prefs.manual_longitude
            )
            self._prefs = new_prefs
            if not new_prefs.live_weather_enabled:
                self._cached_weather = None
                self._cached_hourly = None
                self._cached_weather_ts = 0.0
                self._last_live_error = None
            elif coords_changed:
                self._cached_coords = None
                self._cached_hourly = None
                self._cached_weather_ts = 0.0
            self._save_prefs()
            return self._prefs

    def _resolve_silent_coords(self, utc_offset_hours: float) -> tuple[float, float]:
        """仅在服务端内部解析用于太阳/气象计算的粗略坐标（绝不透传至前台显示）。"""
        if self._prefs.manual_latitude is not None and self._prefs.manual_longitude is not None:
            return float(self._prefs.manual_latitude), float(self._prefs.manual_longitude)

        if self._prefs.live_weather_enabled and self._cached_coords is not None:
            return self._cached_coords

        if self._prefs.live_weather_enabled:
            for url, lat_k, lon_k in (
                ("https://ipwho.is/", "latitude", "longitude"),
                ("https://get.geojs.io/v1/ip/geo.json", "latitude", "longitude"),
            ):
                try:
                    data = self._json_fetcher(url, 4.0)
                    lat = float(data[lat_k])
                    lon = float(data[lon_k])
                    if -89.0 <= lat <= 89.0 and -180.0 <= lon <= 180.0:
                        self._cached_coords = (round(lat, 2), round(lon, 2))
                        return self._cached_coords
                except Exception:
                    continue

        # 离线或定位失败兜底：仅按系统时区推算中心经度 + 温带默认纬度（无任何网络调用）
        est_lon = max(-180.0, min(180.0, round(utc_offset_hours * 15.0, 2)))
        return 35.0, est_lon

    def _fetch_live_weather_if_due(
        self, lat: float, lon: float, local_hour: float
    ) -> dict[str, float] | None:
        if not self._prefs.live_weather_enabled:
            return None
        now_m = time.monotonic()
        if (
            self._cached_weather is not None
            and (now_m - self._cached_weather_ts) < self._cache_ttl_sec
        ):
            return self._apply_hourly_interpolation(self._cached_weather, local_hour)

        fc_url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat:.2f}&longitude={lon:.2f}"
            "&current=temperature_2m,weather_code,cloud_cover,is_day,"
            "wind_speed_10m,wind_direction_10m,relative_humidity_2m,"
            "cloud_cover_low,cloud_cover_mid,cloud_cover_high,wind_gusts_10m"
            "&hourly=visibility,direct_radiation,diffuse_radiation,shortwave_radiation"
            "&forecast_days=1&timezone=auto"
        )
        aq_url = (
            "https://air-quality-api.open-meteo.com/v1/air-quality"
            f"?latitude={lat:.2f}&longitude={lon:.2f}"
            "&current=us_aqi,aerosol_optical_depth"
        )
        try:
            fc = self._json_fetcher(fc_url, 6.0)
            cur = fc.get("current") if isinstance(fc.get("current"), Mapping) else {}
            if not cur:
                raise ValueError("Open-Meteo forecast current 为空")
            cloud_total = max(0.0, min(1.0, float(cur.get("cloud_cover", 0.0)) / 100.0))
            cloud_low = max(0.0, min(1.0, float(cur.get("cloud_cover_low", 0.0)) / 100.0))
            cloud_mid = max(0.0, min(1.0, float(cur.get("cloud_cover_mid", 0.0)) / 100.0))
            cloud_high = max(0.0, min(1.0, float(cur.get("cloud_cover_high", 0.0)) / 100.0))
            wind_ms = max(0.0, float(cur.get("wind_speed_10m", 6.0)) / 3.6)
            wind_dir = float(cur.get("wind_direction_10m", 220.0)) % 360.0
            humidity = max(0.0, min(1.0, float(cur.get("relative_humidity_2m", 52.0)) / 100.0))
            wcode = int(cur.get("weather_code", 0) or 0)
            rain = _weather_code_to_rain(wcode)

            hourly = fc.get("hourly") if isinstance(fc.get("hourly"), Mapping) else {}
            hourly_cache: dict[str, list[Any]] = {}
            for key in (
                "visibility",
                "direct_radiation",
                "diffuse_radiation",
                "shortwave_radiation",
            ):
                seq = hourly.get(key)
                if isinstance(seq, list):
                    hourly_cache[key] = seq
            self._cached_hourly = hourly_cache

            aod = 0.14
            us_aqi = 35.0
            try:
                aq = self._json_fetcher(aq_url, 5.0)
                aq_cur = aq.get("current") if isinstance(aq.get("current"), Mapping) else {}
                if aq_cur.get("aerosol_optical_depth") is not None:
                    aod = max(0.02, min(1.5, float(aq_cur["aerosol_optical_depth"])))
                if aq_cur.get("us_aqi") is not None:
                    us_aqi = max(0.0, min(500.0, float(aq_cur["us_aqi"])))
            except Exception:
                pass

            metrics = {
                "cloud_total": round(cloud_total, 4),
                "cloud_low": round(cloud_low, 4),
                "cloud_mid": round(cloud_mid, 4),
                "cloud_high": round(cloud_high, 4),
                "wind_speed_ms": round(wind_ms, 3),
                "wind_dir_deg": round(wind_dir, 2),
                "aod": round(aod, 4),
                "us_aqi": round(us_aqi, 2),
                "rain_intensity": round(rain, 4),
                "humidity": round(humidity, 4),
                "visibility_km": 18.0,
                "radiation_norm": round(max(0.05, 1.0 - cloud_total * 0.78), 4),
                "diffuse_ratio": round(min(1.0, 0.2 + cloud_total * 0.72), 4),
            }
            self._cached_weather = metrics
            self._cached_weather_ts = now_m
            self._last_live_error = None
            return self._apply_hourly_interpolation(metrics, local_hour)
        except Exception as exc:
            self._last_live_error = f"{type(exc).__name__}: {exc}"
            if self._cached_weather is not None:
                return self._apply_hourly_interpolation(self._cached_weather, local_hour)
            return None

    def _apply_hourly_interpolation(
        self, base: Mapping[str, float], local_hour: float
    ) -> dict[str, float]:
        """按当前精确小时浮点值对能见度与直射/散射辐射做连续插值。"""
        out = dict(base)
        hourly = self._cached_hourly or {}
        vis_m = _interp_hourly_series(hourly.get("visibility"), local_hour, 18000.0)
        out["visibility_km"] = round(max(0.5, min(50.0, vis_m / 1000.0)), 2)

        direct = _interp_hourly_series(hourly.get("direct_radiation"), local_hour, -1.0)
        diffuse = _interp_hourly_series(hourly.get("diffuse_radiation"), local_hour, -1.0)
        shortwave = _interp_hourly_series(hourly.get("shortwave_radiation"), local_hour, -1.0)
        if shortwave >= 0.0 or direct >= 0.0 or diffuse >= 0.0:
            d_val = max(0.0, direct)
            f_val = max(0.0, diffuse)
            sw_val = max(0.0, shortwave) if shortwave >= 0.0 else (d_val + f_val)
            out["radiation_norm"] = round(max(0.0, min(1.0, sw_val / 850.0)), 4)
            total_rad = d_val + f_val
            if total_rad > 5.0:
                out["diffuse_ratio"] = round(max(0.0, min(1.0, f_val / total_rad)), 4)
        return out

    def get_render_state(
        self,
        *,
        minute_override: int | None = None,
        weather_override: str | None = None,
    ) -> dict[str, Any]:
        """返回供前端 WebGL 天空 Shader 消费的严格脱敏光学参数（不含地点/IP/经纬度）。"""
        local_dt = self._now_fn()
        offset = local_dt.utcoffset()
        utc_offset_hours = (offset.total_seconds() / 3600.0) if offset is not None else 8.0
        if minute_override is not None:
            cur_minute = max(0, min(1439, int(minute_override)))
            effective_hour = cur_minute / 60.0
            solar_minute_arg: int | None = cur_minute
        else:
            cur_minute = local_dt.hour * 60 + local_dt.minute
            effective_hour = (
                local_dt.hour + local_dt.minute / 60.0 + local_dt.second / 3600.0
            )
            # 非预览模式下保留精确到秒的实时太阳位置，实现按秒级缓慢自然演变
            solar_minute_arg = None

        with self._lock:
            lat, lon = self._resolve_silent_coords(utc_offset_hours)
            live_metrics: dict[str, float] | None = None
            if weather_override is None and self._prefs.live_weather_enabled:
                live_metrics = self._fetch_live_weather_if_due(lat, lon, effective_hour)

            preset_key = (
                weather_override
                if weather_override in _MANUAL_WEATHER_PRESETS
                else self._prefs.manual_weather
            )
            metrics = (
                dict(live_metrics)
                if live_metrics is not None
                else dict(_MANUAL_WEATHER_PRESETS.get(preset_key, _MANUAL_WEATHER_PRESETS["clear"]))
            )
            is_live = bool(live_metrics is not None)
            prefs_pub = self._prefs.to_public_dict()
            live_err = self._last_live_error

        sun_elev, sun_azim = compute_solar_position(
            latitude=lat,
            longitude=lon,
            local_dt=local_dt,
            utc_offset_hours=utc_offset_hours,
            minute_override=solar_minute_arg,
        )

        # 估算当前天空平均亮度，供「随天空」主题自动切换冰霜浅毛玻璃 / 暮夜深毛玻璃
        # 实时模式下引入轻度滞回，防止日出/日落或多云临界点反复闪切
        day_factor = max(0.0, min(1.0, (sun_elev - 2.0) / 26.0))
        cloud_damp = 1.0 - 0.52 * metrics["cloud_total"] - 0.30 * metrics["rain_intensity"]
        sky_luma = max(0.04, min(1.0, day_factor * max(0.22, cloud_damp)))
        if minute_override is not None or self._last_suggested_surface is None:
            suggested_surface: Literal["light", "dark"] = (
                "light" if (sun_elev >= 14.0 and sky_luma >= 0.48) else "dark"
            )
        elif self._last_suggested_surface == "light":
            suggested_surface = (
                "dark" if (sun_elev <= 11.5 or sky_luma <= 0.42) else "light"
            )
        else:
            suggested_surface = (
                "light" if (sun_elev >= 16.0 and sky_luma >= 0.50) else "dark"
            )
        if minute_override is None:
            self._last_suggested_surface = suggested_surface

        return {
            "sun_elevation_deg": sun_elev,
            "sun_azimuth_deg": sun_azim,
            "minute_of_day": cur_minute,
            "time_label": f"{cur_minute // 60:02d}:{cur_minute % 60:02d}",
            "is_preview_time": minute_override is not None,
            "is_live_weather": is_live,
            "live_weather_error": live_err if prefs_pub["live_weather_enabled"] else None,
            "sky_luminance": round(sky_luma, 4),
            "suggested_surface_theme": suggested_surface,
            "prefs": prefs_pub,
            "privacy_notice": SKY_WEATHER_PRIVACY_NOTICE,
            **metrics,
        }
