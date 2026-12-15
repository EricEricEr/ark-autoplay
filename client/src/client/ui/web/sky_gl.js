/**
 * sky_gl.js — WebGL 实时物理天空渲染引擎（瑞利/米氏散射 + 三层 FBM 流云 + 风场 + AOD/雨幕 + 深夜繁星）
 * 严格脱敏：仅消费纯光学物理参数，绝不接触地点/城市/名册。
 * 若宿主机无 WebGL 上下文，自动优雅回落至同色系 CSS 实时渐变（#sky-fallback）。
 */

const VERT_SRC = `
attribute vec2 aPos;
varying vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

const FRAG_SRC = `
precision highp float;
varying vec2 vUv;

uniform vec2  uRes;
uniform float uTime;
uniform float uSunElev;      // 太阳高度角（度 -90..90）
uniform float uSunAzim;      // 太阳方位角（度 0..360）
uniform float uCloudTotal;   // 总云量 0..1
uniform float uCloudLow;     // 低云量 0..1
uniform float uCloudMid;     // 中云量 0..1
uniform float uCloudHigh;    // 高云量 0..1
uniform vec2  uCloudOffset;  // 按风矢量逐帧积分的连续云层位移（风向变化绝不跳闪）
uniform float uAod;          // 气溶胶光学厚度 0.05..1.2
uniform float uRain;         // 阴雨强度 0..1
uniform float uRadiation;    // 归一太阳辐射 0..1
uniform float uDiffuseRatio; // 散射光占比 0..1
uniform float uHumidity;     // 相对湿度 0..1

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(vec2 p) {
  float v = 0.0;
  float amp = 0.5;
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 5; i++) {
    v += amp * noise(p);
    p = rot * p * 2.02 + vec2(17.1, 31.7);
    amp *= 0.5;
  }
  return v;
}

void main() {
  vec2 uv = vUv;
  float aspect = uRes.x / max(1.0, uRes.y);
  float y = clamp(uv.y, 0.0, 1.0);

  // 根据太阳高度角划分四大平滑光影相位：深夜 / 黎明黄昏 / 黄金时刻 / 正午晴昼
  float nightW  = 1.0 - smoothstep(-14.0, -2.0, uSunElev);
  float twiW    = smoothstep(-13.0, -1.5, uSunElev) * (1.0 - smoothstep(2.0, 18.0, uSunElev));
  float goldW   = smoothstep(-1.0, 7.0, uSunElev) * (1.0 - smoothstep(10.0, 28.0, uSunElev));
  float dayW    = smoothstep(12.0, 32.0, uSunElev);

  // 区分上午（偏紫蓝玫瑰黎明）与下午（偏暖橘桃红黄昏）
  float isEvening = smoothstep(160.0, 210.0, uSunAzim);

  // 1) 深夜色表（参考图左上：深靛夜空）
  vec3 nightZenith  = vec3(0.086, 0.114, 0.192);
  vec3 nightHorizon = vec3(0.165, 0.192, 0.285);

  // 2) 黎明/黄昏暮光色表（参考图中上 & 左下）
  vec3 dawnZenith   = vec3(0.155, 0.195, 0.345);
  vec3 dawnHorizon  = vec3(0.675, 0.435, 0.495);
  vec3 duskZenith   = vec3(0.285, 0.365, 0.545);
  vec3 duskHorizon  = vec3(0.835, 0.575, 0.485);
  vec3 twiZenith    = mix(dawnZenith, duskZenith, isEvening);
  vec3 twiHorizon   = mix(dawnHorizon, duskHorizon, isEvening);

  // 3) 黄金时刻过渡色表
  vec3 goldZenith   = mix(vec3(0.215, 0.385, 0.670), vec3(0.295, 0.420, 0.655), isEvening);
  vec3 goldHorizon  = mix(vec3(0.790, 0.720, 0.760), vec3(0.905, 0.715, 0.610), isEvening);

  // 4) 正午通透钴蓝晴空（参考图右上 & 右下）
  vec3 dayZenith    = vec3(0.215, 0.455, 0.805);
  vec3 dayHorizon   = vec3(0.715, 0.840, 0.960);

  // 合成清澈天顶/地平线色
  float wSum = max(0.001, nightW + twiW + goldW + dayW);
  vec3 zenithCol = (nightZenith * nightW + twiZenith * twiW + goldZenith * goldW + dayZenith * dayW) / wSum;
  vec3 horizCol  = (nightHorizon * nightW + twiHorizon * twiW + goldHorizon * goldW + dayHorizon * dayW) / wSum;

  // 阴雨与高云覆盖压低饱和度（参考图中下：雾蓝灰天幕）
  float overcastAmt = clamp(uCloudTotal * 0.72 + uRain * 0.65, 0.0, 1.0);
  vec3 rainDayZen = vec3(0.390, 0.455, 0.545);
  vec3 rainDayHor = vec3(0.585, 0.635, 0.695);
  vec3 rainNightZen = vec3(0.115, 0.135, 0.175);
  vec3 rainNightHor = vec3(0.195, 0.215, 0.255);
  vec3 rainZen = mix(rainDayZen, rainNightZen, nightW);
  vec3 rainHor = mix(rainDayHor, rainNightHor, nightW);

  zenithCol = mix(zenithCol, rainZen, overcastAmt * 0.76);
  horizCol  = mix(horizCol,  rainHor, overcastAmt * 0.78);

  // 垂直大气瑞利渐变
  float gradPow = mix(0.62, 0.82, overcastAmt);
  vec3 col = mix(horizCol, zenithCol, pow(y, gradPow));

  // 中空过渡柔和霞带（黎明与黄昏时最显）
  float band = exp(-pow((y - 0.34) * 3.1, 2.0)) * (twiW * 0.85 + goldW * 0.45) * (1.0 - overcastAmt * 0.75);
  vec3 bandCol = mix(vec3(0.54, 0.38, 0.56), vec3(0.84, 0.56, 0.50), isEvening);
  col = mix(col, bandCol, band * 0.34);

  // 太阳圆盘与米氏大气散射光晕（水平位置由方位角连续映射）
  float sunX = clamp(0.16 + 0.68 * ((uSunAzim - 65.0) / 230.0), 0.14, 0.86);
  float sunY = clamp(0.08 + 0.78 * (clamp(uSunElev, -10.0, 72.0) / 72.0), 0.05, 0.88);
  vec2 sunUv = vec2(sunX, sunY);
  vec2 dSun = (uv - sunUv) * vec2(aspect, 1.0);
  float sunDist = length(dSun);

  float sunVis = smoothstep(-8.0, 6.0, uSunElev) * (1.0 - overcastAmt * 0.84);
  float directClarity = clamp(0.45 + 0.55 * uRadiation, 0.25, 1.15) * (1.0 - uDiffuseRatio * 0.35);
  float mieSpread = mix(3.5, 1.45, clamp(uAod * 0.72 + uDiffuseRatio * 0.25 + uHumidity * 0.16, 0.0, 1.0));
  float mieGlow = exp(-sunDist * mieSpread) * (0.40 + 0.16 * uDiffuseRatio) * sunVis;
  float sunCore = exp(-sunDist * 14.0) * 0.58 * sunVis * directClarity * (1.0 - uCloudTotal * 0.58);

  vec3 sunTint = mix(vec3(1.00, 0.74, 0.56), vec3(0.98, 0.99, 1.00), dayW);
  col += sunTint * (mieGlow + sunCore);

  // 空气质量 AOD 与水汽湿度联合驱动地平线柔光薄雾层
  float moistureMist = clamp((uHumidity - 0.55) * 0.42, 0.0, 0.22) * (1.0 - nightW * 0.45);
  float hazeFactor = clamp((uAod - 0.12) * 0.85 + moistureMist, 0.0, 0.58) * exp(-y * 2.8);
  vec3 hazeCol = mix(vec3(0.77, 0.78, 0.79), vec3(0.22, 0.24, 0.30), nightW);
  hazeCol = mix(hazeCol, vec3(0.76, 0.72, 0.67), clamp(uAod * 0.9, 0.0, 1.0));
  col = mix(col, hazeCol, hazeFactor);

  // 三层风驱动 FBM 柔光流云（积分位移保证风向/风速渐变时云层零跳变）
  vec2 drift = uCloudOffset;
  vec2 cloudUvHigh = vec2(uv.x * aspect * 1.45, uv.y * 2.15) + drift * 0.55;
  vec2 cloudUvLow  = vec2(uv.x * aspect * 2.35, uv.y * 3.10) + drift * 1.15;

  float nHigh = fbm(cloudUvHigh);
  float nLow  = fbm(cloudUvLow);

  float cHighMask = smoothstep(0.62 - uCloudHigh * 0.38, 0.88, nHigh) * (0.28 + 0.55 * uCloudHigh);
  float cLowMask  = smoothstep(0.64 - (uCloudLow * 0.6 + uCloudMid * 0.4) * 0.46, 0.86, nLow)
                  * clamp(uCloudTotal * 0.95, 0.0, 1.0);
  float horizonFade = smoothstep(0.02, 0.28, y) * (1.0 - smoothstep(0.88, 1.04, y) * 0.25);
  float cloudMask = clamp((cHighMask * 0.55 + cLowMask * 0.85) * horizonFade, 0.0, 0.88);

  vec3 cloudLit = mix(vec3(0.96, 0.98, 1.00), vec3(0.96, 0.73, 0.64), twiW + goldW * 0.6);
  vec3 cloudDark = mix(vec3(0.62, 0.69, 0.78), vec3(0.17, 0.20, 0.30), nightW);
  cloudLit = mix(cloudLit, vec3(0.55, 0.60, 0.67), uRain * 0.72);
  cloudLit = mix(cloudLit, vec3(0.24, 0.28, 0.40), nightW);

  float sunLightOnCloud = clamp(0.45 + 0.55 * exp(-sunDist * 1.9), 0.0, 1.0);
  vec3 cloudCol = mix(cloudDark, cloudLit, sunLightOnCloud * (1.0 - uRain * 0.55));
  col = mix(col, cloudCol, cloudMask * 0.68);

  // 深夜晴空微星（仅在太阳落至地平线下且云量较低处显现）
  float starVis = smoothstep(-5.0, -16.0, uSunElev) * (1.0 - cloudMask * 0.92) * smoothstep(0.22, 0.68, y);
  if (starVis > 0.01) {
    vec2 sGrid = floor(uv * vec2(aspect * 155.0, 155.0));
    float rnd = hash21(sGrid);
    if (rnd > 0.992) {
      vec2 cellUv = fract(uv * vec2(aspect * 155.0, 155.0)) - 0.5;
      float d = length(cellUv);
      float twinkle = 0.62 + 0.38 * sin(uTime * (1.2 + fract(rnd * 91.7) * 2.4) + rnd * 100.0);
      float star = smoothstep(0.28, 0.02, d) * twinkle * starVis;
      col += vec3(0.86, 0.91, 1.00) * star * 0.85;
    }
  }

  // 细微大气抖动防 8-bit 色带
  col += (hash21(gl_FragCoord.xy + fract(uTime)) - 0.5) * (1.5 / 255.0);

  gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

function lerpAngleDeg(cur, target, factor) {
  const diff = ((((target - cur) % 360) + 540) % 360) - 180;
  return (cur + diff * factor + 360) % 360;
}

export class SkyRenderer {
  constructor(canvas, fallbackEl) {
    this.canvas = canvas;
    this.fallbackEl = fallbackEl;
    this.gl = null;
    this.program = null;
    this.uniforms = {};
    this.startTs = performance.now();
    this.lastFrameMs = this.startTs;
    this.rafId = 0;
    this.tauSec = 3.2; // 默认自然环境慢过渡时间常数（约 8~10 秒无痕演变）
    this.cloudOffsetX = 0.0;
    this.cloudOffsetY = 0.0;

    this.cur = {
      sunElev: 45.0,
      sunAzim: 180.0,
      cloudTotal: 0.08,
      cloudLow: 0.04,
      cloudMid: 0.04,
      cloudHigh: 0.12,
      windSpeed: 2.4,
      windDir: 235.0,
      aod: 0.10,
      rain: 0.0,
      radiation: 0.88,
      diffuseRatio: 0.18,
      humidity: 0.42,
    };
    this.target = { ...this.cur };
    this._initWebGL();
  }

  _initWebGL() {
    if (!this.canvas) return;
    const gl =
      this.canvas.getContext("webgl", { alpha: false, antialias: false, powerPreference: "low-power" }) ||
      this.canvas.getContext("experimental-webgl");
    if (!gl) {
      this.canvas.style.opacity = "0";
      return;
    }
    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        gl.deleteShader(sh);
        return null;
      }
      return sh;
    };
    const vs = compile(gl.VERTEX_SHADER, VERT_SRC);
    const fs = compile(gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) {
      this.canvas.style.opacity = "0";
      return;
    }
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      this.canvas.style.opacity = "0";
      return;
    }

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
      gl.STATIC_DRAW
    );
    const loc = gl.getAttribLocation(prog, "aPos");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    gl.useProgram(prog);
    this.gl = gl;
    this.program = prog;
    for (const name of [
      "uRes",
      "uTime",
      "uSunElev",
      "uSunAzim",
      "uCloudTotal",
      "uCloudLow",
      "uCloudMid",
      "uCloudHigh",
      "uCloudOffset",
      "uAod",
      "uRain",
      "uRadiation",
      "uDiffuseRatio",
      "uHumidity",
    ]) {
      this.uniforms[name] = gl.getUniformLocation(prog, name);
    }

    this._resize();
    window.addEventListener("resize", () => this._resize());
    this._loop();
  }

  _resize() {
    if (!this.gl || !this.canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.gl.viewport(0, 0, w, h);
    }
  }

  setState(skyState, options = false) {
    if (!skyState) return;
    const instant = typeof options === "boolean" ? options : Boolean(options?.instant);
    const mode = typeof options === "object" && options?.mode ? options.mode : "ambient";
    // 拖动时间滑块时快速跟手（0.22s），真实时间/天气变化时缓慢自然过渡（3.2s）
    this.tauSec = mode === "scrub" ? 0.22 : 3.2;

    this.target = {
      sunElev: Number(skyState.sun_elevation_deg ?? 35),
      sunAzim: Number(skyState.sun_azimuth_deg ?? 180),
      cloudTotal: Number(skyState.cloud_total ?? 0.08),
      cloudLow: Number(skyState.cloud_low ?? 0.04),
      cloudMid: Number(skyState.cloud_mid ?? 0.04),
      cloudHigh: Number(skyState.cloud_high ?? 0.12),
      windSpeed: Number(skyState.wind_speed_ms ?? 2.4),
      windDir: Number(skyState.wind_dir_deg ?? 235),
      aod: Number(skyState.aod ?? 0.10),
      rain: Number(skyState.rain_intensity ?? 0.0),
      radiation: Number(skyState.radiation_norm ?? 0.8),
      diffuseRatio: Number(skyState.diffuse_ratio ?? 0.25),
      humidity: Number(skyState.humidity ?? 0.45),
    };
    if (instant) {
      this.cur = { ...this.target };
    }
    this._updateCssFallback(this.target);
    if (instant) this._drawFrame(performance.now());
  }

  _updateCssFallback(s) {
    if (!this.fallbackEl) return;
    let grad = "linear-gradient(180deg, #3774cc 0%, #73aae8 58%, #b9d9f7 100%)";
    if (s.sunElev < -10) {
      grad = "linear-gradient(180deg, #161d31 0%, #202840 60%, #2d344e 100%)";
    } else if (s.rain > 0.35 || s.cloudTotal > 0.8) {
      grad = "linear-gradient(180deg, #64748b 0%, #8694a8 60%, #a3aebc 100%)";
    } else if (s.sunElev < 14) {
      grad =
        s.sunAzim > 180
          ? "linear-gradient(180deg, #475d8c 0%, #997d94 56%, #d9997e 100%)"
          : "linear-gradient(180deg, #273258 0%, #644f79 56%, #b26f78 100%)";
    }
    this.fallbackEl.style.background = grad;
  }

  _drawFrame(nowMs) {
    if (!this.gl) return;
    const gl = this.gl;
    const u = this.uniforms;
    const dt = Math.min(0.1, Math.max(0.001, (nowMs - this.lastFrameMs) * 0.001));
    this.lastFrameMs = nowMs;
    const tSec = (nowMs - this.startTs) * 0.001;
    const factor = 1.0 - Math.exp(-dt / Math.max(0.05, this.tauSec));

    for (const k of Object.keys(this.cur)) {
      if (k === "sunAzim" || k === "windDir") {
        this.cur[k] = lerpAngleDeg(this.cur[k], this.target[k], factor);
      } else {
        this.cur[k] += (this.target[k] - this.cur[k]) * factor;
      }
    }

    const rad = (this.cur.windDir * Math.PI) / 180.0;
    const spd = Math.max(0.5, Math.min(12.0, this.cur.windSpeed));
    this.cloudOffsetX += Math.cos(rad) * spd * 0.0030 * dt;
    this.cloudOffsetY += Math.sin(rad) * spd * 0.0013 * dt;

    gl.uniform2f(u.uRes, this.canvas.width, this.canvas.height);
    gl.uniform1f(u.uTime, tSec);
    gl.uniform1f(u.uSunElev, this.cur.sunElev);
    gl.uniform1f(u.uSunAzim, this.cur.sunAzim);
    gl.uniform1f(u.uCloudTotal, this.cur.cloudTotal);
    gl.uniform1f(u.uCloudLow, this.cur.cloudLow);
    gl.uniform1f(u.uCloudMid, this.cur.cloudMid);
    gl.uniform1f(u.uCloudHigh, this.cur.cloudHigh);
    gl.uniform2f(u.uCloudOffset, this.cloudOffsetX, this.cloudOffsetY);
    gl.uniform1f(u.uAod, this.cur.aod);
    gl.uniform1f(u.uRain, this.cur.rain);
    gl.uniform1f(u.uRadiation, this.cur.radiation);
    gl.uniform1f(u.uDiffuseRatio, this.cur.diffuseRatio);
    gl.uniform1f(u.uHumidity, this.cur.humidity);

    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  _loop() {
    const tick = (nowMs) => {
      if (!document.hidden) {
        this._drawFrame(nowMs);
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }
}
