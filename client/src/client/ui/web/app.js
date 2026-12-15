import { SkyRenderer } from "/sky_gl.js";

const TOKEN = document.querySelector('meta[name="ark-session-token"]')?.content || "";
const VIEW_TITLES = {
  battle: { root: "自动作战", sub: { control: "作战控制台", logs: "运行日志", selfcheck: "环境自检" } },
  squad: { root: "配队推荐", sub: { default: "SquadBuilder v1" } },
  stage45: { root: "卡关建议", sub: { diagnose: "最小代价建议", evidence: "社区参考佐证", bundle: "资产包与名册" } },
  settings: { root: "设置与数据", sub: { default: "引导及隐私控制" } },
};

const state = {
  view: "battle",
  subtabs: { battle: "control", stage45: "diagnose" },
  themeMode: "sky",
  sky: null,
  previewMinute: null,
  app: null,
};

const skyRenderer = new SkyRenderer(
  document.getElementById("sky-gl"),
  document.getElementById("sky-fallback")
);

async function apiGet(path) {
  const res = await fetch(path, {
    headers: { "X-Ark-Token": TOKEN, Accept: "application/json" },
  });
  const data = await res.json();
  if (!res.ok || data.ok === false) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

async function apiPost(path, payload = {}) {
  const res = await fetch(path, {
    method: "POST",
    headers: {
      "X-Ark-Token": TOKEN,
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok || data.ok === false) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

function el(id) {
  return document.getElementById(id);
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function applySurfaceTheme() {
  let surface = "dark";
  if (state.themeMode === "light") {
    surface = "light";
  } else if (state.themeMode === "dark") {
    surface = "dark";
  } else if (state.themeMode === "system") {
    surface = window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  } else if (state.sky) {
    surface = state.sky.suggested_surface_theme === "light" ? "light" : "dark";
  }
  document.documentElement.setAttribute("data-surface", surface);

  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.theme === state.themeMode);
  });
}

function updateSkyDisplay(skyData, options = false) {
  if (!skyData) return;
  state.sky = skyData;
  skyRenderer.setState(skyData, options);
  applySurfaceTheme();

  // 严守隐私：右下角胶囊绝不展示地点/城市或具体气象文字，仅展示「天空/预览」与时间
  const slider = el("sky-time-slider");
  if (slider && document.activeElement !== slider) {
    slider.value = String(skyData.minute_of_day ?? 780);
  }
  el("dock-time-label").textContent = skyData.time_label || "13:00";
  el("dock-mode-label").textContent = skyData.is_preview_time ? "预览" : "天空";
  el("dock-dot").classList.toggle("live", Boolean(skyData.is_live_weather));

  if (skyData.prefs) {
    const liveOn = Boolean(skyData.prefs.live_weather_enabled);
    el("sky-live-toggle").checked = liveOn;
    el("sky-manual-weather").value = skyData.prefs.manual_weather || "clear";
    el("sky-live-tag").textContent = liveOn
      ? skyData.is_live_weather
        ? "已开启 · 后台静默实时联动"
        : "已开启 · 离线回退中"
      : "默认关闭 · 离线太阳演算";
    el("sky-live-tag").className = liveOn ? "pill-tag ok" : "pill-tag";
  }
  if (skyData.privacy_notice) {
    el("sky-privacy-notice-box").textContent = skyData.privacy_notice;
  }
}

function switchView(viewName) {
  state.view = viewName;
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === viewName);
  });
  document.querySelectorAll(".view").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `view-${viewName}`);
  });
  updateBreadcrumb();
}

function switchSubtab(group, subName) {
  state.subtabs[group] = subName;
  document
    .querySelectorAll(`.subtabs[data-subtab-group="${group}"] .subtab`)
    .forEach((b) => b.classList.toggle("active", b.dataset.subtab === subName));
  document
    .querySelectorAll(`[data-subview^="${group}:"]`)
    .forEach((v) => v.classList.toggle("active", v.dataset.subview === `${group}:${subName}`));
  updateBreadcrumb();
}

function updateBreadcrumb() {
  const info = VIEW_TITLES[state.view];
  if (!info) return;
  const subKey = state.subtabs[state.view] || "default";
  const subLabel = info.sub[subKey] || Object.values(info.sub)[0];
  el("breadcrumb").textContent = `${info.root} / ${subLabel}`;
}

const SUGGESTION_KIND_LABELS = {
  swap_owned_operator: "换入已有干员",
  borrow_support: "借用助战",
  upgrade_level: "提升等级",
  upgrade_elite: "提升精英化",
  upgrade_skill: "提升技能",
  upgrade_module: "开启模组",
  acquire_operator: "获取干员",
  reconfigure_squad: "调整编队",
};

const EVIDENCE_TIER_LABELS = {
  forgiving_balanced: "高容错常规队",
  standard: "常规作业",
  low_rarity: "低星通用队",
  compact_carry: "精简核心队",
  solo_stunt: "极限单核",
};

function renderAdviceReport(rep) {
  if (!rep) return;
  const probPct = `${(Number(rep.current_best_prob || 0) * 100).toFixed(1)}%`;
  el("kpi-s45-prob").textContent = probPct;
  el("kpi-s45-prob-sub").textContent = `关卡 ${rep.stage_code || rep.stage_id} · 可直接过关: ${
    rep.can_clear_now ? "是" : "否"
  }`;

  const sugs = rep.suggestions || [];
  el("s45-sug-count").textContent = `${sugs.length} 条建议`;
  if (sugs.length > 0) {
    const top = sugs[0];
    const lineup = top.to_state?.recommended_owned_lineup;
    el("kpi-s45-top").textContent = lineup
      ? `换入 ${lineup.length} 名已有干员`
      : `${top.operator_name || top.kind}`;
    el("kpi-s45-top-sub").textContent = `预期通关率 ${(Number(top.projected_prob || 0) * 100).toFixed(1)}%`;
  } else {
    el("kpi-s45-top").textContent = rep.can_clear_now ? "无需改动" : "暂无候选";
    el("kpi-s45-top-sub").textContent = "可补充名册或尝试开启助战";
  }

  el("kpi-s45-verdict").textContent = rep.confirmed_impossible ? "确认做不到" : "可优化过关";

  const sugBox = el("s45-suggestions");
  if (!sugs.length) {
    sugBox.innerHTML = `<div class="empty-state">当前名册与参考作业下暂无需要改动的项目。</div>`;
  } else {
    sugBox.innerHTML = sugs
      .map((s) => {
        const pct = Math.max(0, Math.min(100, Number(s.projected_prob || 0) * 100));
        const lineup = s.to_state?.recommended_owned_lineup;
        const lineupTag = lineup
          ? `<span class="pill-tag accent">整队换入: ${escapeHtml(lineup.join(" / "))}</span>`
          : "";
        const kindLabel = SUGGESTION_KIND_LABELS[s.kind] || s.kind || "优化建议";
        return `
          <div class="bar-row">
            <div class="bar-main">
              <div class="bar-title">
                <span>${escapeHtml(s.operator_name || kindLabel)}</span>
                <span class="pill-tag">${escapeHtml(kindLabel)}</span>
                ${lineupTag}
              </div>
              <div class="bar-desc">${escapeHtml(s.reason || "")}</div>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
            <div class="bar-pct">${pct.toFixed(1)}%</div>
            <span class="pill-tag">代价 ${Number(s.cost_score || 0).toFixed(2)}</span>
          </div>`;
      })
      .join("");
  }

  const evs = rep.community_evidence || [];
  const evBox = el("s45-evidence");
  if (!evs.length) {
    evBox.innerHTML = `<div class="empty-state">暂无参考作业条目。</div>`;
  } else {
    evBox.innerHTML = evs
      .map((e) => {
        const ratingPct = Math.max(0, Math.min(100, Number(e.rating_ratio || 0) * 100));
        const tierLabel = EVIDENCE_TIER_LABELS[e.tier_tag] || e.tier_tag || "常规作业";
        const badge = e.is_forgiving_balanced
          ? `<span class="pill-tag ok">高容错常规队</span>`
          : e.is_solo_stunt
          ? `<span class="pill-tag danger">1 人极限单核</span>`
          : `<span class="pill-tag">${escapeHtml(tierLabel)}</span>`;
        return `
          <div class="bar-row">
            <div class="bar-main">
              <div class="bar-title">
                <span>作业 #${escapeHtml(e.job_id)}（${Number(e.n_slots || 0)} 人）</span>
                ${badge}
              </div>
              <div class="bar-desc">${escapeHtml((e.lineup_names || []).join(" · "))}</div>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${ratingPct.toFixed(1)}%"></div></div>
            <div class="bar-pct">${ratingPct.toFixed(0)}%</div>
            <span class="pill-tag">赞 ${Number(e.like || 0)}</span>
          </div>`;
      })
      .join("");
  }
}

function renderSquadRecommendation(rec) {
  if (!rec) return;
  el("kpi-squad-count").textContent = `${rec.member_count} 人`;
  el("kpi-squad-tol").textContent = Number(rec.predicted_tolerance_score || 0).toFixed(3);

  const cov = rec.diversity_coverage || {};
  const covTxt = Object.entries(cov)
    .filter(([, v]) => Number(v) > 0)
    .map(([k, v]) => `${k}:${Math.round(Number(v) * 100)}%`)
    .join(" · ");
  el("squad-cov-tag").textContent = covTxt || "职能均衡";

  const box = el("squad-list");
  const members = rec.members || [];
  if (!members.length) {
    box.innerHTML = `<div class="empty-state">未生成推荐干员。</div>`;
    return;
  }
  box.innerHTML = members
    .map((m, idx) => {
      const pct = Math.max(4, Math.min(100, Number(m.predicted_compatibility || 0) * 100));
      const sup = m.is_support ? `<span class="pill-tag accent">助战</span>` : "";
      const mod = m.module_id
        ? `<span class="pill-tag">模组 Lv.${Number(m.module_stage || 1)}</span>`
        : "";
      return `
        <div class="bar-row">
          <div class="bar-main">
            <div class="bar-title">
              <span>${idx + 1}. ${escapeHtml(m.name || m.char_id)}</span>
              ${sup}
              <span class="pill-tag">技能 ${Number(m.skill_index || 0) + 1} (Lv.${Number(m.skill_level || 7)})</span>
              ${mod}
            </div>
            <div class="bar-desc">${escapeHtml(m.char_id || "")}</div>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
          <div class="bar-pct">${pct.toFixed(1)}%</div>
          <span class="pill-tag">适配</span>
        </div>`;
    })
    .join("");
}

function hydrateState(data) {
  state.app = data;

  // 独立运行环境徽标
  const zm = data.zero_maacore || {};
  const chip = el("runtime-status-chip");
  if (chip) {
    chip.textContent = zm.zero_maacore_verified
      ? "● 独立运行 · 纯视觉"
      : "● 运行环境异常";
  }

  // 风险告知模态框
  el("risk-ver-num").textContent = data.risk_notice_version || "1.0.0";
  el("risk-text-box").textContent = data.risk_notice_text || "";
  el("risk-status-tag").textContent = data.risk_accepted
    ? `已确认 v${data.risk_notice_version}`
    : "待确认";
  el("risk-status-tag").className = data.risk_accepted ? "pill-tag ok" : "pill-tag accent";
  el("risk-modal").classList.toggle("hidden", Boolean(data.risk_accepted));

  // 自动作战字段
  const b = data.battle || {};
  if (!el("battle-onnx").value && b.onnx_path) el("battle-onnx").value = b.onnx_path;
  el("kpi-battle-status").textContent = b.running ? "运行中" : "待命";
  el("kpi-ticks").textContent = String(b.ticks_count ?? 0);
  el("nav-battle-badge").textContent = b.running ? "运行" : "待命";
  el("nav-battle-badge").className = b.running ? "nav-badge running" : "nav-badge";
  el("btn-battle-start").disabled = Boolean(b.running);
  el("btn-battle-stop").disabled = !b.running;

  if (data.self_check?.sample_latency_ms != null) {
    el("kpi-latency").textContent = `${data.self_check.sample_latency_ms} ms`;
  }

  // 配队与名册
  const sq = data.squad || {};
  if (!el("squad-onnx").value && sq.squad_onnx_path) el("squad-onnx").value = sq.squad_onnx_path;
  if (sq.last_recommendation) renderSquadRecommendation(sq.last_recommendation);

  // Stage 4.5
  const s45 = data.stage45 || {};
  el("s45-bundle-tag").textContent = s45.loaded
    ? s45.last_sync?.bundle_version
      ? `v${s45.last_sync.bundle_version} 已验签`
      : "已加载"
    : "未加载";
  el("s45-bundle-tag").className = s45.loaded ? "pill-tag ok" : "pill-tag";
  el("s45-roster-tag").textContent = s45.roster_loaded ? `已导入 ${s45.roster_count} 名` : "未导入";
  el("s45-roster-tag").className = s45.roster_loaded ? "pill-tag ok" : "pill-tag";
  el("kpi-squad-roster").textContent = s45.roster_loaded ? `${s45.roster_count} 名干员` : "未导入";
  if (s45.last_advice) renderAdviceReport(s45.last_advice);

  // 数据引导与日志
  if (!el("boot-data-dir").value && data.data_dir) el("boot-data-dir").value = data.data_dir;
  el("boot-status-tag").textContent = data.bootstrap_ready ? "已就绪" : "未初始化";
  el("boot-status-tag").className = data.bootstrap_ready ? "pill-tag ok" : "pill-tag";
  el("log-output").textContent = (data.logs || []).length
    ? data.logs.join("\n")
    : "暂无运行记录。";

  // 天空与主题（首帧立即落定，之后全部按自然慢时间常数柔缓过渡）
  if (data.sky) {
    if (data.sky.prefs?.theme_mode) state.themeMode = data.sky.prefs.theme_mode;
    if (state.previewMinute === null) {
      updateSkyDisplay(data.sky, { instant: !state.sky, mode: "ambient" });
    }
  }
}

async function refreshState() {
  try {
    const data = await apiGet("/api/state");
    hydrateState(data);
  } catch (err) {
    el("log-output").textContent = `状态加载失败: ${err.message}`;
  }
}

let sliderTimer = 0;
async function fetchSkyPreview(minuteVal, weatherVal = null, options = { mode: "ambient" }) {
  const params = new URLSearchParams();
  if (minuteVal !== null && minuteVal !== undefined) params.set("minute", String(minuteVal));
  if (weatherVal) params.set("weather", weatherVal);
  const qs = params.toString();
  const data = await apiGet(`/api/sky/state${qs ? `?${qs}` : ""}`);
  updateSkyDisplay(data.sky, options);
}

// 暴露给无头视觉验证脚本的只读钩子（方便 6 联天空与主题场景精确验收）
window.__ARK_UI_DEBUG__ = {
  setPreview: async ({ minute, weather, theme, view }) => {
    if (view) switchView(view);
    if (theme) {
      state.themeMode = theme;
      applySurfaceTheme();
    }
    state.previewMinute = minute ?? null;
    await fetchSkyPreview(minute ?? null, weather ?? null, { instant: true });
    applySurfaceTheme();
    return { surface: document.documentElement.getAttribute("data-surface"), sky: state.sky };
  },
  dismissRiskForPreview: () => {
    el("risk-modal").classList.add("hidden");
  },
};

function bindEvents() {
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.addEventListener("click", () => switchView(b.dataset.view));
  });

  document.querySelectorAll(".subtabs[data-subtab-group]").forEach((bar) => {
    const grp = bar.dataset.subtabGroup;
    bar.querySelectorAll(".subtab").forEach((btn) => {
      btn.addEventListener("click", () => switchSubtab(grp, btn.dataset.subtab));
    });
  });

  // 四档主题切换
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.themeMode = btn.dataset.theme;
      applySurfaceTheme();
      try {
        await apiPost("/api/sky/prefs", { theme_mode: state.themeMode });
      } catch (_) {}
    });
  });

  // 右下角 24h 天空时间预览滑块 & 「现在」回归
  el("sky-time-slider").addEventListener("input", (e) => {
    const m = Number(e.target.value);
    state.previewMinute = m;
    el("dock-time-label").textContent = `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(
      m % 60
    ).padStart(2, "0")}`;
    el("dock-mode-label").textContent = "预览";
    clearTimeout(sliderTimer);
    sliderTimer = setTimeout(
      () => fetchSkyPreview(m, null, { mode: "scrub" }).catch(() => {}),
      30
    );
  });

  el("btn-sky-now").addEventListener("click", async () => {
    state.previewMinute = null;
    await fetchSkyPreview(null, null, { mode: "ambient" }).catch(() => {});
  });

  // 风险告知确认
  el("risk-agree-chk").addEventListener("change", (e) => {
    el("btn-risk-confirm").disabled = !e.target.checked;
  });
  el("btn-risk-confirm").addEventListener("click", async () => {
    await apiPost("/api/risk/accept", {});
    await refreshState();
  });
  el("btn-view-risk").addEventListener("click", () => {
    el("risk-modal").classList.remove("hidden");
  });

  // 原生文件/目录选择按钮
  document.querySelectorAll(".pick-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/dialog/pick", {
          kind: btn.dataset.pickKind,
          title: "选择路径",
        });
        if (res.picked) {
          const val = Array.isArray(res.picked) ? res.picked[0] : res.picked;
          if (val) el(btn.dataset.pickTarget).value = val;
        }
      } catch (err) {
        alert(err.message);
      }
    });
  });

  // 自动作战
  el("btn-battle-start").addEventListener("click", async () => {
    try {
      el("battle-msg").textContent = "正在启动作战调度…";
      await apiPost("/api/battle/start", {
        stage_code: el("battle-stage").value.trim(),
        onnx_path: el("battle-onnx").value.trim(),
        mumu_instance: Number(el("battle-mumu-idx").value || 0),
        adb_addr: el("battle-adb").value.trim(),
        enable_speedup: el("battle-speedup").checked,
        enable_adaptive_gate: el("battle-gate").checked,
        enable_action_cooldown: el("battle-cooldown").checked,
        enable_episodic_memory: el("battle-memory").checked,
      });
      el("battle-msg").textContent = "作战调度已在后台运行。";
      await refreshState();
    } catch (err) {
      el("battle-msg").textContent = `启动失败: ${err.message}`;
    }
  });
  el("btn-battle-stop").addEventListener("click", async () => {
    await apiPost("/api/battle/stop", {}).catch(() => {});
    el("battle-msg").textContent = "已发送停止信号。";
    await refreshState();
  });
  el("btn-refresh-logs").addEventListener("click", refreshState);
  el("btn-run-selfcheck").addEventListener("click", async () => {
    try {
      el("selfcheck-output").textContent = "正在检测本地运行环境与模型推理耗时…";
      const res = await apiPost("/api/self-check", {
        onnx_path: el("battle-onnx").value.trim(),
        squad_onnx_path: el("squad-onnx").value.trim(),
      });
      const r = res.report || {};
      const lines = [
        `运行环境隔离：${r.zero_maacore_verified ? "通过（独立轻量本地运行）" : "异常"}`,
        `作战策略模型：${r.onnx_loaded ? `已加载（${r.model_variant || "ONNX"}）` : `未加载${r.onnx_error ? `（${r.onnx_error}）` : ""}`}`,
        `CPU 单帧推理延迟：${r.sample_latency_ms != null ? `${r.sample_latency_ms} ms` : "--"}`,
        `配队推荐模型：${r.squad_builder_ready ? `已就绪（${r.squad_latency_ms ?? "--"} ms）` : "未配置（按需加载）"}`,
        `公开数据缓存目录：${r.data_dir || "--"}`,
        `风险声明版本：v${r.risk_notice_version || "1.0.0"}`,
      ];
      el("selfcheck-output").textContent = lines.join("\n");
      await refreshState();
    } catch (err) {
      el("selfcheck-output").textContent = `自检失败: ${err.message}`;
    }
  });

  // M2 配队推荐
  el("btn-squad-run").addEventListener("click", async () => {
    try {
      el("squad-msg").textContent = "正在计算 M2 自适应编队…";
      const res = await apiPost("/api/squad/recommend", {
        stage_code: el("squad-stage").value.trim(),
        squad_onnx_path: el("squad-onnx").value.trim(),
        min_slots: Number(el("squad-min-slots").value || 11),
      });
      renderSquadRecommendation(res.recommendation);
      el("squad-msg").textContent = "推荐编队已更新（请自行进关确认选阵）。";
      await refreshState();
    } catch (err) {
      el("squad-msg").textContent = `配队失败: ${err.message}`;
    }
  });

  // Stage 4.5 同步 / 加载 / 名册 / 建议
  const doSync = async () => {
    try {
      el("s45-msg").textContent = "正在多镜像同步并 SHA-256 验签…";
      el("s45-sync-status").textContent = "正在拉取 latest.json 与资产包…";
      const res = await apiPost("/api/stage45/sync", {
        custom_mirror_url: el("s45-custom-mirror").value.trim(),
      });
      const info = res.sync;
      const msg = `同步完成: v${info.bundle_version} (${info.status}, 源=${info.mirror_used || "离线缓存"})`;
      el("s45-msg").textContent = msg;
      el("s45-sync-status").textContent = msg;
      await refreshState();
    } catch (err) {
      el("s45-msg").textContent = `同步失败: ${err.message}`;
      el("s45-sync-status").textContent = `同步失败: ${err.message}`;
    }
  };
  el("btn-s45-sync").addEventListener("click", doSync);
  el("btn-s45-quick-sync").addEventListener("click", doSync);

  el("btn-s45-load-local").addEventListener("click", async () => {
    try {
      await apiPost("/api/stage45/load", { pack_dir: el("s45-pack-dir").value.trim() });
      el("s45-sync-status").textContent = "本地阶段 4.5 资产包加载完成。";
      await refreshState();
    } catch (err) {
      el("s45-sync-status").textContent = `加载失败: ${err.message}`;
    }
  });

  el("btn-roster-import").addEventListener("click", async () => {
    try {
      const res = await apiPost("/api/stage45/roster/import", {
        json_path: el("s45-roster-path").value.trim(),
      });
      el("s45-msg").textContent = `已导入本地名册（${res.roster_count} 名干员，绝不上传）。`;
      await refreshState();
    } catch (err) {
      el("s45-msg").textContent = `导入失败: ${err.message}`;
    }
  });

  el("btn-s45-advise").addEventListener("click", async () => {
    try {
      el("s45-msg").textContent = "正在本机执行反事实估算…";
      const res = await apiPost("/api/stage45/advise", {
        stage_code: el("s45-stage").value.trim(),
        allow_support: Number(el("s45-allow-support").value || 1),
        observed_failure: el("s45-obs-fail").checked,
        active_squad: el("s45-active-squad").value.trim(),
      });
      renderAdviceReport(res.report);
      el("s45-msg").textContent = "诊断完成（全部计算均在本地完成）。";
      await refreshState();
    } catch (err) {
      el("s45-msg").textContent = `诊断失败: ${err.message}`;
    }
  });

  // 设置与天空隐私偏好（切换手动情景也走自然慢过渡，绝不生硬闪切）
  el("sky-manual-weather").addEventListener("change", (e) => {
    if (!el("sky-live-toggle").checked) {
      fetchSkyPreview(state.previewMinute, e.target.value, { mode: "ambient" }).catch(() => {});
    }
  });

  el("btn-sky-save").addEventListener("click", async () => {
    try {
      const res = await apiPost("/api/sky/prefs", {
        theme_mode: state.themeMode,
        live_weather_enabled: el("sky-live-toggle").checked,
        manual_weather: el("sky-manual-weather").value,
        manual_latitude: el("sky-manual-lat").value.trim() || null,
        manual_longitude: el("sky-manual-lon").value.trim() || null,
        notice_acknowledged: el("sky-live-toggle").checked,
      });
      updateSkyDisplay(res.sky, { mode: "ambient" });
      el("sky-save-msg").textContent = res.sky.prefs.live_weather_enabled
        ? "已开启后台静默实时天气联动（前台不展示地点）。"
        : "已保存（实时天气与地点定位保持关闭，离线运行）。";
    } catch (err) {
      el("sky-save-msg").textContent = `保存失败: ${err.message}`;
    }
  });

  el("btn-boot-init").addEventListener("click", async () => {
    try {
      el("boot-msg").textContent = "正在本机初始化公开游戏数据并生成特征…";
      const res = await apiPost("/api/data/init", {
        data_dir: el("boot-data-dir").value.trim(),
        local_source_dir: el("boot-local-src").value.trim(),
        remote_base_url: el("boot-remote-url").value.trim(),
      });
      el("boot-msg").textContent = `初始化完成（干员 ${res.stats.n_operators ?? 0} / 关卡 ${
        res.stats.n_stages ?? 0
      }）。`;
      await refreshState();
    } catch (err) {
      el("boot-msg").textContent = `初始化失败: ${err.message}`;
    }
  });
}

bindEvents();
refreshState();
setInterval(() => {
  if (!document.hidden && state.previewMinute === null) {
    refreshState();
  }
}, 4000);
