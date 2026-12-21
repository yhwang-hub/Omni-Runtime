/* Omni-Runtime VLA Rolling-Horizon Studio & Large-Scale NCore Batch Evaluation Module */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  const num = (v, d = 2) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(d) : "-");
  const pct = (v, d = 1) => (typeof v === "number" && Number.isFinite(v) ? `${(v * 100).toFixed(d)}%` : "-");

  function notify(msg, type = "info") {
    if (window.OmniApp && window.OmniApp.toast) window.OmniApp.toast(msg, type);
  }

  const st = {
    initialized: false,
    catalogPage: 1,
    catalogTotalPages: 1,
    catalogQuery: "",
    selectedClips: new Set(),
    jobs: [],
    activeJobId: null,
    selectedJobId: null,
    selectedJob: null,
    pollTimer: null,
    slideTimer: null,
    slideIdx: 0,
  };

  function isVlaActive() {
    const sel = $("modelSelect");
    const m = sel ? (sel.value || "") : "";
    return m.toLowerCase().startsWith("alpamayo");
  }

  function syncModelGuard() {
    const banner = $("studioModelGuard");
    if (!banner) return;
    const ok = isVlaActive();
    banner.style.display = ok ? "none" : "flex";
    const btn = $("studioStartBtn");
    if (btn) btn.disabled = !ok || !!st.activeJobId;
  }

  function syncModeFields() {
    const mode = $("studioModeSelect") ? $("studioModeSelect").value : "single_rolling";
    const isBatch = mode === "batch_eval";
    const isSingle = mode === "single_rolling";
    if ($("studioReplanWrap")) $("studioReplanWrap").style.display = isBatch ? "none" : "";
    if ($("studioResWrap")) $("studioResWrap").style.display = isBatch ? "none" : "";
    if ($("studioT0Wrap")) $("studioT0Wrap").style.display = isBatch ? "" : "none";
    if ($("studioCountWrap")) $("studioCountWrap").style.display = isSingle ? "none" : "";
    if ($("studioSampleCount") && !isSingle) {
      const cur = Number($("studioSampleCount").value) || 0;
      if (mode === "multi_showreel" && cur > 20) $("studioSampleCount").value = "5";
      if (mode === "batch_eval" && cur < 5) $("studioSampleCount").value = "20";
    }
    if ($("studioSamplesInput")) {
      $("studioSamplesInput").value = isBatch ? "6" : "1";
    }
    if ($("studioTempInput")) {
      $("studioTempInput").value = isBatch ? "0.6" : "0.0";
    }
  }

  function updateSelectedBadge() {
    const el = $("studioSelectedInfo");
    if (!el) return;
    const n = st.selectedClips.size;
    el.textContent = n > 0 ? `已手动勾选 ${n} 个真实场景` : "未勾选时将自动按目标场景数随机抽样";
  }

  async function loadCatalog(forceRefresh = false) {
    const box = $("studioCatalogList");
    if (!box) return;
    try {
      const qs = new URLSearchParams({
        page: String(st.catalogPage),
        page_size: "24",
        q: st.catalogQuery,
        refresh: forceRefresh ? "1" : "0",
      });
      const res = await fetch(`/v1/vla/studio/catalog?${qs.toString()}`);
      if (!res.ok) return;
      const data = await res.json();
      st.catalogPage = data.page || 1;
      st.catalogTotalPages = data.total_pages || 1;
      if ($("studioCatalogMeta")) {
        $("studioCatalogMeta").textContent =
          `共 ${data.total_all || 0} 个真实 NCore 场景 · 当前筛选 ${data.total || 0} · 本地 18s 缓存 ${data.cached_rolling_count || 0} · 第 ${st.catalogPage}/${st.catalogTotalPages} 页`;
      }
      box.innerHTML = (data.items || [])
        .map((it) => {
          const checked = st.selectedClips.has(it.clip_id) ? "checked" : "";
          const badge = it.rolling_cached
            ? `<span style="color:#34d399;font-size:10px;font-weight:600;">18s已缓存</span>`
            : it.openloop_cached
            ? `<span style="color:#60a5fa;font-size:10px;">开环已缓存</span>`
            : "";
          return `
            <label class="eval-chip" title="${esc(it.clip_id)}">
              <input type="checkbox" data-studio-clip="${esc(it.clip_id)}" ${checked} />
              <span style="font-family:monospace;">${esc(it.short_id)}</span>
              ${badge}
            </label>`;
        })
        .join("");
      box.querySelectorAll("input[data-studio-clip]").forEach((cb) => {
        cb.onchange = (e) => {
          const id = e.target.dataset.studioClip;
          if (e.target.checked) st.selectedClips.add(id);
          else st.selectedClips.delete(id);
          updateSelectedBadge();
        };
      });
      updateSelectedBadge();
    } catch (_) {}
  }

  function syncButtons() {
    const running = !!st.activeJobId;
    if ($("studioStartBtn")) $("studioStartBtn").disabled = running || !isVlaActive();
    if ($("studioCancelBtn")) $("studioCancelBtn").style.display = running ? "" : "none";
  }

  async function loadJobs() {
    try {
      const res = await fetch("/v1/vla/studio/jobs");
      if (!res.ok) return;
      const data = await res.json();
      st.jobs = data.jobs || [];
      st.activeJobId = data.active_job_id || null;
      syncButtons();
      renderHistory();
      if (st.activeJobId) {
        if (st.selectedJobId !== st.activeJobId) st.selectedJobId = st.activeJobId;
        await loadJobDetail(st.selectedJobId);
        ensurePolling();
      } else if (st.selectedJobId) {
        await loadJobDetail(st.selectedJobId);
        stopPolling();
      } else if (st.jobs.length > 0) {
        st.selectedJobId = st.jobs[0].id;
        await loadJobDetail(st.selectedJobId);
      }
    } catch (_) {}
  }

  async function loadJobDetail(jobId) {
    if (!jobId) return;
    const res = await fetch(`/v1/vla/studio/jobs/${encodeURIComponent(jobId)}`);
    if (!res.ok) return;
    const data = await res.json();
    st.selectedJob = data.job;
    renderSelectedJob();
    if (data.job && data.job.status !== "running" && st.activeJobId === jobId) {
      st.activeJobId = null;
      syncButtons();
      stopPolling();
      loadJobs();
      loadCatalog(false);
    }
  }

  function ensurePolling() {
    if (st.pollTimer) return;
    st.pollTimer = setInterval(() => {
      if (st.activeJobId) loadJobDetail(st.activeJobId);
      else stopPolling();
    }, 1500);
  }

  function stopPolling() {
    if (st.pollTimer) {
      clearInterval(st.pollTimer);
      st.pollTimer = null;
    }
  }

  function stopSlideshow() {
    if (st.slideTimer) {
      clearInterval(st.slideTimer);
      st.slideTimer = null;
    }
    if ($("studioSlideBtn")) $("studioSlideBtn").textContent = "▶ 关键帧轮播";
  }

  function selectEventPreview(evIdx) {
    const job = st.selectedJob;
    if (!job || !job.events || !job.events[evIdx]) return;
    st.slideIdx = evIdx;
    const ev = job.events[evIdx];
    const url = `/v1/vla/studio/media/${encodeURIComponent(job.id)}/${ev.keyframe}`;
    if ($("studioKeyImg")) $("studioKeyImg").src = url;
    if ($("studioKeyCaption")) {
      $("studioKeyCaption").textContent =
        `[${ev.clip_id} · t=${ev.scene_time_s}s | 视频 ${ev.video_time_s}s] ${ev.cot_text} (ADE@5s=${num(ev.ade_5s_m, 2)}m, ${ev.infer_ms}ms)`;
    }
    const vid = $("studioVideoPlayer");
    if (vid && Number.isFinite(ev.video_time_s) && vid.readyState >= 1) {
      try { vid.currentTime = ev.video_time_s; } catch (_) {}
    }
    document.querySelectorAll(".studio-ev-row").forEach((r, idx) => {
      r.style.background = idx === evIdx ? "rgba(59,130,246,0.18)" : "";
    });
  }

  function renderSelectedJob() {
    stopSlideshow();
    const job = st.selectedJob;
    const progCard = $("studioProgressCard");
    const resultWrap = $("studioResultWrap");
    if (!job) {
      if (progCard) progCard.style.display = "none";
      if (resultWrap) resultWrap.style.display = "none";
      return;
    }

    const isRunning = job.status === "running";
    if (progCard) {
      progCard.style.display = isRunning || job.status === "failed" ? "" : "none";
      const pr = job.progress || {};
      $("studioProgStage").textContent = pr.stage || job.status;
      $("studioProgMsg").textContent = pr.message || "";
      $("studioProgPct").textContent = `${pr.pct || 0}%`;
      $("studioProgFill").style.width = `${pr.pct || 0}%`;
      $("studioLogBox").textContent = (job.logs || []).join("\n");
      $("studioLogBox").scrollTop = $("studioLogBox").scrollHeight;
      const liveImg = $("studioLivePreview");
      if (liveImg) {
        if (job.latest_preview) {
          liveImg.src = `/v1/vla/studio/media/${encodeURIComponent(job.id)}/${job.latest_preview}?t=${Date.now()}`;
          liveImg.style.display = "block";
        } else {
          liveImg.style.display = "none";
        }
      }
    }

    const hasResult = job.video_file || (job.events && job.events.length) || (job.batch_clips && job.batch_clips.length);
    if (!resultWrap) return;
    resultWrap.style.display = hasResult ? "flex" : "none";
    if (!hasResult) return;

    // 1. KPI Cards
    const s = job.summary || {};
    const kpis = [];
    if (job.mode === "batch_eval") {
      kpis.push({
        label: `大批量 minADE_${s.num_samples || job.config.num_samples}@5s ↓`,
        val: `${num(s.mean_ade_5s_m, 3)} m`,
        sub: `±${num(s.ade_5s_ci95_m, 3)}m (95% CI) · ${s.num_scenes || (job.batch_clips || []).length} 真实场景`,
      });
      kpis.push({
        label: "短中远期 ADE / FDE ↓",
        val: `1s ${num(s.mean_ade_1s_m, 3)} m`,
        sub: `3s ${num(s.mean_ade_3s_m, 3)}m · FDE@5s ${num(s.mean_fde_5s_m, 2)}m · 越界 ${pct(s.action_oob_rate, 2)}`,
      });
      kpis.push({
        label: "CoT 推理触发率 & 耗时",
        val: pct(s.cot_active_rate, 1),
        sub: `单场景 E2E P50: ${num(s.e2e_p50_ms, 0)} ms · 总耗时 ${job.duration_sec || 0}s`,
      });
    } else {
      kpis.push({
        label: "长视频时长与体积",
        val: `${num(s.video_duration_s, 1)} s`,
        sub: `${s.num_scenes || job.config.clip_ids.length} 真实场景 · ${s.total_replans || (job.events || []).length} 次滚动重规划 · ${s.video_size_mb || "-"} MiB`,
      });
      kpis.push({
        label: "滚动重规划 ADE@5s ↓",
        val: `${num(s.mean_ade_5s_m, 3)} m`,
        sub: `1s ${num(s.mean_ade_1s_m, 3)}m · 3s ${num(s.mean_ade_3s_m, 3)}m · 行驶 ${num(s.total_distance_m, 1)} m`,
      });
      kpis.push({
        label: "CoT 动态触发 & 周期耗时",
        val: pct(s.cot_active_rate, 1),
        sub: `平均重规划 ${num(s.avg_replan_ms, 0)} ms · 越界 ${pct(s.action_oob_rate, 2)}`,
      });
    }
    $("studioKpiCards").innerHTML = kpis
      .map(
        (k) => `<div class="card"><div class="card-label">${esc(k.label)}</div><div class="card-val">${esc(k.val)}</div><div class="card-sub">${esc(k.sub)}</div></div>`
      )
      .join("");

    // 2. Rolling Long Video Player + Keyframe/CoT Event Timeline
    const vidCard = $("studioVideoCard");
    if (job.mode !== "batch_eval") {
      vidCard.style.display = "";
      const videoUrl = job.video_file ? `/v1/vla/studio/media/${encodeURIComponent(job.id)}/${encodeURIComponent(job.video_file)}` : "";
      const evs = job.events || [];
      const firstKf = evs.length ? `/v1/vla/studio/media/${encodeURIComponent(job.id)}/${evs[0].keyframe}` : "";
      const evRows = evs
        .map(
          (ev, idx) => `
          <tr class="studio-ev-row" onclick="window.OmniVlaStudio.selectEvent(${idx})" style="cursor:pointer;">
            <td class="nowrap"><strong>${esc(ev.clip_id)}</strong><div class="card-sub">场景 ${ev.scene_time_s}s · 视频 ${ev.video_time_s}s</div></td>
            <td class="nowrap">${num(ev.speed_mps * 3.6, 1)} km/h<div class="card-sub">${esc(ev.nav_text)}</div></td>
            <td class="nowrap">${ev.ade_5s_m !== null && ev.ade_5s_m !== undefined ? `${num(ev.ade_5s_m, 2)}m` : "-"}<div class="card-sub">1s ${ev.ade_1s_m !== null ? num(ev.ade_1s_m, 2) + "m" : "-"}</div></td>
            <td style="font-size:12px;color:${ev.is_active_cot ? "#34d399" : "var(--muted)"};">${esc(ev.cot_text)}</td>
            <td class="nowrap">${num(ev.infer_ms, 0)} ms</td>
          </tr>`
        )
        .join("");

      vidCard.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px;">
          <div class="card-label" style="margin:0;">真实街景滚动重规划长视频 & CoT 决策事件轴（${evs.length} 次重规划）</div>
          <div style="display:flex;gap:8px;align-items:center;">
            <button type="button" id="studioSlideBtn" onclick="window.OmniVlaStudio.toggleSlideshow()">▶ 关键帧轮播</button>
            ${videoUrl ? `<a href="${videoUrl}" download="${esc(job.id + "_" + job.video_file)}" class="badge ok" style="text-decoration:none;padding:5px 10px;">⬇ 下载长视频 (${esc(job.video_file)})</a>` : ""}
          </div>
        </div>
        <div style="display:grid;grid-template-columns:minmax(320px,1.25fr) minmax(260px,1fr);gap:14px;align-items:start;">
          <div>
            ${
              videoUrl
                ? `<video id="studioVideoPlayer" src="${videoUrl}" controls preload="metadata" playsinline style="width:100%;border-radius:8px;border:1px solid var(--border);background:#090d16;display:block;"></video>
                   <div class="card-sub" style="margin-top:4px;">浏览器原生 H.264 MP4 流式播放（若在 VS Code 内置预览中受限，可直接点击右侧关键帧轮播或下载 MP4 观看）</div>`
                : `<div class="card-sub">视频封装中...</div>`
            }
          </div>
          <div>
            <img id="studioKeyImg" src="${firstKf}" alt="Keyframe preview" style="width:100%;border-radius:8px;border:1px solid var(--border);background:#090d16;display:${firstKf ? "block" : "none"};" />
            <div id="studioKeyCaption" class="card-sub" style="margin-top:6px;font-family:monospace;font-size:11px;"></div>
          </div>
        </div>
        <div class="table-wrap" style="max-height:280px;overflow:auto;margin-top:12px;">
          <table class="data-table">
            <thead><tr><th>场景 / 时间</th><th>车速 / 导航</th><th>ADE@5s</th><th>CoT 因果决策（点击跳转）</th><th>耗时</th></tr></thead>
            <tbody>${evRows}</tbody>
          </table>
        </div>`;
      if (evs.length) selectEventPreview(0);
    } else {
      vidCard.style.display = "none";
    }

    // 3. Batch Evaluation Breakdown + Bad Case Quick-Launch Table
    const batchCard = $("studioBatchCard");
    if (job.mode === "batch_eval") {
      batchCard.style.display = "";
      const mbRows = (job.maneuver_breakdown || [])
        .map(
          (m) => `<tr><td><strong>${esc(m.maneuver)}</strong></td><td>${m.count}</td><td><strong>${num(m.mean_ade_5s_m, 3)} m</strong></td><td>${num(m.p50_ade_5s_m, 3)} m</td><td>${num(m.p95_ade_5s_m, 3)} m</td></tr>`
        )
        .join("");
      const cRows = (job.batch_clips || [])
        .map(
          (c) => `
          <tr>
            <td style="font-family:monospace;"><strong>${esc(c.clip_uuid.slice(0, 8))}</strong><div class="card-sub">${esc(c.nav_text)}</div></td>
            <td class="nowrap"><strong>${num(c.min_ade_5s_m, 3)} m</strong><div class="card-sub">1s ${num(c.min_ade_1s_m, 3)}m · 3s ${num(c.min_ade_3s_m, 3)}m</div></td>
            <td class="nowrap">${num(c.min_fde_5s_m, 3)} m</td>
            <td>${pct(c.action_oob_rate, 1)}</td>
            <td style="font-size:12px;max-width:260px;">${esc(c.cot_text)}</td>
            <td class="nowrap">${num(c.wall_ms, 0)} ms</td>
            <td><button type="button" onclick="window.OmniVlaStudio.launchSingleRolling('${esc(c.clip_uuid)}')">🎬 18s 滚动视频</button></td>
          </tr>`
        )
        .join("");
      batchCard.innerHTML = `
        <div class="card-label">大规模真实 NCore 批量评测结果（按工况分组 + Bad Case 倒序）</div>
        ${
          mbRows
            ? `<div class="table-wrap" style="margin-bottom:12px;"><table class="data-table"><thead><tr><th>驾驶工况</th><th>样本数</th><th>均值 ADE@5s ↓</th><th>P50 ↓</th><th>P95 ↓</th></tr></thead><tbody>${mbRows}</tbody></table></div>`
            : ""
        }
        <div class="table-wrap" style="max-height:380px;overflow:auto;">
          <table class="data-table">
            <thead><tr><th>场景 / 导航</th><th>minADE@5s ↓</th><th>FDE@5s ↓</th><th>越界</th><th>最优 CoT</th><th>耗时</th><th>深度复盘</th></tr></thead>
            <tbody>${cRows}</tbody>
          </table>
        </div>`;
    } else {
      batchCard.style.display = "none";
    }
  }

  function renderHistory() {
    const body = $("studioHistoryBody");
    if (!body) return;
    if (!st.jobs.length) {
      body.innerHTML = `<tr><td colspan="7" class="card-sub">暂无历史智驾规划任务，选择上方场景即可开始生成 18s~6min 真实长视频。</td></tr>`;
      return;
    }
    const modeMap = { single_rolling: "18s 滚动规划", multi_showreel: "多场景长片", batch_eval: "大规模批测" };
    body.innerHTML = st.jobs
      .map((j) => {
        const s = j.summary || {};
        const statusCls = j.status === "completed" ? "ok" : j.status === "running" ? "" : "err";
        const metric =
          s.mean_ade_5s_m !== undefined
            ? `ADE@5s ${num(s.mean_ade_5s_m, 3)}m` + (s.video_duration_s ? ` · ${num(s.video_duration_s, 0)}s` : "")
            : `${j.progress?.pct || 0}%`;
        return `
          <tr ${j.id === st.selectedJobId ? 'style="background:rgba(59,130,246,0.12);"' : ""}>
            <td><strong>${esc(j.created_at_str)}</strong><div class="card-sub">${esc(j.id)}</div></td>
            <td>${esc(modeMap[j.mode] || j.mode)}</td>
            <td>${j.num_clips} 场景</td>
            <td><span class="badge ${statusCls}">${esc(j.status)}</span></td>
            <td class="nowrap">${esc(metric)}</td>
            <td>${j.duration_sec || 0}s</td>
            <td style="white-space:nowrap;">
              <button onclick="window.OmniVlaStudio.selectJob('${esc(j.id)}')">查看</button>
              ${j.status !== "running" ? `<button class="ghost" onclick="window.OmniVlaStudio.deleteJob('${esc(j.id)}')">🗑</button>` : ""}
            </td>
          </tr>`;
      })
      .join("");
  }

  async function startJob(overridePayload = null) {
    const payload = overridePayload || {
      mode: $("studioModeSelect").value,
      clip_ids: Array.from(st.selectedClips),
      sample_count: Number($("studioSampleCount").value) || 5,
      replan_hz: Number($("studioReplanHz").value) || 1.0,
      resolution: $("studioResolution").value || "960x540",
      num_samples: Number($("studioSamplesInput").value) || 1,
      diffusion_steps: Number($("studioStepsInput").value) || 10,
      temperature: Number($("studioTempInput").value) || 0.0,
      t0_s: Number($("studioT0Input").value) || 4.0,
    };
    try {
      const res = await fetch("/v1/vla/studio/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error?.message || "启动任务失败");
      st.activeJobId = data.job.id;
      st.selectedJobId = data.job.id;
      st.selectedJob = data.job;
      syncButtons();
      renderSelectedJob();
      ensurePolling();
      loadJobs();
      notify(`已启动智驾任务 ${data.job.id}`, "ok");
    } catch (err) {
      notify(err.message, "err");
    }
  }

  async function cancelActiveJob() {
    if (!st.activeJobId) return;
    await fetch(`/v1/vla/studio/jobs/${encodeURIComponent(st.activeJobId)}/cancel`, { method: "POST" });
    notify("已发送取消请求...", "info");
  }

  async function switchToAlpamayo() {
    const sel = $("modelSelect");
    if (!sel) return;
    const alpaOpt = Array.from(sel.options).find((o) => o.value.toLowerCase().startsWith("alpamayo"));
    if (!alpaOpt) {
      notify("未找到已配置的 Alpamayo 模型", "err");
      return;
    }
    sel.value = alpaOpt.value;
    sel.dispatchEvent(new Event("change"));
  }

  function bindEvents() {
    if (st.initialized) return;
    st.initialized = true;
    $("studioModeSelect").onchange = syncModeFields;
    $("studioStartBtn").onclick = () => startJob(null);
    $("studioCancelBtn").onclick = cancelActiveJob;
    $("studioSwitchVlaBtn").onclick = switchToAlpamayo;
    $("studioClearSelBtn").onclick = () => {
      st.selectedClips.clear();
      loadCatalog(false);
    };
    $("studioSearchBtn").onclick = () => {
      st.catalogQuery = ($("studioSearchInput").value || "").trim();
      st.catalogPage = 1;
      loadCatalog(false);
    };
    $("studioRefreshCatBtn").onclick = () => loadCatalog(true);
    $("studioPrevPageBtn").onclick = () => {
      if (st.catalogPage > 1) {
        st.catalogPage -= 1;
        loadCatalog(false);
      }
    };
    $("studioNextPageBtn").onclick = () => {
      if (st.catalogPage < st.catalogTotalPages) {
        st.catalogPage += 1;
        loadCatalog(false);
      }
    };
    syncModeFields();
  }

  window.OmniVlaStudio = {
    onEnter() {
      bindEvents();
      syncModelGuard();
      loadCatalog(false);
      loadJobs();
    },
    onLeave() {
      stopPolling();
      stopSlideshow();
    },
    onModelSwitched() {
      syncModelGuard();
    },
    selectJob(id) {
      st.selectedJobId = id;
      loadJobDetail(id);
      renderHistory();
    },
    async deleteJob(id) {
      const res = await fetch(`/v1/vla/studio/jobs/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (!res.ok) {
        notify("删除失败", "err");
        return;
      }
      if (st.selectedJobId === id) {
        st.selectedJobId = null;
        st.selectedJob = null;
      }
      loadJobs();
    },
    selectEvent(idx) {
      stopSlideshow();
      selectEventPreview(idx);
    },
    toggleSlideshow() {
      const evs = st.selectedJob?.events || [];
      if (!evs.length) return;
      if (st.slideTimer) {
        stopSlideshow();
        return;
      }
      if ($("studioSlideBtn")) $("studioSlideBtn").textContent = "⏸ 暂停轮播";
      st.slideTimer = setInterval(() => {
        st.slideIdx = (st.slideIdx + 1) % evs.length;
        selectEventPreview(st.slideIdx);
      }, 650);
    },
    launchSingleRolling(clipUuid) {
      startJob({
        mode: "single_rolling",
        clip_ids: [clipUuid],
        replan_hz: 1.0,
        resolution: "960x540",
        num_samples: 1,
        diffusion_steps: 10,
        temperature: 0.0,
      });
    },
  };
})();
