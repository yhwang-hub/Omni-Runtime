/* Omni-Runtime Official LIBERO Embodied VLA Closed-Loop Simulation Workbench (Pi0.5) */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  let allTasks = [];
  let suites = [];
  let activeJobId = null;
  let pollTimer = null;
  let initialized = false;

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function toast(msg, kind) {
    if (window.OmniApp && window.OmniApp.toast) {
      window.OmniApp.toast(msg, kind);
    }
  }

  function populateTasksForSuite(suiteName) {
    const filtered = allTasks.filter((t) => t.suite === suiteName);
    const sel = $("embTaskSelect");
    const prev = sel.value;
    sel.innerHTML = filtered
      .map((t) => `<option value="${esc(t.id)}">${esc(t.name)}</option>`)
      .join("");
    if (prev && filtered.some((t) => t.id === prev)) {
      sel.value = prev;
    }
    if (filtered.length && filtered[0].recommended_max_steps) {
      $("embMaxSteps").value = String(filtered[0].recommended_max_steps);
    }
  }

  function updateModeControls() {
    const mode = $("embModeSelect").value;
    $("embSuiteWrap").style.display = mode === "batch_eval" ? "none" : "inline-flex";
    $("embTaskWrap").style.display = mode === "single_rollout" ? "inline-flex" : "none";
  }

  async function refreshCatalog() {
    try {
      const resp = await fetch("/v1/embodied/catalog");
      const data = await resp.json();
      const badge = $("embSimEnvBadge");
      if (data.sim_env_ready) {
        const cnt = (data.tasks || []).length;
        badge.textContent = `官方 LIBERO + MuJoCo ${data.mujoco_version || ""} EGL (${cnt} 任务)`;
        badge.className = "badge ok";
      } else {
        badge.textContent = "未安装官方 LIBERO";
        badge.className = "badge warn";
      }
      $("embModelGuard").style.display = data.is_pi05_active ? "none" : "flex";

      allTasks = data.tasks || [];
      suites = data.suites || [];
      const suiteSel = $("embSuiteSelect");
      const prevSuite = suiteSel.value;
      suiteSel.innerHTML = suites
        .map((s) => {
          const n = allTasks.filter((t) => t.suite === s).length;
          return `<option value="${esc(s)}">${esc(s)} (${n})</option>`;
        })
        .join("");
      if (prevSuite && suites.includes(prevSuite)) {
        suiteSel.value = prevSuite;
      } else if (suites.length) {
        suiteSel.value = suites[0];
      }
      populateTasksForSuite(suiteSel.value);
      updateModeControls();
    } catch (err) {
      toast("加载官方 LIBERO 任务库失败: " + err.message, "err");
    }
  }

  async function refreshHistory() {
    try {
      const resp = await fetch("/v1/embodied/jobs");
      const data = await resp.json();
      const jobs = data.jobs || [];
      const tbody = $("embHistoryBody");
      if (!jobs.length) {
        tbody.innerHTML =
          '<tr><td colspan="7" style="text-align:center;color:var(--muted);">暂无具身闭环仿真记录</td></tr>';
        return;
      }
      tbody.innerHTML = jobs
        .map((j) => {
          const s = j.summary || {};
          const metric =
            j.status === "completed"
              ? `Success ${s.success_count || 0}/${s.episode_count || 0} (${(100 * (s.success_rate || 0)).toFixed(0)}%) · Chunk ${(s.avg_chunk_ms || 0).toFixed(1)}ms`
              : esc(j.message || j.status);
          const ts = j.created_at ? new Date(j.created_at * 1000).toLocaleTimeString() : "-";
          return `<tr>
            <td><code>${esc(j.id)}</code><div class="card-sub">${esc(ts)}</div></td>
            <td>${esc(j.mode)}</td>
            <td>${(j.task_ids || []).length}</td>
            <td><span class="badge ${j.status === "completed" ? "ok" : j.status === "running" ? "" : "warn"}">${esc(j.status)}</span></td>
            <td>${metric}</td>
            <td>${(j.elapsed_s || 0).toFixed(1)}s</td>
            <td><button type="button" data-emb-view="${esc(j.id)}">查看</button></td>
          </tr>`;
        })
        .join("");
      tbody.querySelectorAll("[data-emb-view]").forEach((btn) => {
        btn.addEventListener("click", () => loadAndRenderJob(btn.getAttribute("data-emb-view")));
      });
      const running = jobs.find((j) => j.status === "running");
      if (running && !activeJobId) {
        activeJobId = running.id;
        startPolling();
      }
    } catch (_err) {
      // ignore transient network errors
    }
  }

  async function loadAndRenderJob(jobId) {
    try {
      const resp = await fetch(`/v1/embodied/jobs/${encodeURIComponent(jobId)}`);
      if (!resp.ok) return;
      const data = await resp.json();
      renderJob(data.job);
    } catch (_err) {
      // ignore
    }
  }

  function renderJob(job) {
    if (!job) return;
    const isRunning = job.status === "running";
    $("embStartBtn").disabled = isRunning;
    $("embCancelBtn").style.display = isRunning ? "inline-flex" : "none";

    const progCard = $("embProgressCard");
    progCard.style.display = isRunning || (job.logs && job.logs.length) ? "block" : "none";
    $("embProgStage").textContent = isRunning ? `运行中 (${job.stage})` : `状态: ${job.status}`;
    $("embProgMsg").textContent = job.message || "";
    $("embProgPct").textContent = `${(job.progress_pct || 0).toFixed(0)}%`;
    $("embProgFill").style.width = `${Math.min(100, job.progress_pct || 0)}%`;
    $("embLogBox").textContent = (job.logs || []).join("\n");
    $("embLogBox").scrollTop = $("embLogBox").scrollHeight;

    const preview = $("embLivePreview");
    if (job.preview_url) {
      preview.src = job.preview_url;
      preview.style.display = "block";
    }

    const resWrap = $("embResultWrap");
    if (job.status === "completed" && job.summary) {
      resWrap.style.display = "flex";
      const s = job.summary;
      const suiteChips = Object.entries(s.per_suite || {})
        .map(([k, v]) => `${k}: ${v.success}/${v.total}`)
        .join(" · ");
      $("embKpiCards").innerHTML = `
        <div class="card"><div class="card-label">官方 LIBERO 任务成功率</div><div class="card-val">${s.success_count}/${s.episode_count} (${(100 * (s.success_rate || 0)).toFixed(1)}%)</div><div class="card-sub">${esc(suiteChips || s.sim_backend || "official_libero")}</div></div>
        <div class="card"><div class="card-label">单次 Chunk GPU 推理</div><div class="card-val">${(s.avg_chunk_ms || 0).toFixed(1)} ms</div><div class="card-sub">Vision ${(s.avg_vision_ms || 0).toFixed(1)} · VLM ${(s.avg_prefill_ms || 0).toFixed(1)} · Expert ${(s.avg_expert_ms || 0).toFixed(1)} ms</div></div>
        <div class="card"><div class="card-label">等效闭环控制频率</div><div class="card-val">${(s.effective_control_hz || 0).toFixed(1)} Hz</div><div class="card-sub">replan=${job.replan_steps} · diff_steps=${job.diffusion_steps} · trial=#${job.init_state_idx || 0}</div></div>
      `;
      const vCard = $("embVideoCard");
      if (job.video_url) {
        vCard.style.display = "block";
        vCard.innerHTML = `
          <div class="card-label">官方 LIBERO 双视角闭环仿真录像与轨迹回放 (MP4)</div>
          <video controls autoplay loop muted playsinline style="width:100%;max-width:768px;border-radius:8px;border:1px solid var(--border);background:#000;" src="${esc(job.video_url)}"></video>
          <div style="margin-top:8px;"><a href="${esc(job.video_url)}" download="${esc(job.id)}.mp4" style="color:var(--accent);">⬇ 下载 MP4 仿真录像</a></div>
        `;
      } else {
        vCard.style.display = "none";
      }
      const epCard = $("embEpisodesCard");
      const eps = job.episodes || [];
      if (eps.length) {
        epCard.style.display = "block";
        epCard.innerHTML = `
          <div class="card-label">各官方 LIBERO 任务闭环明细</div>
          <table class="data-table">
            <thead><tr><th>任务</th><th>套组</th><th>步数</th><th>结果</th><th>重规划次数</th><th>Chunk 均时</th></tr></thead>
            <tbody>
              ${eps
                .map(
                  (e) => `<tr>
                    <td>${esc(e.name)}</td>
                    <td><code>${esc(e.suite)}</code></td>
                    <td>${e.steps} / ${e.max_steps || "-"}</td>
                    <td><span class="badge ${e.is_success ? "ok" : "warn"}">${e.is_success ? "SUCCESS" : "TIMEOUT"}</span></td>
                    <td>${e.chunks_inferred || 0}</td>
                    <td>${(e.avg_infer_ms || 0).toFixed(1)} ms</td>
                  </tr>`
                )
                .join("")}
            </tbody>
          </table>
        `;
      }
    } else {
      resWrap.style.display = "none";
    }
  }

  function startPolling() {
    stopPolling();
    pollTimer = setInterval(async () => {
      if (!activeJobId) return;
      try {
        const resp = await fetch(`/v1/embodied/jobs/${encodeURIComponent(activeJobId)}`);
        if (!resp.ok) return;
        const data = await resp.json();
        renderJob(data.job);
        if (data.job && data.job.status !== "running") {
          activeJobId = null;
          stopPolling();
          refreshHistory();
        }
      } catch (_err) {
        // ignore
      }
    }, 550);
  }

  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  async function startSimulation() {
    const mode = $("embModeSelect").value;
    const payload = {
      mode,
      suite: $("embSuiteSelect").value,
      task_id: $("embTaskSelect").value,
      init_state_idx: parseInt($("embInitIdx").value || "0", 10),
      max_steps: mode === "single_rollout" ? parseInt($("embMaxSteps").value || "220", 10) : 0,
      replan_steps: parseInt($("embReplanSteps").value || "5", 10),
      diffusion_steps: parseInt($("embDiffSteps").value || "10", 10),
      seed: parseInt($("embSeed").value || "42", 10),
      prompt_override: ($("embPromptOverride").value || "").trim(),
    };
    try {
      const resp = await fetch("/v1/embodied/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error((data.error && data.error.message) || "启动失败");
      }
      activeJobId = data.job.id;
      renderJob(data.job);
      startPolling();
      toast("官方 LIBERO 闭环仿真已启动", "ok");
    } catch (err) {
      toast("启动仿真失败: " + err.message, "err");
    }
  }

  async function cancelSimulation() {
    if (!activeJobId) return;
    try {
      await fetch(`/v1/embodied/jobs/${encodeURIComponent(activeJobId)}/cancel`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      toast("已发送取消仿真指令", "ok");
    } catch (_err) {
      // ignore
    }
  }

  function bindOnce() {
    if (initialized) return;
    initialized = true;
    $("embModeSelect").addEventListener("change", updateModeControls);
    $("embSuiteSelect").addEventListener("change", () => {
      populateTasksForSuite($("embSuiteSelect").value);
    });
    $("embStartBtn").addEventListener("click", startSimulation);
    $("embCancelBtn").addEventListener("click", cancelSimulation);
    $("embSwitchPi05Btn").addEventListener("click", () => {
      const sel = $("modelSelect");
      if (sel) {
        sel.value = "pi05-libero";
        sel.dispatchEvent(new Event("change"));
      }
    });
  }

  window.OmniEmbodiedSim = {
    onEnter() {
      bindOnce();
      refreshCatalog();
      refreshHistory();
      if (activeJobId) startPolling();
    },
    onLeave() {
      stopPolling();
    },
    onModelSwitched() {
      refreshCatalog();
    },
  };
})();
