/* Omni-Runtime Web Workbench: Model Evaluation Tab */
(() => {
  const $ = (id) => document.getElementById(id);

  const evalState = {
    presets: null,
    runs: [],
    selectedRunId: null,
    selectedRun: null,
    activeRunId: null,
    pollTimer: null,
    compareIds: new Set(),
    initialized: false,
  };

  function esc(text) {
    return String(text ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pct(v, digits = 2) {
    return typeof v === "number" && Number.isFinite(v) ? `${(v * 100).toFixed(digits)}%` : "-";
  }

  function num(v, digits = 4) {
    return typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "-";
  }

  function notify(msg, kind = "") {
    if (window.OmniApp && window.OmniApp.toast) {
      window.OmniApp.toast(msg, kind);
    }
  }

  function modelCategory(modelKey) {
    const map = evalState.presets?.model_categories || {};
    if (map[modelKey]) return map[modelKey];
    return String(modelKey || "").toLowerCase().startsWith("alpamayo") ? "vla" : "vlm";
  }

  function syncModelCategoryUi(modelKey, preservePreset = false) {
    if (!evalState.presets) return;
    const cat = modelCategory(modelKey);
    const isVla = cat === "vla";

    // Filter presets strictly by model category (VLA vs Multimodal LLM).
    const presetSel = $("evalPresetSelect");
    const prevPreset = preservePreset ? presetSel.value : "";
    const matching = Object.entries(evalState.presets.presets || {}).filter(
      ([, v]) => (v.category || "vlm") === cat
    );
    presetSel.innerHTML = matching
      .map(([k, v]) => `<option value="${esc(k)}">${esc(v.name)}</option>`)
      .join("");
    const defaultKey = isVla ? "alpamayo_vla" : "standard";
    const chosenKey =
      prevPreset && matching.some(([k]) => k === prevPreset)
        ? prevPreset
        : matching.some(([k]) => k === defaultKey)
        ? defaultKey
        : matching[0]?.[0] || "";
    presetSel.value = chosenKey;

    // Filter KLD reference models to same category (disable for VLA trajectory models).
    const refSel = $("evalRefModelSelect");
    const prevRef = refSel.value || "";
    const refCandidates = (evalState.presets.models || []).filter(
      (m) => m !== modelKey && modelCategory(m) === cat
    );
    refSel.innerHTML = isVla
      ? `<option value="">VLA 轨迹模型无需 KLD 参考</option>`
      : `<option value="">不对比参考模型</option>` +
        refCandidates.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
    refSel.disabled = isVla;
    refSel.value = !isVla && refCandidates.includes(prevRef) ? prevRef : "";

    // Show only relevant parameter sections for the active model family.
    const show = (id, visible) => {
      const el = $(id);
      if (el) el.style.display = visible ? "" : "none";
    };
    show("evalVlaSection", isVla);
    show("evalLlmCoreSection", !isVla);
    show("evalLongSuiteSection", !isVla);
    show("evalStrategySection", !isVla);
    show("evalGoldenSection", !isVla);
    show("evalTextSection", !isVla);
    show("evalVlmSection", !isVla || chosenKey === "alpamayo_vla_vqa");
    if ($("evalAdvSummary")) {
      $("evalAdvSummary").textContent = isVla
        ? "自定义智能驾驶 VLA 评估参数（ModelScope NuRec 场景数据集 / 候选数 K / 扩散步数 / 采样参数）"
        : "自定义多模态大语言模型评估项（PPL / 长上下文 NIAH / 性能阶梯 / 机制 A/B / 纯文本与 VLM 基准数据集）";
    }
    if (chosenKey) {
      applyPresetToForm(chosenKey);
    }
  }

  function applyPresetToForm(presetKey) {
    if (!evalState.presets || !evalState.presets.presets[presetKey]) return;
    const p = evalState.presets.presets[presetKey];
    const isVla = (p.category || "vlm") === "vla";
    $("evalPresetDesc").textContent = p.description || "";
    if (isVla && $("evalVlmSection")) {
      $("evalVlmSection").style.display = (p.vlm_datasets && p.vlm_datasets.length > 0) ? "" : "none";
    }
    $("evalChkPpl").checked = !!p.enable_ppl;
    $("evalPplWindows").value = p.ppl_windows ?? 4;
    $("evalChkLongPpl").checked = !!p.enable_long_ppl;
    $("evalLongCtx").value = p.long_context_size ?? 2048;
    $("evalChkSpecAb").checked = !!p.enable_spec_ab;
    $("evalChkCacheAb").checked = !!p.enable_cache_ab;
    $("evalChkThinkAb").checked = !!p.enable_thinking_ab;
    $("evalChkNiah").checked = !!p.enable_niah;
    $("evalNiahLengths").value = (p.niah_lengths || [4096, 8192]).join(",");
    $("evalChkPerfLadder").checked = !!p.enable_perf_ladder;
    $("evalPerfLengths").value = (p.perf_lengths || [512, 2048, 8192]).join(",");
    $("evalChkToolJson").checked = !!p.enable_tool_json;
    $("evalChkMultiturn").checked = !!p.enable_multiturn;
    $("evalChkVisionRobust").checked = !!p.enable_vision_robust;
    if ($("evalChkVla")) {
      $("evalChkVla").checked = !!p.enable_vla_openloop;
      $("evalVlaSamples").value = p.vla_num_samples ?? 6;
      $("evalVlaSteps").value = p.vla_diffusion_steps ?? 10;
      $("evalVlaTemp").value = p.vla_temperature ?? 0.6;
      $("evalVlaTopP").value = p.vla_top_p ?? 0.98;
      $("evalChkVlaVideo").checked = p.vla_render_video !== false;
    }
    $("evalChkEnableThinking").checked = p.eval_enable_thinking !== false;
    $("evalTemp").value = p.eval_temperature ?? 0;
    $("evalTopP").value = p.eval_top_p ?? 1.0;
    $("evalPenalty").value = p.eval_presence_penalty ?? 0;
    if ($("evalGoldenSelect")) $("evalGoldenSelect").value = p.golden_set_id || "";
    $("evalLimit").value = p.limit ?? 3;
    $("evalMaxTokens").value = p.max_tokens ?? 3072;

    const textSet = new Set(p.text_datasets || []);
    const vlmSet = new Set(p.vlm_datasets || []);
    document.querySelectorAll("input[data-eval-group='text']").forEach((el) => {
      el.checked = textSet.has(el.value);
    });
    document.querySelectorAll("input[data-eval-group='vlm']").forEach((el) => {
      el.checked = vlmSet.has(el.value);
    });
  }

  function renderGoldenSelect(sets) {
    const sel = $("evalGoldenSelect");
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML =
      `<option value="">不运行自定义回归集</option>` +
      (sets || [])
        .map((s) => `<option value="${esc(s.id)}">${esc(s.name)} (${s.count} 题)</option>`)
        .join("");
    if (prev && Array.from(sel.options).some((o) => o.value === prev)) {
      sel.value = prev;
    }
  }

  function renderDatasetChips(containerId, list, group) {
    const root = $(containerId);
    root.innerHTML = list
      .map(
        (b) => `
      <label class="eval-chip" title="${esc(b.category)}">
        <input type="checkbox" data-eval-group="${group}" value="${esc(b.id)}" />
        <span>${esc(b.name)}</span>
        <span style="color:var(--muted);font-size:11px;">${esc(b.category)}</span>
      </label>`
      )
      .join("");
  }

  async function loadPresets() {
    const res = await fetch("/v1/eval/presets");
    const data = await res.json();
    evalState.presets = data;
    evalState.activeRunId = data.active_run_id || null;

    const env = data.env || {};
    const badge = $("evalEnvBadge");
    if (env.evalscope_ready) {
      badge.textContent = env.wikitext_cached ? "EvalScope & WikiText-2 就绪" : "EvalScope 就绪";
      badge.className = "badge ok";
    } else {
      badge.textContent = "EvalScope 未安装（可仅跑 PPL/KLD/AB）";
      badge.className = "badge warn";
    }

    const modelSel = $("evalModelSelect");
    const prevModel = modelSel.value || data.active_model;
    modelSel.innerHTML = (data.models || [])
      .map((m) => `<option value="${esc(m)}">${esc(m)}${m === data.active_model ? " (当前已加载)" : ""}</option>`)
      .join("");
    modelSel.value = prevModel || (data.models && data.models[0]) || "";

    renderGoldenSelect(data.golden_sets || []);
    if (!$("evalTextDatasets").children.length) {
      renderDatasetChips("evalTextDatasets", data.text_benchmarks || [], "text");
      renderDatasetChips("evalVlmDatasets", data.vlm_benchmarks || [], "vlm");
    }
    syncModelCategoryUi(modelSel.value, $("evalPresetSelect").options.length > 0);
    syncButtons();
  }

  function syncButtons() {
    const running = !!evalState.activeRunId;
    $("startEvalBtn").disabled = running;
    $("cancelEvalBtn").style.display = running ? "" : "none";
  }

  async function loadRuns() {
    const res = await fetch("/v1/eval/runs");
    const data = await res.json();
    evalState.runs = data.runs || [];
    const active = evalState.runs.find((r) => r.status === "running");
    evalState.activeRunId = active ? active.id : null;
    syncButtons();
    renderHistoryTable();

    if (evalState.activeRunId) {
      if (evalState.selectedRunId !== evalState.activeRunId) {
        evalState.selectedRunId = evalState.activeRunId;
      }
      await loadRunDetail(evalState.selectedRunId);
      ensurePolling();
    } else if (evalState.selectedRunId) {
      await loadRunDetail(evalState.selectedRunId);
      stopPolling();
    } else if (evalState.runs.length > 0) {
      evalState.selectedRunId = evalState.runs[0].id;
      await loadRunDetail(evalState.selectedRunId);
    }
  }

  async function loadRunDetail(runId) {
    if (!runId) return;
    const res = await fetch(`/v1/eval/runs/${encodeURIComponent(runId)}`);
    if (!res.ok) return;
    const data = await res.json();
    evalState.selectedRun = data.run;
    renderSelectedRun();
    if (data.run && data.run.status !== "running" && evalState.activeRunId === runId) {
      evalState.activeRunId = null;
      syncButtons();
      stopPolling();
      if (window.OmniApp && window.OmniApp.reloadHealth) {
        window.OmniApp.reloadHealth();
      }
      loadRuns();
    }
  }

  function ensurePolling() {
    if (evalState.pollTimer) return;
    evalState.pollTimer = setInterval(async () => {
      if (!evalState.activeRunId) {
        stopPolling();
        return;
      }
      await loadRunDetail(evalState.activeRunId);
      const res = await fetch("/v1/eval/runs");
      if (res.ok) {
        const d = await res.json();
        evalState.runs = d.runs || [];
        renderHistoryTable();
      }
    }, 2000);
  }

  function stopPolling() {
    if (evalState.pollTimer) {
      clearInterval(evalState.pollTimer);
      evalState.pollTimer = null;
    }
  }

  function renderBucketSvg(buckets) {
    if (!buckets || !buckets.length) return "";
    const w = 460;
    const h = 156;
    const padL = 46;
    const padR = 46;
    const padT = 22;
    const padB = 28;
    const vals = buckets.map((b) => b.perplexity);
    const minV = Math.max(1, Math.min(...vals) * 0.9);
    const maxV = Math.max(minV + 0.5, Math.max(...vals) * 1.1);
    const spanX = w - padL - padR;
    const spanY = h - padT - padB;
    const pts = buckets.map((b, i) => {
      const x = padL + (buckets.length === 1 ? spanX / 2 : (i / (buckets.length - 1)) * spanX);
      const y = padT + spanY - ((b.perplexity - minV) / (maxV - minV)) * spanY;
      return { x, y, b };
    });
    const poly = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
    const dots = pts
      .map(
        (p) => `
      <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="4" fill="var(--accent)"></circle>
      <text x="${p.x.toFixed(1)}" y="${(p.y - 8).toFixed(1)}" text-anchor="middle" fill="var(--text-strong)" font-size="11">${p.b.perplexity.toFixed(2)}</text>
      <text x="${p.x.toFixed(1)}" y="${h - 8}" text-anchor="middle" fill="var(--muted)" font-size="10.5">${p.b.start}-${p.b.end}</text>`
      )
      .join("");
    return `
      <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:156px;display:block;margin-top:4px;">
        <line x1="${padL - 12}" y1="${padT + spanY}" x2="${w - padR + 12}" y2="${padT + spanY}" stroke="var(--border)" />
        <polyline fill="none" stroke="var(--accent)" stroke-width="2.2" points="${poly}" />
        ${dots}
      </svg>`;
  }

  function renderPerfLadderSvg(points) {
    if (!points || !points.length) return "";
    const w = 460;
    const h = 156;
    const padL = 48;
    const padR = 48;
    const padT = 22;
    const padB = 28;
    const spanX = w - padL - padR;
    const spanY = h - padT - padB;
    const maxTtft = Math.max(100, ...points.map((p) => p.ttft_ms)) * 1.12;
    const maxDec = Math.max(10, ...points.map((p) => p.decode_tps)) * 1.15;

    const ttftPts = points.map((p, i) => ({
      x: padL + (points.length === 1 ? spanX / 2 : (i / (points.length - 1)) * spanX),
      y: padT + spanY - (p.ttft_ms / maxTtft) * spanY,
      p,
    }));
    const decPts = points.map((p, i) => ({
      x: padL + (points.length === 1 ? spanX / 2 : (i / (points.length - 1)) * spanX),
      y: padT + spanY - (p.decode_tps / maxDec) * spanY,
      p,
    }));
    const ttftPoly = ttftPts.map((q) => `${q.x.toFixed(1)},${q.y.toFixed(1)}`).join(" ");
    const decPoly = decPts.map((q) => `${q.x.toFixed(1)},${q.y.toFixed(1)}`).join(" ");
    const labels = ttftPts
      .map(
        (q, i) => `
      <circle cx="${q.x.toFixed(1)}" cy="${q.y.toFixed(1)}" r="3.6" fill="var(--warn)"></circle>
      <text x="${q.x.toFixed(1)}" y="${Math.max(12, q.y - 7).toFixed(1)}" text-anchor="middle" fill="var(--warn)" font-size="10">${Math.round(q.p.ttft_ms)}ms</text>
      <circle cx="${decPts[i].x.toFixed(1)}" cy="${decPts[i].y.toFixed(1)}" r="3.6" fill="var(--success)"></circle>
      <text x="${decPts[i].x.toFixed(1)}" y="${Math.min(h - 22, decPts[i].y + 14).toFixed(1)}" text-anchor="middle" fill="var(--success)" font-size="10">${q.p.decode_tps.toFixed(0)} t/s</text>
      <text x="${q.x.toFixed(1)}" y="${h - 7}" text-anchor="middle" fill="var(--muted)" font-size="10.5">${q.p.prompt_tokens >= 1000 ? `${(q.p.prompt_tokens / 1000).toFixed(1)}K` : q.p.prompt_tokens}</text>`
      )
      .join("");
    return `
      <div class="card-sub" style="display:flex;gap:14px;margin-top:2px;">
        <span style="color:var(--warn);">● TTFT 首字延迟 (ms)</span>
        <span style="color:var(--success);">● Decode 吞吐 (tok/s)</span>
      </div>
      <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:156px;display:block;margin-top:2px;">
        <line x1="${padL - 12}" y1="${padT + spanY}" x2="${w - padR + 12}" y2="${padT + spanY}" stroke="var(--border)" />
        <polyline fill="none" stroke="var(--warn)" stroke-width="2" points="${ttftPoly}" />
        <polyline fill="none" stroke="var(--success)" stroke-width="2" points="${decPoly}" />
        ${labels}
      </svg>`;
  }

  function renderNiahCard(niah) {
    const lengths = niah.lengths || [];
    const depths = niah.depths || [];
    const cellMap = new Map();
    for (const c of niah.cells || []) {
      cellMap.set(`${c.target_length}:${c.depth_pct}`, c);
    }
    const ci = niah.ci95 || {};
    const head = `<tr><th class="nowrap">长度 (tok)</th>${depths.map((d) => `<th style="text-align:center;">${d}% 深度</th>`).join("")}<th class="nowrap">召回</th></tr>`;
    const rows = lengths
      .map((len) => {
        const cols = depths
          .map((d) => {
            const c = cellMap.get(`${len}:${d}`);
            if (!c) return `<td class="niah-cell">-</td>`;
            const tip = `实测 ${c.prompt_tokens} tok | TTFT ${c.ttft_ms}ms | Decode ${c.decode_tps} tok/s | 输出: ${c.output || "(空)"}`;
            return `<td title="${esc(tip)}"><div class="niah-cell ${c.passed ? "pass" : "miss"}">${c.passed ? "✓ 命中" : "✕ 漏检"}</div></td>`;
          })
          .join("");
        const lr = (niah.by_length || {})[String(len)];
        return `<tr><td class="nowrap"><strong>${len >= 1024 ? `${Math.round(len / 1024)}K` : len}</strong></td>${cols}<td class="nowrap"><strong>${pct(lr, 0)}</strong></td></tr>`;
      })
      .join("");
    return `
      <div class="card">
        <div class="card-label">长上下文大海捞针 (NIAH) 热力图 · 总召回 <strong>${pct(niah.recall, 1)}</strong><span class="ci-sub">(±${pct(ci.half_width, 1)}, ${niah.passed_cells}/${niah.total_cells})</span></div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>${head}</thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
        <div class="card-sub">悬停格点可查看实际 Prompt Token 数、TTFT 与模型回复；验证 QSA Stage-1 稀疏检索有效性。</div>
      </div>`;
  }

  function renderPerfLadderCard(perf) {
    const pts = perf.points || [];
    const rows = pts
      .map(
        (p) =>
          `<tr><td class="nowrap"><strong>${p.prompt_tokens}</strong></td><td>${num(p.ttft_ms, 0)} ms</td><td>${num(p.prefill_tps, 0)}</td><td><strong>${num(p.decode_tps, 1)}</strong></td><td>${num(p.tpot_ms, 1)} ms</td><td>${num(p.avg_tau, 2)}</td><td>${num(p.gpu_memory_gb, 2)} GiB</td></tr>`
      )
      .join("");
    return `
      <div class="card">
        <div class="card-label">性能阶梯压测 (TTFT / Prefill / Decode TPOT / 峰值显存 ${num(perf.peak_gpu_memory_gb, 2)} GiB)</div>
        ${renderPerfLadderSvg(pts)}
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th class="nowrap">Prompt tok</th><th>TTFT</th><th class="nowrap">Prefill t/s</th><th class="nowrap">Decode t/s</th><th>TPOT</th><th>τ</th><th>VRAM</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      </div>`;
  }

  function renderSelectedRun() {
    const run = evalState.selectedRun;
    if (!run) return;

    const progCard = $("evalProgressCard");
    const showProg = run.status === "running" || (run.logs && run.logs.length > 0);
    progCard.style.display = showProg ? "" : "none";
    if (showProg) {
      const prog = run.progress || {};
      $("evalProgStage").textContent = `${run.model} · ${prog.stage || run.status}`;
      $("evalProgMsg").textContent = `${prog.message || ""} (${run.duration_sec || 0}s)`;
      $("evalProgPct").textContent = `${prog.pct || 0}%`;
      $("evalProgPct").className =
        run.status === "completed" ? "badge ok" : run.status === "failed" ? "badge warn" : "badge";
      $("evalProgFill").style.width = `${prog.pct || 0}%`;
      const box = $("evalLogBox");
      box.textContent = (run.logs || []).join("\n");
      box.scrollTop = box.scrollHeight;
    }

    const res = run.results || {};
    const hasAnyResult =
      res.ppl || res.long_context_ppl || res.niah || res.perf_ladder ||
      (res.vla_openloop && res.vla_openloop.num_clips > 0) ||
      (res.native_suites && res.native_suites.length > 0) ||
      (res.benchmarks && res.benchmarks.length > 0) ||
      (res.mechanism_ab && Object.keys(res.mechanism_ab).length > 0);
    $("evalResultArea").style.display = hasAnyResult ? "" : "none";
    if (!hasAnyResult) return;

    const statusBadge =
      run.status === "completed"
        ? '<span class="badge ok">已完成</span>'
        : run.status === "running"
        ? '<span class="badge">评估中</span>'
        : `<span class="badge warn">${esc(run.status)}</span>`;
    const cfg = run.config || {};
    const tierNote = cfg.context_tier ? ` · 档位 ${cfg.context_tier}` : "";
    const stratNote = cfg.eval_enable_thinking === false ? " · 直出模式" : (cfg.eval_temperature > 0 ? ` · temp=${cfg.eval_temperature}` : "");
    $("evalResultHeading").innerHTML = `${esc(run.model)} 评估报告 ${statusBadge} <span class="card-sub" style="margin-left:8px;">${esc(run.started_at_str || "")} · 耗时 ${run.duration_sec || 0}s${esc(tierNote)}${esc(stratNote)}</span>`;

    // 0. Human-readable Evaluation Report Summary
    const summaryCard = $("evalSummaryCard");
    const sum = run.summary;
    if (sum && sum.dimensions && sum.dimensions.length) {
      const iconMap = { ok: "✅", warn: "⚠️", err: "❌" };
      const lvl = sum.grade_level || "ok";
      summaryCard.className = `card eval-summary-card ${lvl}`;
      const dimsHtml = sum.dimensions
        .map(
          (d) => `
        <div class="eval-dim-row">
          <span>${iconMap[d.level] || "•"}</span>
          <span class="eval-dim-name">${esc(d.name)}</span>
          <span>${esc(d.detail)}</span>
        </div>`
        )
        .join("");
      const hiHtml = (sum.highlights || []).length
        ? `<div class="eval-summary-col">
            <div class="eval-summary-col-title" style="color:var(--success);">✦ 核心亮点</div>
            <ul>${sum.highlights.map((h) => `<li>${esc(h)}</li>`).join("")}</ul>
          </div>`
        : "";
      const warnHtml = (sum.warnings || []).length
        ? `<div class="eval-summary-col">
            <div class="eval-summary-col-title" style="color:var(--warn);">⚡ 关注项与优化建议</div>
            <ul>${sum.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>
          </div>`
        : "";
      summaryCard.innerHTML = `
        <div class="eval-summary-head">
          <strong style="font-size:14px;">评估结论总结</strong>
          <span class="badge ${lvl}">${esc(sum.grade)}</span>
        </div>
        <div class="eval-summary-headline">${esc(sum.headline)}</div>
        <div class="eval-dim-list">${dimsHtml}</div>
        ${hiHtml || warnHtml ? `<div class="eval-summary-cols">${hiHtml}${warnHtml}</div>` : ""}`;
      summaryCard.style.display = "";
    } else {
      summaryCard.style.display = "none";
    }

    // 1. KPI cards
    const ov = res.overall || {};
    const ppl = res.ppl;
    const kpis = [];
    if (ov.overall_score !== undefined) {
      kpis.push({ label: "任务综合均分", val: pct(ov.overall_score), sub: `纯文本 ${pct(ov.text_avg_score)} · 多模态 ${pct(ov.vlm_avg_score)}` });
    }
    if (ppl) {
      kpis.push({
        label: "WikiText-2 PPL ↓",
        val: num(ppl.perplexity, 4),
        sub: `± ${num(ppl.perplexity_se, 4)} · Next-Tok Top1 ${pct(ppl.top1_accuracy)}`,
      });
    }
    if (ppl && ppl.has_kld) {
      kpis.push({
        label: `Mean KLD (vs ${run.config?.ref_model || "Ref"}) ↓`,
        val: `${num(ppl.mean_kld_nats, 5)} nats`,
        sub: `Delta PPL ${ppl.delta_ppl_pct >= 0 ? "+" : ""}${num(ppl.delta_ppl_pct, 2)}% · Top1一致 ${pct(ppl.top1_agreement)}`,
      });
    }
    if (ov.spec_exact_rate !== undefined || ov.cache_exact_rate !== undefined) {
      kpis.push({
        label: "引擎无损一致性",
        val: ov.spec_exact_rate !== undefined ? `投机 ${pct(ov.spec_exact_rate, 1)}` : `缓存 ${pct(ov.cache_exact_rate, 1)}`,
        sub: `${ov.spec_speedup ? `加速 ${ov.spec_speedup}x` : ""}${ov.cache_exact_rate !== undefined ? ` · 缓存一致 ${pct(ov.cache_exact_rate, 1)}` : ""}`,
      });
    }
    if (ov.truncation_rate !== undefined) {
      kpis.push({
        label: "思考健康度 ↓",
        val: `截断 ${pct(ov.truncation_rate, 1)}`,
        sub: `复读循环 ${pct(ov.repetition_loop_rate, 1)} · 均吞吐 ${num(ov.avg_output_tps, 1)} tok/s`,
      });
    }
    if (ov.niah_recall !== undefined) {
      const maxLen = Math.max(...((res.niah && res.niah.lengths) || [0]));
      kpis.push({
        label: "大海捞针 (NIAH) ↑",
        val: pct(ov.niah_recall, 1),
        sub: `最高 ${maxLen >= 1024 ? `${Math.round(maxLen / 1024)}K` : maxLen} tok · ${res.niah?.passed_cells || 0}/${res.niah?.total_cells || 0} 命中`,
      });
    }
    if (ov.native_avg_score !== undefined) {
      const parts = [];
      if (ov.tool_json_score !== undefined) parts.push(`工具/JSON ${pct(ov.tool_json_score, 0)}`);
      if (ov.multiturn_score !== undefined) parts.push(`多轮 ${pct(ov.multiturn_score, 0)}`);
      if (ov.vision_robust_score !== undefined) parts.push(`视觉 ${pct(ov.vision_robust_score, 0)}`);
      if (ov.golden_set_score !== undefined) parts.push(`回归集 ${pct(ov.golden_set_score, 0)}`);
      kpis.push({
        label: "工程专项套件 ↑",
        val: pct(ov.native_avg_score, 1),
        sub: parts.join(" · "),
      });
    }
    if (ov.peak_gpu_memory_gb !== undefined && !res.vla_openloop) {
      kpis.push({
        label: "阶梯压测 (TTFT / VRAM)",
        val: `${num(ov.peak_gpu_memory_gb, 1)} GiB`,
        sub: `TTFT ${num(ov.short_ttft_ms, 0)}→${num(ov.long_ttft_ms, 0)}ms · 最低 Decode ${num(ov.ladder_min_decode_tps, 1)} t/s`,
      });
    }
    if (res.vla_openloop && res.vla_openloop.num_clips) {
      const vla = res.vla_openloop;
      const hasReal = (vla.real_num_clips || 0) > 0 && vla.real_min_ade_5s_m !== null && vla.real_min_ade_5s_m !== undefined;
      kpis.push({
        label: hasReal ? `真实路采 minADE_${vla.num_samples}@5s ↓` : `VLA minADE_${vla.num_samples}@5s ↓`,
        val: hasReal
          ? `${num(vla.real_min_ade_5s_m, 3)} m`
          : vla.min_ade_5s_m !== null && vla.min_ade_5s_m !== undefined
          ? `${num(vla.min_ade_5s_m, 3)} m`
          : "-",
        sub: hasReal
          ? `${vla.real_num_clips} 真实场景 · 全部均值 ${num(vla.min_ade_5s_m, 3)}m · FDE@5s ${num(vla.real_min_fde_5s_m, 2)}m`
          : `1s ${num(vla.min_ade_1s_m, 2)}m · 3s ${num(vla.min_ade_3s_m, 2)}m · FDE@5s ${num(vla.min_fde_5s_m, 2)}m`,
      });
      kpis.push({
        label: "VLA 端到端延迟 (P50)",
        val: `${num(vla.e2e_p50_ms, 0)} ms`,
        sub: `${num(vla.control_hz_p50, 2)} Hz · P95 ${num(vla.e2e_p95_ms, 0)} ms · 显存 ${num(vla.peak_gpu_memory_gb, 2)} GiB`,
      });
      kpis.push({
        label: "VLA 算子分段 (P50)",
        val: `Expert ${num(vla.expert_p50_ms, 1)} ms`,
        sub: `Vision(22帧) ${num(vla.vision_p50_ms, 0)}ms · Prefill ${num(vla.prefill_tps_p50, 0)} t/s · CoT ${num(vla.decode_tps_p50, 1)} t/s`,
      });
    }
    $("evalKpiCards").innerHTML = kpis
      .map(
        (k) => `
      <div class="card">
        <div class="card-label">${esc(k.label)}</div>
        <div class="card-val">${esc(k.val)}</div>
        <div class="card-sub">${esc(k.sub)}</div>
      </div>`
      )
      .join("");

    // 2. Detail cards: PPL/KLD + Long-context bucket chart (2-column wide grid)
    const detailCards = [];
    if (ppl) {
      let kldRowsHtml = "";
      if (ppl.has_kld) {
        kldRowsHtml = `
          <tr><td class="nowrap">Mean KLD / P50 / P95</td><td>${num(ppl.mean_kld_nats, 5)} / ${num(ppl.kld_p50_nats, 5)} / ${num(ppl.kld_p95_nats, 5)} nats</td></tr>
          <tr><td class="nowrap">Ref PPL → Cand PPL</td><td>${num(ppl.ref_perplexity, 4)} → ${num(ppl.perplexity, 4)} (${ppl.delta_ppl_pct >= 0 ? "+" : ""}${num(ppl.delta_ppl_pct, 2)}%)</td></tr>
          <tr><td class="nowrap">Top-1 / Top-5 一致率</td><td>${pct(ppl.top1_agreement)} / ${pct(ppl.top5_agreement)}</td></tr>
          <tr><td class="nowrap">Max Logit Diff</td><td>${num(ppl.max_abs_logit_diff, 4)}</td></tr>`;
      }
      detailCards.push(`
        <div class="card">
          <div class="card-label">底层语言建模与量化保真度 (${esc(ppl.corpus_label || "corpus")})</div>
          <div class="table-wrap">
            <table class="data-table">
              <tbody>
                <tr><td class="nowrap">窗口与打分规模</td><td>${ppl.windows} 窗 (ctx=${ppl.context_size_tokens}, stride=${ppl.stride_tokens}) · ${ppl.scored_tokens} tokens</td></tr>
                <tr><td class="nowrap">Perplexity (PPL)</td><td><strong>${num(ppl.perplexity, 4)}</strong> ± ${num(ppl.perplexity_se, 4)} (NLL ${num(ppl.mean_nll, 4)})</td></tr>
                <tr><td class="nowrap">Next-Token Top-1 / 吞吐</td><td>${pct(ppl.top1_accuracy)} · ${num(ppl.scored_tok_per_sec, 1)} scored tok/s</td></tr>
                ${kldRowsHtml}
              </tbody>
            </table>
          </div>
        </div>`);
    }

    const longPpl = res.long_context_ppl;
    if (longPpl && longPpl.position_buckets && longPpl.position_buckets.length) {
      const bRows = longPpl.position_buckets
        .map(
          (b) =>
            `<tr><td class="nowrap">${b.start} – ${b.end}</td><td>${b.scored_tokens}</td><td><strong>${num(b.perplexity, 4)}</strong></td><td>${pct(b.top1_accuracy)}</td></tr>`
        )
        .join("");
      detailCards.push(`
        <div class="card">
          <div class="card-label">长上下文位置分桶 PPL（ctx=${longPpl.context_size_tokens}，检验 GDN/QSA 状态衰减）</div>
          ${renderBucketSvg(longPpl.position_buckets)}
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th class="nowrap">位置区间 (tok)</th><th class="nowrap">打分数</th><th>PPL</th><th class="nowrap">Top-1</th></tr></thead>
              <tbody>${bRows}</tbody>
            </table>
          </div>
        </div>`);
    }
    $("evalDetailGrid").innerHTML = detailCards.join("");
    $("evalDetailGrid").style.display = detailCards.length ? "" : "none";

    // 2.2 Long-context NIAH Heatmap + Performance Ladder Grid
    const lpCards = [];
    if (res.niah && res.niah.cells && res.niah.cells.length) {
      lpCards.push(renderNiahCard(res.niah));
    }
    if (res.perf_ladder && res.perf_ladder.points && res.perf_ladder.points.length) {
      lpCards.push(renderPerfLadderCard(res.perf_ladder));
    }
    $("evalLongPerfGrid").innerHTML = lpCards.join("");
    $("evalLongPerfGrid").style.display = lpCards.length ? "" : "none";

    // 2.5 Mechanism A/B dedicated full-width card
    const mech = res.mechanism_ab || {};
    const mechCard = $("evalMechCard");
    if (mech.speculative || mech.prefix_cache || mech.thinking) {
      const rows = [];
      if (mech.speculative) {
        const sp = mech.speculative;
        rows.push(
          `<tr><td class="nowrap"><strong>投机解码 A/B</strong></td><td>${pct(sp.exact_match_rate, 1)}</td><td>${num(sp.avg_word_f1, 4)}</td><td>${num(sp.base_tps, 1)} → <strong>${num(sp.spec_tps, 1)}</strong> tok/s (${sp.speedup}x, τ=${sp.avg_tau})</td></tr>`
        );
      }
      if (mech.prefix_cache) {
        const pc = mech.prefix_cache;
        rows.push(
          `<tr><td class="nowrap"><strong>多轮 Prefix Cache A/B</strong></td><td>${pct(pc.exact_match_rate, 1)}</td><td>${num(pc.avg_word_f1, 4)}</td><td>命中缓存 ${pc.cached_prefix_tokens} tok (Prefill ${pc.fresh_prefill_ms}ms → ${pc.cached_prefill_ms}ms)</td></tr>`
        );
      }
      if (mech.thinking) {
        const th = mech.thinking;
        rows.push(
          `<tr><td class="nowrap"><strong>思考模式 ON/OFF A/B</strong></td><td>ON ${pct(th.think_accuracy, 0)} / OFF ${pct(th.fast_accuracy, 0)}</td><td>-</td><td>Token ${num(th.avg_think_tokens, 0)} → ${num(th.avg_fast_tokens, 0)} · 直出提速 <strong>${th.latency_speedup}x</strong></td></tr>`
        );
      }
      mechCard.innerHTML = `
        <div class="card-label">引擎机制与策略对比 (A/B)</div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>机制</th><th>一致率 / 准确率</th><th>平均 WordF1</th><th>性能与成本收益</th></tr></thead>
            <tbody>${rows.join("")}</tbody>
          </table>
        </div>`;
      mechCard.style.display = "";
    } else {
      mechCard.style.display = "none";
    }

    // 2.8 Native engineering capability suites (Tool/JSON, Multi-Turn, Vision Robustness, Golden Set)
    const nativeSuites = res.native_suites || [];
    const nativeCard = $("evalNativeSuitesCard");
    if (nativeSuites.length) {
      const sRows = nativeSuites
        .map((s, idx) => {
          if (s.status === "failed") {
            return `<tr><td><strong>${esc(s.title || s.name)}</strong></td><td><span class="badge err">失败</span></td><td colspan="4" style="color:var(--danger);font-size:12px;">${esc((s.error || "").slice(0, 180))}</td></tr>`;
          }
          const ci = s.ci95 || {};
          const extra =
            s.name === "tool_json"
              ? `JSON 合法 ${pct(s.json_valid_rate, 0)} · 工具参数 ${pct(s.tool_call_accuracy, 0)}`
              : s.name === "vision_robust"
              ? `同图 ViT 缓存命中: ${s.vit_cache_hit ? "✓" : "✕"}`
              : `${s.passed}/${s.n_samples} 通过`;
          return `
            <tr>
              <td><strong>${esc(s.title || s.name)}</strong></td>
              <td><strong>${pct(s.score, 1)}</strong><span class="ci-sub">±${pct(ci.half_width, 1)}</span></td>
              <td>${s.passed || 0} / ${s.n_samples || 0}</td>
              <td>${esc(extra)}</td>
              <td class="nowrap">${num(s.latency_p50_sec, 2)}s / ${num(s.latency_p95_sec, 2)}s</td>
              <td><button onclick="window.OmniEval.showNativeBadCases(${idx})">🔍 Bad Cases (${(s.bad_cases || []).length})</button></td>
            </tr>`;
        })
        .join("");
      nativeCard.innerHTML = `
        <div class="card-label">工程专项能力套件（工具调用 / 多轮记忆 / 视觉边界鲁棒性 / 自定义业务回归）</div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>专项套件</th><th>得分 (±95% CI)</th><th>通过数</th><th>细分指标</th><th>P50/P95 延迟</th><th>抽查</th></tr></thead>
            <tbody>${sRows}</tbody>
          </table>
        </div>`;
      nativeCard.style.display = "";
    } else {
      nativeCard.style.display = "none";
    }

    // 2.9 Alpamayo VLA Open-Loop Trajectory & Video Replay Card
    const vla = res.vla_openloop;
    const vlaCard = $("evalVlaCard");
    if (vlaCard && vla && vla.clips && vla.clips.length) {
      const fmtM = (v) => (typeof v === "number" && Number.isFinite(v) ? `${v.toFixed(3)} m` : "-");
      const vRows = vla.clips
        .map((c, clipIdx) => {
          const previewUrl = c.preview_file
            ? `/v1/eval/runs/${encodeURIComponent(run.id)}/videos/${encodeURIComponent(c.preview_file)}`
            : "";
          const videoUrl = c.video_file
            ? `/v1/eval/runs/${encodeURIComponent(run.id)}/videos/${encodeURIComponent(c.video_file)}`
            : "";
          const mediaHtml = previewUrl
            ? `<img src="${previewUrl}" alt="${esc(c.clip_id)}" onclick="window.OmniEval.openVlaReplay(${clipIdx})" title="点击打开逐帧交互回放与误差曲线" style="width:260px;border-radius:6px;border:1px solid var(--border);display:block;background:#0b0f18;cursor:pointer;" />` +
              `<div class="card-sub" style="margin-top:4px;display:flex;gap:10px;align-items:center;">` +
              `<a href="javascript:void(0)" onclick="window.OmniEval.openVlaReplay(${clipIdx})" style="color:var(--accent);">🔍 逐帧回放</a>` +
              `<a href="${previewUrl}" target="_blank" rel="noopener" style="color:var(--muted);">↗ 原图</a>` +
              (videoUrl ? `<a href="${videoUrl}" download="${esc(c.video_file)}" style="color:var(--muted);">⬇ WebM</a>` : "") +
              `</div>`
            : videoUrl
            ? `<video src="${videoUrl}" controls preload="metadata" loop muted playsinline style="width:260px;border-radius:6px;border:1px solid var(--border);display:block;background:#0b0f18;"></video><div class="card-sub" style="margin-top:4px;"><a href="${videoUrl}" download="${esc(c.video_file)}" style="color:var(--accent);">⬇ 下载 WebM</a></div>`
            : `<span class="card-sub">无回放</span>`;
          const kindBadge = c.has_real_video
            ? `<span class="badge ok" style="font-size:10px;padding:1px 6px;margin-right:4px;">真实路采</span>`
            : `<span class="badge" style="font-size:10px;padding:1px 6px;margin-right:4px;">合成</span>`;
          return `
            <tr>
              <td>${kindBadge}<strong>${esc(c.title || c.clip_id)}</strong><div class="card-sub">${esc(c.source)} · ${esc(c.nav_text)}</div></td>
              <td class="nowrap"><strong>${fmtM(c.min_ade_5s_m)}</strong><div class="card-sub">1s ${fmtM(c.min_ade_1s_m)} · 3s ${fmtM(c.min_ade_3s_m)}</div></td>
              <td class="nowrap">${fmtM(c.min_fde_5s_m)}<div class="card-sub">6.4s ${fmtM(c.min_fde_6_4s_m)}</div></td>
              <td class="nowrap">${pct(c.action_oob_rate, 1)}</td>
              <td class="nowrap">${num(c.total_wall_ms, 0)} ms<div class="card-sub">V ${num(c.vision_time_ms, 0)} · P ${num(c.prefill_time_ms, 0)} · E ${num(c.expert_diffusion_time_ms, 0)}</div></td>
              <td style="max-width:260px;font-size:12px;white-space:pre-wrap;">${esc((c.reasoning_text || "").slice(0, 180))}</td>
              <td>${mediaHtml}</td>
            </tr>`;
        })
        .join("");
      vlaCard.innerHTML = `
        <div class="card-label">Alpamayo VLA 开环轨迹评测与视频回放（K=${vla.num_samples} 候选 · ${vla.diffusion_steps} 步流匹配 · 蓝=GT / 绿=最优预测 / 青=其他候选）</div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>场景 / 导航指令</th><th>minADE@5s ↓</th><th>minFDE@5s ↓</th><th>动作越界</th><th>耗时拆分</th><th>最优 CoT 推理</th><th>轨迹对比视频 (WebM)</th></tr></thead>
            <tbody>${vRows}</tbody>
          </table>
        </div>`;
      vlaCard.style.display = "";
    } else if (vlaCard) {
      vlaCard.style.display = "none";
    }

    // 3. Benchmarks table
    const benches = res.benchmarks || [];
    $("evalBenchCard").style.display = benches.length ? "" : "none";
    $("evalBenchBody").innerHTML = benches
      .map((b, idx) => {
        if (b.status === "failed") {
          return `
          <tr>
            <td><span class="badge">${esc(b.group)}</span></td>
            <td><strong>${esc(b.dataset)}</strong></td>
            <td><span class="badge err">失败</span></td>
            <td colspan="6" style="color:var(--danger);font-size:12px;">${esc((b.error || "执行异常").slice(0, 180))}</td>
            <td>-</td>
          </tr>`;
        }
        const ci = b.ci95;
        const ciHtml = ci && typeof ci.half_width === "number" ? `<span class="ci-sub">±${pct(ci.half_width, 1)}</span>` : "";
        const p50 = b.latency_p50_sec ?? b.avg_latency_sec;
        const p95 = b.latency_p95_sec ?? b.avg_latency_sec;
        return `
          <tr>
            <td><span class="badge">${esc(b.group)}</span></td>
            <td><strong>${esc(b.dataset)}</strong></td>
            <td class="nowrap"><strong>${pct(b.score)}</strong>${ciHtml}</td>
            <td>${b.n_samples || 0}</td>
            <td>${pct(b.truncation_rate, 1)}</td>
            <td>${pct(b.repetition_loop_rate, 1)}</td>
            <td>${Math.round(b.avg_output_tokens || 0)}</td>
            <td>${num(b.avg_output_tps, 1)}</td>
            <td class="nowrap">${num(p50, 1)}s / ${num(p95, 1)}s</td>
            <td><button onclick="window.OmniEval.showBadCases(${idx})">🔍 Bad Cases (${(b.bad_cases || []).length})</button></td>
          </tr>`;
      })
      .join("");
    $("evalBadCasesCard").style.display = "none";
  }

  function renderBadCasesList(title, badCases) {
    $("evalBadCasesTitle").textContent = `${title} Bad Cases 抽查（共 ${(badCases || []).length} 条）`;
    const body = $("evalBadCasesBody");
    if (!badCases || !badCases.length) {
      body.innerHTML = `<div class="card-sub">该套件所有样本均通过且无截断/复读！</div>`;
    } else {
      body.innerHTML = badCases
        .map(
          (c) => `
        <div class="bad-case-item">
          <div class="bad-case-meta">
            <span class="badge">${esc(c.subset)} #${esc(c.index)}</span>
            <span>期望/规则: <strong>${esc(c.target)}</strong></span>
            <span>提取/原因: <strong>${esc(c.extracted || "(空)")}</strong></span>
            ${c.is_truncated ? '<span class="badge warn">已截断</span>' : ""}
            ${c.is_loop ? '<span class="badge warn">疑似复读</span>' : ""}
          </div>
          <div class="bad-case-tail">${esc(c.prediction_tail || "(无输出)")}</div>
        </div>`
        )
        .join("");
    }
    $("evalBadCasesCard").style.display = "";
    $("evalBadCasesCard").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function showBadCases(benchIdx) {
    const run = evalState.selectedRun;
    if (!run || !run.results || !run.results.benchmarks) return;
    const b = run.results.benchmarks[benchIdx];
    if (!b) return;
    renderBadCasesList(b.dataset, b.bad_cases || []);
  }

  function showNativeBadCases(suiteIdx) {
    const run = evalState.selectedRun;
    if (!run || !run.results || !run.results.native_suites) return;
    const s = run.results.native_suites[suiteIdx];
    if (!s) return;
    renderBadCasesList(s.title || s.name, s.bad_cases || []);
  }

  function renderHistoryTable() {
    const tbody = $("evalHistoryBody");
    if (!evalState.runs.length) {
      tbody.innerHTML = `<tr><td colspan="11" style="color:var(--muted);text-align:center;">暂无历史评估记录，请选择上方模型点击「开始评估」。</td></tr>`;
      $("toggleCompareBtn").style.display = "none";
      return;
    }
    tbody.innerHTML = evalState.runs
      .map((r) => {
        const ov = r.overall || {};
        const checked = evalState.compareIds.has(r.id) ? "checked" : "";
        const isSel = evalState.selectedRunId === r.id;
        return `
        <tr style="${isSel ? "background:var(--accent-soft);" : ""}">
          <td><input type="checkbox" ${checked} onchange="window.OmniEval.toggleCompare('${esc(r.id)}', this.checked)" /></td>
          <td>${esc(r.started_at_str || "")}</td>
          <td><strong>${esc(r.model)}</strong></td>
          <td>${esc(r.config?.preset || "custom")}</td>
          <td><span class="badge ${r.status === "completed" ? "ok" : r.status === "failed" ? "warn" : ""}">${esc(r.status)}</span></td>
          <td>${ov.ppl !== undefined ? num(ov.ppl, 4) : "-"}</td>
          <td>${ov.mean_kld_nats !== undefined ? num(ov.mean_kld_nats, 5) : "-"}</td>
          <td>${ov.text_avg_score !== undefined ? pct(ov.text_avg_score) : "-"}</td>
          <td>${ov.vlm_avg_score !== undefined ? pct(ov.vlm_avg_score) : (ov.vla_min_ade_5s_m !== undefined ? `ADE ${num(ov.vla_min_ade_5s_m, 3)}m` : "-")}</td>
          <td>${r.duration_sec || 0}s</td>
          <td style="white-space:nowrap;">
            <button onclick="window.OmniEval.selectRun('${esc(r.id)}')">查看</button>
            ${r.status !== "running" ? `<button class="ghost" onclick="window.OmniEval.deleteRun('${esc(r.id)}')">🗑</button>` : ""}
          </td>
        </tr>`;
      })
      .join("");
    $("toggleCompareBtn").style.display = evalState.compareIds.size >= 2 ? "" : "none";
  }

  function renderComparison() {
    const box = $("evalCompareBox");
    const chosen = evalState.runs.filter((r) => evalState.compareIds.has(r.id));
    if (chosen.length < 2) {
      box.style.display = "none";
      return;
    }
    const rows = chosen
      .map((r) => {
        const ov = r.overall || {};
        const tier = r.config?.context_tier || "-";
        return `<tr>
          <td><strong>${esc(r.model)}</strong><div class="card-sub">${esc(r.started_at_str)} · ${esc(tier)}</div></td>
          <td>${ov.ppl !== undefined ? num(ov.ppl, 4) : "-"}</td>
          <td>${ov.mean_kld_nats !== undefined ? num(ov.mean_kld_nats, 5) : "-"}</td>
          <td>${ov.niah_recall !== undefined ? pct(ov.niah_recall, 1) : "-"}</td>
          <td>${ov.text_avg_score !== undefined ? pct(ov.text_avg_score) : "-"}</td>
          <td>${ov.vlm_avg_score !== undefined ? pct(ov.vlm_avg_score) : "-"}</td>
          <td>${ov.native_avg_score !== undefined ? pct(ov.native_avg_score, 1) : "-"}</td>
          <td>${ov.spec_speedup !== undefined ? `${ov.spec_speedup}x` : "-"}</td>
          <td>${ov.truncation_rate !== undefined ? pct(ov.truncation_rate, 1) : "-"}</td>
          <td>${ov.avg_output_tps !== undefined ? `${num(ov.avg_output_tps, 1)} tok/s` : "-"}</td>
        </tr>`;
      })
      .join("");
    box.innerHTML = `
      <div class="card-label">多模型横向对比（已选 ${chosen.length} 条）</div>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>模型 / 档位</th><th>PPL ↓</th><th>Mean KLD ↓</th><th>NIAH ↑</th><th>纯文本 ↑</th><th>VLM ↑</th><th>专项套件 ↑</th><th>投机加速</th><th>截断率 ↓</th><th>吞吐 ↑</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>`;
    box.style.display = "";
  }

  async function loadSelectedGoldenIntoEditor() {
    const sid = $("evalGoldenSelect").value;
    if (!sid) {
      $("goldenSetId").value = "";
      $("goldenSetName").value = "";
      $("goldenCasesInput").value = "";
      return;
    }
    const res = await fetch(`/v1/eval/golden-sets/${encodeURIComponent(sid)}`);
    if (!res.ok) return;
    const data = await res.json();
    const gs = data.golden_set;
    if (!gs) return;
    $("goldenSetId").value = gs.id || "";
    $("goldenSetName").value = gs.name || "";
    $("goldenCasesInput").value = (gs.cases || []).map((c) => JSON.stringify(c)).join("\n");
  }

  async function saveGoldenSet() {
    const id = $("goldenSetId").value.trim();
    const name = $("goldenSetName").value.trim() || id;
    const rawCases = $("goldenCasesInput").value.trim();
    if (!id || !rawCases) {
      notify("请填写题库 ID 和至少一条 JSONL 用例", "err");
      return;
    }
    try {
      const res = await fetch("/v1/eval/golden-sets", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id, name, cases: rawCases }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error?.message || "保存失败");
      renderGoldenSelect(data.golden_sets || []);
      $("evalGoldenSelect").value = data.golden_set.id;
      notify(`已保存自定义回归集 ${data.golden_set.name} (${data.golden_set.cases.length} 题)`, "ok");
    } catch (err) {
      notify("保存回归集失败: " + err.message, "err");
    }
  }

  async function deleteGoldenSet() {
    const id = $("goldenSetId").value.trim() || $("evalGoldenSelect").value;
    if (!id) return;
    const res = await fetch(`/v1/eval/golden-sets/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (!res.ok) {
      notify("删除回归集失败", "err");
      return;
    }
    await loadPresets();
    $("evalGoldenSelect").value = "";
    $("goldenSetId").value = "";
    $("goldenSetName").value = "";
    $("goldenCasesInput").value = "";
    notify(`已删除回归集 ${id}`, "ok");
  }

  async function startEvaluation() {
    const textDatasets = Array.from(document.querySelectorAll("input[data-eval-group='text']:checked")).map((e) => e.value);
    const vlmDatasets = Array.from(document.querySelectorAll("input[data-eval-group='vlm']:checked")).map((e) => e.value);
    const targetModel = $("evalModelSelect").value;
    const isVla = modelCategory(targetModel) === "vla";
    const payload = {
      model: targetModel,
      ref_model: isVla ? "" : $("evalRefModelSelect").value,
      preset: $("evalPresetSelect").value,
      enable_ppl: !isVla && $("evalChkPpl").checked,
      ppl_windows: Number($("evalPplWindows").value) || 4,
      enable_long_ppl: !isVla && $("evalChkLongPpl").checked,
      long_context_size: Number($("evalLongCtx").value) || 2048,
      long_bucket_size: Math.max(256, Math.floor((Number($("evalLongCtx").value) || 2048) / 4)),
      enable_spec_ab: !isVla && $("evalChkSpecAb").checked,
      enable_cache_ab: !isVla && $("evalChkCacheAb").checked,
      enable_thinking_ab: !isVla && $("evalChkThinkAb").checked,
      enable_niah: !isVla && $("evalChkNiah").checked,
      niah_lengths: $("evalNiahLengths").value,
      enable_perf_ladder: !isVla && $("evalChkPerfLadder").checked,
      perf_lengths: $("evalPerfLengths").value,
      enable_tool_json: !isVla && $("evalChkToolJson").checked,
      enable_multiturn: !isVla && $("evalChkMultiturn").checked,
      enable_vision_robust: $("evalChkVisionRobust").checked,
      enable_vla_openloop: isVla && $("evalChkVla") ? $("evalChkVla").checked : false,
      vla_clip_ids: isVla
        ? Array.from(document.querySelectorAll("input[data-eval-group='vla_clip']:checked")).map((e) => e.value)
        : [],
      vla_num_samples: $("evalVlaSamples") ? Number($("evalVlaSamples").value) || 6 : 6,
      vla_diffusion_steps: $("evalVlaSteps") ? Number($("evalVlaSteps").value) || 10 : 10,
      vla_temperature: $("evalVlaTemp") ? Number($("evalVlaTemp").value) : 0.6,
      vla_top_p: $("evalVlaTopP") ? Number($("evalVlaTopP").value) || 0.98 : 0.98,
      vla_render_video: $("evalChkVlaVideo") ? $("evalChkVlaVideo").checked : true,
      golden_set_id: isVla ? "" : ($("evalGoldenSelect").value || ""),
      eval_enable_thinking: !isVla && $("evalChkEnableThinking").checked,
      eval_temperature: Number($("evalTemp").value) || 0,
      eval_top_p: Number($("evalTopP").value) || 1.0,
      eval_presence_penalty: Number($("evalPenalty").value) || 0,
      text_datasets: isVla ? [] : textDatasets,
      vlm_datasets: vlmDatasets,
      limit: Number($("evalLimit").value) || 3,
      max_tokens: Number($("evalMaxTokens").value) || 3072,
    };
    try {
      const res = await fetch("/v1/eval/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error?.message || "启动失败");
      evalState.activeRunId = data.run.id;
      evalState.selectedRunId = data.run.id;
      evalState.selectedRun = data.run;
      syncButtons();
      renderSelectedRun();
      await loadRuns();
      ensurePolling();
      notify(`已启动模型 ${payload.model} 的评估任务`, "ok");
    } catch (err) {
      notify("启动评估失败: " + err.message, "err");
    }
  }

  async function cancelEvaluation() {
    if (!evalState.activeRunId) return;
    try {
      await fetch(`/v1/eval/runs/${encodeURIComponent(evalState.activeRunId)}/cancel`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      notify("已发送停止评估请求", "ok");
    } catch (err) {
      notify("取消失败: " + err.message, "err");
    }
  }

  async function loadVlaClips() {
    if (!$("evalVlaClipChips")) return;
    try {
      const res = await fetch("/v1/eval/vla/clips");
      if (!res.ok) return;
      const data = await res.json();
      const local = data.local_clips || [];
      $("evalVlaClipChips").innerHTML = local
        .map(
          (c) => `
        <label class="eval-chip" title="${esc(c.nav_text)} (${c.num_frames} 帧)">
          <input type="checkbox" data-eval-group="vla_clip" value="${esc(c.clip_id)}" checked />
          <span style="color:${c.has_real_video ? "#34d399" : "var(--muted)"};font-size:11px;font-weight:600;">${c.has_real_video ? "真实" : "合成"}</span>
          <span>${esc(c.title || c.clip_id)}</span>
        </label>`
        )
        .join("");
      const sel = $("evalVlaNurecSelect");
      if (sel) {
        const prev = sel.value;
        const remoteList = data.modelscope_ncore || data.modelscope_nurec || [];
        sel.innerHTML =
          `<option value="">选择 ModelScope NCore 真实路采场景 (~17MB/场景)...</option>` +
          remoteList
            .map(
              (n) =>
                `<option value="${esc(n.clip_id)}">${esc(n.clip_id)}${n.clip_ready ? " [已导入真实路采]" : ""}</option>`
            )
            .join("");
        if (prev) sel.value = prev;
      }
      const st = data.download_status || {};
      if ($("evalVlaDownloadStatus")) {
        $("evalVlaDownloadStatus").textContent = st.error
          ? `失败: ${st.error}`
          : st.active
          ? `${st.message} (${st.pct}%)`
          : st.message || "";
      }
    } catch (_) {}
  }

  async function downloadVlaNurecClip() {
    const cid = $("evalVlaNurecSelect") ? $("evalVlaNurecSelect").value : "";
    if (!cid) {
      notify("请先选择一个 ModelScope NCore 真实场景 ID", "err");
      return;
    }
    const t0Sec = $("evalVlaT0Sec") ? Math.max(2.5, Math.min(13.0, Number($("evalVlaT0Sec").value) || 4.0)) : 4.0;
    try {
      const res = await fetch("/v1/eval/vla/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ clip_id: cid, t0_s: t0Sec }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error?.message || "拉取失败");
      notify(`已开始 Range 按需拉取真实场景 ${cid.slice(0, 8)} (t0=${t0Sec}s, ~17MB)`, "ok");
      const timer = setInterval(async () => {
        await loadVlaClips();
        const r = await fetch("/v1/eval/vla/clips");
        if (r.ok) {
          const d = await r.json();
          if (!d.download_status?.active) {
            clearInterval(timer);
            if (!d.download_status?.error) notify(`真实路采场景 ${cid.slice(0, 8)} 已导入就绪`, "ok");
          }
        }
      }, 1500);
    } catch (err) {
      notify("拉取真实场景失败: " + err.message, "err");
    }
  }

  const vlaReplay = { clip: null, previewBaseUrl: "", step: 0, playing: false, timer: null };

  function stopVlaReplayTimer() {
    if (vlaReplay.timer) {
      clearInterval(vlaReplay.timer);
      vlaReplay.timer = null;
    }
    vlaReplay.playing = false;
    if ($("vlaPlayPauseBtn")) $("vlaPlayPauseBtn").textContent = "▶ 播放";
  }

  function renderVlaReplayFrame() {
    const clip = vlaReplay.clip;
    const canvas = $("vlaReplayCanvas");
    if (!clip || !canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    const bevH = 228;
    const rep = clip.replay || {};
    const hist = rep.history_xy || [];
    const gt = rep.gt_xy || [];
    const best = rep.best_xy || [];
    const cands = rep.candidates_xy || [];
    const errs = rep.step_errors_m || [];
    const total = Math.max(1, best.length || gt.length || 64);
    const step = Math.max(0, Math.min(total - 1, vlaReplay.step));

    if ($("vlaStepSlider")) {
      $("vlaStepSlider").max = String(total - 1);
      $("vlaStepSlider").value = String(step);
    }
    if ($("vlaStepLabel")) $("vlaStepLabel").textContent = `${(step * 0.1).toFixed(1)}s`;
    if (vlaReplay.previewBaseUrl && $("vlaReplayImg")) {
      const targetSrc = `${vlaReplay.previewBaseUrl}?frame=${step}`;
      if ($("vlaReplayImg").dataset.frameSrc !== targetSrc) {
        $("vlaReplayImg").dataset.frameSrc = targetSrc;
        $("vlaReplayImg").src = targetSrc;
      }
    }

    ctx.fillStyle = "#0e1420";
    ctx.fillRect(0, 0, W, H);

    // 1. Top: Full-range BEV (history + GT + all candidates + 10m grid)
    const xs = [0];
    const ys = [0];
    [hist, gt, best, ...cands].forEach((arr) => arr.forEach((p) => { xs.push(p[0]); ys.push(p[1]); }));
    const minX = Math.min(...xs) - 2;
    const maxX = Math.max(...xs) + 4;
    const maxAbsY = Math.max(8, ...ys.map((y) => Math.abs(y))) + 3;
    const pad = 18;
    const scale = Math.min((bevH - 2 * pad) / Math.max(1, maxX - minX), (W - 2 * pad) / Math.max(1, 2 * maxAbsY));
    const toX = (wy) => W * 0.5 - wy * scale;
    const toY = (wx) => bevH - pad + minX * scale - wx * scale;

    ctx.strokeStyle = "rgba(95,115,145,0.28)";
    ctx.lineWidth = 1;
    ctx.font = "10px monospace";
    ctx.fillStyle = "#8aa0c0";
    for (let gx = Math.ceil(minX / 10) * 10; gx <= maxX; gx += 10) {
      const py = toY(gx);
      if (py > 8 && py < bevH - 6) {
        ctx.beginPath(); ctx.moveTo(8, py); ctx.lineTo(W - 8, py); ctx.stroke();
        ctx.fillText(`${gx}m`, 10, py - 2);
      }
    }
    for (const gy of [-20, -10, 0, 10, 20]) {
      const px = toX(gy);
      if (px > 12 && px < W - 12) {
        ctx.beginPath(); ctx.moveTo(px, 8); ctx.lineTo(px, bevH - 4); ctx.stroke();
      }
    }
    const drawPath = (arr, color, lw) => {
      if (arr.length < 2) return;
      ctx.strokeStyle = color; ctx.lineWidth = lw;
      ctx.beginPath();
      arr.forEach((p, i) => (i === 0 ? ctx.moveTo(toX(p[1]), toY(p[0])) : ctx.lineTo(toX(p[1]), toY(p[0]))));
      ctx.stroke();
    };
    drawPath(hist, "rgba(130,165,230,0.8)", 2);
    cands.forEach((c, idx) => { if (idx !== clip.best_candidate_idx) drawPath(c, "rgba(80,230,240,0.35)", 1.3); });
    drawPath(gt, "#4ba5ff", 3);
    drawPath(best, "#23f096", 3);

    const gPt = gt[step];
    const pPt = best[step];
    if (gPt && pPt) {
      ctx.strokeStyle = "#ff5a5a"; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(toX(gPt[1]), toY(gPt[0])); ctx.lineTo(toX(pPt[1]), toY(pPt[0])); ctx.stroke();
    }
    if (gPt) {
      ctx.fillStyle = "#4ba5ff"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(toX(gPt[1]), toY(gPt[0]), 4.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }
    if (pPt) {
      ctx.fillStyle = "#ffeb41"; ctx.strokeStyle = "#142819"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(toX(pPt[1]), toY(pPt[0]), 4.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }

    // 2. Bottom: Instantaneous L2 error curve err(t) across 0..6.3s
    const cTop = bevH + 10;
    const cH = H - cTop - 16;
    ctx.strokeStyle = "rgba(140,160,190,0.3)"; ctx.lineWidth = 1;
    ctx.strokeRect(26, cTop, W - 36, cH);
    if (errs.length >= 2) {
      const maxE = Math.max(0.5, ...errs) * 1.1;
      ctx.strokeStyle = "#ff8a4c"; ctx.lineWidth = 2;
      ctx.beginPath();
      errs.forEach((e, i) => {
        const px = 26 + (i / (errs.length - 1)) * (W - 36);
        const py = cTop + cH - (e / maxE) * cH;
        i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
      });
      ctx.stroke();
      const curX = 26 + (step / Math.max(1, errs.length - 1)) * (W - 36);
      ctx.strokeStyle = "#ffeb41"; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(curX, cTop); ctx.lineTo(curX, cTop + cH); ctx.stroke();
      ctx.fillStyle = "#9bb0cc"; ctx.font = "10px monospace";
      ctx.fillText(`err(t) max ${maxE.toFixed(2)}m`, 30, cTop + 11);
    }

    const curErr = errs[step];
    if ($("vlaReplayMetrics")) {
      const gStr = gPt ? `(${gPt[0].toFixed(2)}, ${gPt[1].toFixed(2)})` : "-";
      const pStr = pPt ? `(${pPt[0].toFixed(2)}, ${pPt[1].toFixed(2)})` : "-";
      $("vlaReplayMetrics").textContent =
        `t=${(step * 0.1).toFixed(1)}s | err=${curErr !== undefined ? curErr.toFixed(3) + "m" : "-"} | GT=${gStr} | Pred=${pStr}`;
    }
  }

  function startVlaReplayTimer() {
    stopVlaReplayTimer();
    vlaReplay.playing = true;
    if ($("vlaPlayPauseBtn")) $("vlaPlayPauseBtn").textContent = "⏸ 暂停";
    vlaReplay.timer = setInterval(() => {
      const total = (vlaReplay.clip?.replay?.best_xy || []).length || 64;
      vlaReplay.step = (vlaReplay.step + 1) % total;
      renderVlaReplayFrame();
    }, 100);
  }

  function closeVlaReplay() {
    stopVlaReplayTimer();
    const modal = $("vlaReplayModal");
    if (modal) modal.classList.remove("open");
  }

  function openVlaReplay(clipIdx) {
    const run = evalState.selectedRun;
    const clip = run?.results?.vla_openloop?.clips?.[clipIdx];
    if (!clip) return;
    vlaReplay.clip = clip;
    vlaReplay.step = 0;
    const previewUrl = clip.preview_file
      ? `/v1/eval/runs/${encodeURIComponent(run.id)}/videos/${encodeURIComponent(clip.preview_file)}`
      : "";
    vlaReplay.previewBaseUrl = previewUrl;
    const videoUrl = clip.video_file
      ? `/v1/eval/runs/${encodeURIComponent(run.id)}/videos/${encodeURIComponent(clip.video_file)}`
      : "";
    $("vlaReplayTitle").textContent = `${clip.title || clip.clip_id} — 逐帧交互轨迹回放`;
    $("vlaReplaySub").textContent = `Nav: ${clip.nav_text || "-"} · minADE@5s=${num(clip.min_ade_5s_m, 3)}m · CoT: ${(clip.reasoning_text || "").trim()}`;
    $("vlaReplayImg").dataset.frameSrc = "";
    $("vlaReplayImg").src = previewUrl ? `${previewUrl}?frame=0` : "";
    $("vlaReplayWebpLink").href = previewUrl || "#";
    $("vlaReplayWebmLink").href = videoUrl || "#";
    $("vlaReplayWebmLink").style.display = videoUrl ? "" : "none";
    $("vlaReplayModal").classList.add("open");
    renderVlaReplayFrame();
    startVlaReplayTimer();
  }

  function bindEvalEvents() {
    if (evalState.initialized) return;
    evalState.initialized = true;
    $("evalPresetSelect").onchange = (e) => applyPresetToForm(e.target.value);
    $("evalModelSelect").onchange = (e) => {
      syncModelCategoryUi(e.target.value, false);
    };
    if ($("downloadVlaClipBtn")) $("downloadVlaClipBtn").onclick = downloadVlaNurecClip;
    if ($("closeVlaReplayBtn")) $("closeVlaReplayBtn").onclick = closeVlaReplay;
    if ($("vlaReplayModal")) {
      $("vlaReplayModal").onclick = (e) => { if (e.target === $("vlaReplayModal")) closeVlaReplay(); };
    }
    if ($("vlaPlayPauseBtn")) {
      $("vlaPlayPauseBtn").onclick = () => (vlaReplay.playing ? stopVlaReplayTimer() : startVlaReplayTimer());
    }
    if ($("vlaStepPrevBtn")) {
      $("vlaStepPrevBtn").onclick = () => {
        stopVlaReplayTimer();
        vlaReplay.step = Math.max(0, vlaReplay.step - 1);
        renderVlaReplayFrame();
      };
    }
    if ($("vlaStepNextBtn")) {
      $("vlaStepNextBtn").onclick = () => {
        stopVlaReplayTimer();
        const total = (vlaReplay.clip?.replay?.best_xy || []).length || 64;
        vlaReplay.step = Math.min(total - 1, vlaReplay.step + 1);
        renderVlaReplayFrame();
      };
    }
    if ($("vlaStepSlider")) {
      $("vlaStepSlider").oninput = (e) => {
        stopVlaReplayTimer();
        vlaReplay.step = Number(e.target.value) || 0;
        renderVlaReplayFrame();
      };
    }
    $("startEvalBtn").onclick = startEvaluation;
    $("cancelEvalBtn").onclick = cancelEvaluation;
    $("refreshEvalBtn").onclick = async () => {
      await loadPresets();
      await loadVlaClips();
      await loadRuns();
    };
    $("closeBadCasesBtn").onclick = () => { $("evalBadCasesCard").style.display = "none"; };
    $("toggleCompareBtn").onclick = renderComparison;
    $("exportEvalMdBtn").onclick = () => {
      if (!evalState.selectedRunId) return;
      window.location.href = `/v1/eval/runs/${encodeURIComponent(evalState.selectedRunId)}/export`;
    };
    $("copyEvalMdBtn").onclick = async () => {
      if (!evalState.selectedRunId) return;
      const res = await fetch(`/v1/eval/runs/${encodeURIComponent(evalState.selectedRunId)}/export`);
      if (!res.ok) return;
      const md = await res.text();
      await navigator.clipboard.writeText(md);
      notify("已复制 Markdown 评估报告", "ok");
    };
    $("toggleGoldenEditorBtn").onclick = async () => {
      const box = $("evalGoldenEditorBox");
      const opening = box.style.display === "none";
      box.style.display = opening ? "flex" : "none";
      if (opening) await loadSelectedGoldenIntoEditor();
    };
    $("evalGoldenSelect").onchange = () => {
      if ($("evalGoldenEditorBox").style.display !== "none") loadSelectedGoldenIntoEditor();
    };
    $("saveGoldenBtn").onclick = saveGoldenSet;
    $("deleteGoldenBtn").onclick = deleteGoldenSet;
    $("importGoldenFileBtn").onclick = () => $("goldenFileInput").click();
    $("goldenFileInput").onchange = async (e) => {
      const f = e.target.files && e.target.files[0];
      if (!f) return;
      const text = await f.text();
      $("goldenCasesInput").value = text;
      if (!$("goldenSetId").value.trim()) {
        $("goldenSetId").value = f.name.replace(/\.[^.]+$/, "");
      }
      if (!$("goldenSetName").value.trim()) {
        $("goldenSetName").value = f.name;
      }
      e.target.value = "";
    };
  }

  window.OmniEval = {
    onEnter: async () => {
      bindEvalEvents();
      await loadPresets();
      await loadVlaClips();
      await loadRuns();
    },
    onModelSwitched: async (modelKey) => {
      await loadPresets();
      if (modelKey && $("evalModelSelect")) {
        $("evalModelSelect").value = modelKey;
        syncModelCategoryUi(modelKey, false);
      }
    },
    onLeave: () => {
      stopPolling();
      closeVlaReplay();
    },
    openVlaReplay,
    selectRun: async (id) => {
      evalState.selectedRunId = id;
      renderHistoryTable();
      await loadRunDetail(id);
    },
    deleteRun: async (id) => {
      const res = await fetch(`/v1/eval/runs/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (!res.ok) {
        const d = await res.json().catch(() => ({}));
        notify(d.error?.message || "删除失败", "err");
        return;
      }
      evalState.compareIds.delete(id);
      if (evalState.selectedRunId === id) {
        evalState.selectedRunId = null;
        evalState.selectedRun = null;
        $("evalResultArea").style.display = "none";
      }
      await loadRuns();
      notify("已删除评估记录", "ok");
    },
    toggleCompare: (id, checked) => {
      if (checked) evalState.compareIds.add(id);
      else evalState.compareIds.delete(id);
      $("toggleCompareBtn").style.display = evalState.compareIds.size >= 2 ? "" : "none";
      if (evalState.compareIds.size < 2) $("evalCompareBox").style.display = "none";
    },
    showBadCases,
    showNativeBadCases,
  };
})();
