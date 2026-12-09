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

  function applyPresetToForm(presetKey) {
    if (!evalState.presets || !evalState.presets.presets[presetKey]) return;
    const p = evalState.presets.presets[presetKey];
    $("evalPresetDesc").textContent = p.description || "";
    $("evalChkPpl").checked = !!p.enable_ppl;
    $("evalPplWindows").value = p.ppl_windows ?? 4;
    $("evalChkLongPpl").checked = !!p.enable_long_ppl;
    $("evalLongCtx").value = p.long_context_size ?? 2048;
    $("evalChkSpecAb").checked = !!p.enable_spec_ab;
    $("evalChkCacheAb").checked = !!p.enable_cache_ab;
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
    const refSel = $("evalRefModelSelect");
    const prevModel = modelSel.value || data.active_model;
    const prevRef = refSel.value || "";
    modelSel.innerHTML = (data.models || [])
      .map((m) => `<option value="${esc(m)}">${esc(m)}${m === data.active_model ? " (当前已加载)" : ""}</option>`)
      .join("");
    modelSel.value = prevModel || (data.models && data.models[0]) || "";

    refSel.innerHTML =
      `<option value="">不对比参考模型</option>` +
      (data.models || []).map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
    refSel.value = prevRef;

    const presetSel = $("evalPresetSelect");
    if (!presetSel.options.length) {
      presetSel.innerHTML = Object.entries(data.presets || {})
        .map(([k, v]) => `<option value="${esc(k)}">${esc(v.name)}</option>`)
        .join("");
      presetSel.value = "quick";
      renderDatasetChips("evalTextDatasets", data.text_benchmarks || [], "text");
      renderDatasetChips("evalVlmDatasets", data.vlm_benchmarks || [], "vlm");
      applyPresetToForm("quick");
    }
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
      res.ppl || res.long_context_ppl || (res.benchmarks && res.benchmarks.length > 0) ||
      (res.mechanism_ab && Object.keys(res.mechanism_ab).length > 0);
    $("evalResultArea").style.display = hasAnyResult ? "" : "none";
    if (!hasAnyResult) return;

    const statusBadge =
      run.status === "completed"
        ? '<span class="badge ok">已完成</span>'
        : run.status === "running"
        ? '<span class="badge">评估中</span>'
        : `<span class="badge warn">${esc(run.status)}</span>`;
    $("evalResultHeading").innerHTML = `${esc(run.model)} 评估报告 ${statusBadge} <span class="card-sub" style="margin-left:8px;">${esc(run.started_at_str || "")} · 耗时 ${run.duration_sec || 0}s</span>`;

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

    // 2.5 Mechanism A/B dedicated full-width card
    const mech = res.mechanism_ab || {};
    const mechCard = $("evalMechCard");
    if (mech.speculative || mech.prefix_cache) {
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
      mechCard.innerHTML = `
        <div class="card-label">引擎机制无损回归 (A/B)</div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>机制</th><th>精确一致率</th><th>平均 WordF1</th><th>性能与缓存收益</th></tr></thead>
            <tbody>${rows.join("")}</tbody>
          </table>
        </div>`;
      mechCard.style.display = "";
    } else {
      mechCard.style.display = "none";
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
            <td colspan="5" style="color:var(--danger);font-size:12px;">${esc((b.error || "执行异常").slice(0, 180))}</td>
            <td>-</td>
          </tr>`;
        }
        return `
          <tr>
            <td><span class="badge">${esc(b.group)}</span></td>
            <td><strong>${esc(b.dataset)}</strong></td>
            <td><strong>${pct(b.score)}</strong></td>
            <td>${b.n_samples || 0}</td>
            <td>${pct(b.truncation_rate, 1)}</td>
            <td>${pct(b.repetition_loop_rate, 1)}</td>
            <td>${Math.round(b.avg_output_tokens || 0)}</td>
            <td>${num(b.avg_output_tps, 1)}</td>
            <td><button onclick="window.OmniEval.showBadCases(${idx})">🔍 Bad Cases (${(b.bad_cases || []).length})</button></td>
          </tr>`;
      })
      .join("");
    $("evalBadCasesCard").style.display = "none";
  }

  function showBadCases(benchIdx) {
    const run = evalState.selectedRun;
    if (!run || !run.results || !run.results.benchmarks) return;
    const b = run.results.benchmarks[benchIdx];
    if (!b) return;
    $("evalBadCasesTitle").textContent = `${b.dataset} Bad Cases 抽查（共 ${(b.bad_cases || []).length} 条）`;
    const body = $("evalBadCasesBody");
    if (!b.bad_cases || !b.bad_cases.length) {
      body.innerHTML = `<div class="card-sub">该数据集所有样本均答对且无截断/复读！</div>`;
    } else {
      body.innerHTML = b.bad_cases
        .map(
          (c) => `
        <div class="bad-case-item">
          <div class="bad-case-meta">
            <span class="badge">${esc(c.subset)} #${esc(c.index)}</span>
            <span>标答: <strong>${esc(c.target)}</strong></span>
            <span>提取: <strong>${esc(c.extracted || "(空)")}</strong></span>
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
          <td>${ov.vlm_avg_score !== undefined ? pct(ov.vlm_avg_score) : "-"}</td>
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
        return `<tr>
          <td><strong>${esc(r.model)}</strong><div class="card-sub">${esc(r.started_at_str)}</div></td>
          <td>${ov.ppl !== undefined ? num(ov.ppl, 4) : "-"}</td>
          <td>${ov.mean_kld_nats !== undefined ? num(ov.mean_kld_nats, 5) : "-"}</td>
          <td>${ov.text_avg_score !== undefined ? pct(ov.text_avg_score) : "-"}</td>
          <td>${ov.vlm_avg_score !== undefined ? pct(ov.vlm_avg_score) : "-"}</td>
          <td>${ov.spec_speedup !== undefined ? `${ov.spec_speedup}x` : "-"}</td>
          <td>${ov.truncation_rate !== undefined ? pct(ov.truncation_rate, 1) : "-"}</td>
          <td>${ov.avg_output_tps !== undefined ? `${num(ov.avg_output_tps, 1)} tok/s` : "-"}</td>
        </tr>`;
      })
      .join("");
    box.innerHTML = `
      <div class="card-label">多模型横向对比（已选 ${chosen.length} 条）</div>
      <table class="data-table">
        <thead><tr><th>模型</th><th>PPL ↓</th><th>Mean KLD ↓</th><th>纯文本均分 ↑</th><th>VLM 均分 ↑</th><th>投机加速</th><th>截断率 ↓</th><th>吞吐 ↑</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
    box.style.display = "";
  }

  async function startEvaluation() {
    const textDatasets = Array.from(document.querySelectorAll("input[data-eval-group='text']:checked")).map((e) => e.value);
    const vlmDatasets = Array.from(document.querySelectorAll("input[data-eval-group='vlm']:checked")).map((e) => e.value);
    const payload = {
      model: $("evalModelSelect").value,
      ref_model: $("evalRefModelSelect").value,
      preset: $("evalPresetSelect").value,
      enable_ppl: $("evalChkPpl").checked,
      ppl_windows: Number($("evalPplWindows").value) || 4,
      enable_long_ppl: $("evalChkLongPpl").checked,
      long_context_size: Number($("evalLongCtx").value) || 2048,
      long_bucket_size: Math.max(256, Math.floor((Number($("evalLongCtx").value) || 2048) / 4)),
      enable_spec_ab: $("evalChkSpecAb").checked,
      enable_cache_ab: $("evalChkCacheAb").checked,
      text_datasets: textDatasets,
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

  function bindEvalEvents() {
    if (evalState.initialized) return;
    evalState.initialized = true;
    $("evalPresetSelect").onchange = (e) => applyPresetToForm(e.target.value);
    $("startEvalBtn").onclick = startEvaluation;
    $("cancelEvalBtn").onclick = cancelEvaluation;
    $("refreshEvalBtn").onclick = async () => {
      await loadPresets();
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
  }

  window.OmniEval = {
    onEnter: async () => {
      bindEvalEvents();
      await loadPresets();
      await loadRuns();
    },
    onLeave: () => {
      stopPolling();
    },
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
  };
})();
