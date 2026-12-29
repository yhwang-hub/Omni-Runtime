/* Omni-Runtime Web Workbench Controller (P0 + P1 + P2) */

(() => {
  const $ = (id) => document.getElementById(id);
  const STORAGE_KEY = "omni_runtime_chat_sessions_v2";
  const THEME_KEY = "omni_runtime_theme";
  const THINKING_BUDGET_KEY = "omni_runtime_thinking_budget";

  const EFFORT_PRESETS = [
    { id: "low", label: "Low", budget: 1024 },
    { id: "medium", label: "Medium", budget: 2048 },
    { id: "high", label: "High", budget: 4096 },
    { id: "extra_high", label: "Extra High (不限)", budget: 0 },
  ];

  const state = {
    view: "chat",
    sessions: [],
    activeId: null,
    searchQuery: "",
    pendingImages: [],
    pendingFiles: [],
    activeRequestId: null,
    abortController: null,
    model: "omni-model",
    contextTier: "low",
    maxContextTokens: 100000,
    autoFollowScroll: true,
    artifact: null,
    toolsConfig: { system_prompt: "", builtin_tools: { datetime: true, calculator: true, web_search: false }, mcp_servers: [] },
    monitorTimer: null,
    streamRaf: null,
    activeMsgDom: null,
    streamStartMs: 0,
  };

  /* -------------------- Toasts & Theme -------------------- */
  function toast(msg, kind = "info") {
    const el = document.createElement("div");
    el.className = "toast " + (kind === "ok" ? "ok" : kind === "err" ? "err" : "");
    el.textContent = msg;
    $("toastStack").appendChild(el);
    setTimeout(() => el.remove(), 3200);
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(THEME_KEY, theme);
  }

  /* -------------------- Session Persistence -------------------- */
  async function syncSessionToServer(sess) {
    if (!sess) return;
    sess.updated_at = Date.now() / 1000;
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state.sessions.slice(0, 25)));
    } catch (_) {}
    try {
      const res = await fetch("/v1/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(sess),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.session) {
          sess.messages = data.session.messages;
        }
      }
    } catch (_) {}
  }

  async function loadAllSessions() {
    try {
      const res = await fetch("/v1/sessions");
      if (res.ok) {
        const data = await res.json();
        if (Array.isArray(data.sessions) && data.sessions.length > 0) {
          state.sessions = data.sessions;
          state.activeId = data.sessions[0].id;
          return;
        }
      }
    } catch (_) {}
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed) && parsed.length > 0) {
          state.sessions = parsed;
          state.activeId = parsed[0].id;
          return;
        }
      }
    } catch (_) {}
    createSession();
  }

  function createSession() {
    const id = "sess-" + Date.now();
    state.sessions.unshift({ id, title: "新对话", updated_at: Date.now() / 1000, messages: [] });
    state.activeId = id;
    renderSessions();
    renderMessages();
    syncSessionToServer(activeSession());
  }

  function activeSession() {
    return state.sessions.find((s) => s.id === state.activeId);
  }

  function renderSessions() {
    const el = $("sessionList");
    el.innerHTML = "";
    const q = state.searchQuery.trim().toLowerCase();
    for (const s of state.sessions) {
      if (q && !s.title.toLowerCase().includes(q)) continue;
      const div = document.createElement("div");
      div.className = "session-item" + (s.id === state.activeId ? " active" : "");
      const title = document.createElement("span");
      title.className = "session-title";
      title.textContent = s.title;
      title.onclick = () => {
        if (state.activeRequestId) return;
        state.activeId = s.id;
        renderSessions();
        renderMessages();
      };
      const ops = document.createElement("span");
      ops.className = "session-ops";
      const ren = document.createElement("span");
      ren.textContent = "✎";
      ren.title = "重命名";
      ren.onclick = (e) => {
        e.stopPropagation();
        const next = prompt("输入新的会话标题：", s.title);
        if (next && next.trim()) {
          s.title = next.trim().slice(0, 60);
          renderSessions();
          syncSessionToServer(s);
        }
      };
      const del = document.createElement("span");
      del.className = "del";
      del.textContent = "✕";
      del.title = "删除";
      del.onclick = async (e) => {
        e.stopPropagation();
        state.sessions = state.sessions.filter((item) => item.id !== s.id);
        fetch(`/v1/sessions/${encodeURIComponent(s.id)}`, { method: "DELETE" }).catch(() => {});
        if (state.sessions.length === 0) {
          createSession();
          return;
        }
        if (state.activeId === s.id) state.activeId = state.sessions[0].id;
        renderSessions();
        renderMessages();
      };
      ops.appendChild(ren);
      ops.appendChild(del);
      div.appendChild(title);
      div.appendChild(ops);
      el.appendChild(div);
    }
  }

  /* -------------------- Context Bar & Tiers -------------------- */
  const TIER_LABELS = {
    low: "低 100K",
    medium: "中 200K",
    high: "高 1M",
  };

  function formatTokenCapacity(tokens) {
    if (tokens >= 1000000) return `${(tokens / 1000000).toFixed(tokens % 1000000 === 0 ? 0 : 1)}M`;
    if (tokens >= 1000) return `${Math.round(tokens / 1000)}K`;
    return String(tokens);
  }

  function syncContextTierUI() {
    const tier = state.contextTier || "low";
    const isVla = !!state.supportsActions;
    const sel = $("contextTierSelect");
    if (sel) {
      sel.value = tier;
      sel.disabled = isVla;
      sel.style.display = isVla ? "none" : "";
    }
    const val = $("maxTokensVal");
    if (val) val.textContent = isVla ? formatTokenCapacity(state.maxContextTokens) : (TIER_LABELS[tier] || formatTokenCapacity(state.maxContextTokens));
    document.querySelectorAll("#contextTierGroup .tier-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tier === tier);
      btn.disabled = isVla;
    });
  }

  function updateContextBar(sess) {
    let total = 0;
    if (sess) {
      for (let i = sess.messages.length - 1; i >= 0; --i) {
        const st = sess.messages[i].stats;
        if (st) {
          total = (st.prefill_tokens || 0) + (st.cached_prefix_tokens || 0) + (st.decode_tokens || 0) + 1;
          break;
        }
      }
    }
    const maxCtx = state.maxContextTokens || 100000;
    const pct = Math.min(100, (total / maxCtx) * 100);
    $("ctxLabel").textContent = `${total} / ${formatTokenCapacity(maxCtx)} tok`;
    const fill = $("ctxFill");
    fill.style.width = `${pct.toFixed(1)}%`;
    fill.className = "ctx-fill" + (pct > 85 ? " full" : pct > 65 ? " high" : "");
  }

  /* -------------------- Message Rendering (Incremental Streaming!) -------------------- */
  function buildStatsHtml(st) {
    const ttft = ((st.vision_time_ms || 0) + (st.prefill_time_ms || 0)).toFixed(1);
    const prefillTps = Number(st.prefill_tps || 0);
    const prefillRate = prefillTps > 0 ? ` (${prefillTps.toFixed(2)} tok/s)` : "";
    const hit = st.cached_prefix_tokens > 0
      ? `<span class="hi">Prefix Hit: ${st.cached_prefix_tokens} tok</span>` +
        (st.prefill_tokens > 0 ? ` · Prefill: ${st.prefill_tokens} tok${prefillRate}` : "")
      : `Prefill: ${st.prefill_tokens || 0} tok${prefillRate}`;
    const vit = st.is_vision_cache_hit
      ? `<span class="hi">ViT Cache Hit</span>`
      : `VIT: ${(st.vision_time_ms || 0).toFixed(0)} ms`;
    const trunc = st.is_truncated ? `<span class="warn">⚠ 已达 Max Tokens 上限</span>` : "";
    const acceptPct = st.spec_accept_rate > 0 ? ` · Accept: ${(st.spec_accept_rate * 100).toFixed(1)}%` : "";
    return `<span>TTFT: <b>${ttft} ms</b></span><span>${vit}</span><span>${hit}</span>` +
      `<span class="hi">Decode: ${(st.decode_tps || 0).toFixed(2)} tok/s</span>` +
      `<span>Step: ${(st.avg_tok_per_step || 1).toFixed(2)} tok/step${acceptPct}</span>${trunc}`;
  }

  function createMessageElement(m, idx, isStreamingThis) {
    const wrap = document.createElement("div");
    wrap.className = "msg " + m.role;
    const imgs = m.images || (m.imageDataUrl ? [m.imageDataUrl] : []);
    if (imgs.length > 0) {
      const imgRow = document.createElement("div");
      imgRow.className = "msg-images";
      for (const src of imgs) {
        const img = document.createElement("img");
        img.className = "thumb";
        img.src = src;
        img.onclick = () => window.open(src, "_blank");
        imgRow.appendChild(img);
      }
      wrap.appendChild(imgRow);
    }
    if (Array.isArray(m.files) && m.files.length > 0) {
      const fRow = document.createElement("div");
      fRow.className = "msg-files";
      for (const f of m.files) {
        const chip = document.createElement("span");
        chip.className = "file-chip";
        chip.textContent = `📄 ${f.name}`;
        fRow.appendChild(chip);
      }
      wrap.appendChild(fRow);
    }
    const bubble = document.createElement("div");
    bubble.className = "bubble";

    let thinkDet = null;
    let thinkSum = null;
    let thinkPre = null;
    if (m.role === "assistant") {
      thinkDet = document.createElement("details");
      thinkDet.className = "think";
      thinkDet.style.display = (m.reasoning && m.reasoning.trim()) ? "block" : "none";
      if (m.thinkOpen === true || (m.thinkOpen === undefined && isStreamingThis && !m.content)) {
        thinkDet.open = true;
      }
      thinkDet.addEventListener("toggle", () => { m.thinkOpen = thinkDet.open; });
      thinkSum = document.createElement("summary");
      thinkPre = document.createElement("div");
      thinkPre.className = "think-body";
      thinkDet.appendChild(thinkSum);
      thinkDet.appendChild(thinkPre);
      bubble.appendChild(thinkDet);
    }

    const body = document.createElement("div");
    if (m.role === "assistant") {
      body.className = "md";
      updateAssistantDom(m, { thinkDet, thinkSum, thinkPre, body }, isStreamingThis);
    } else {
      body.textContent = m.content || "";
    }
    bubble.appendChild(body);
    wrap.appendChild(bubble);

    const statsEl = document.createElement("div");
    statsEl.className = "stats-bar";
    if (m.stats) {
      statsEl.innerHTML = buildStatsHtml(m.stats);
      wrap.appendChild(statsEl);
    }

    if (!state.activeRequestId) {
      const actions = document.createElement("div");
      actions.className = "msg-actions";
      const copyBtn = document.createElement("button");
      copyBtn.textContent = "复制";
      copyBtn.onclick = () => {
        navigator.clipboard.writeText(m.content || "").then(() => toast("已复制到剪贴板", "ok"));
      };
      actions.appendChild(copyBtn);
      if (m.role === "user") {
        const editBtn = document.createElement("button");
        editBtn.textContent = "✎ 编辑并重发";
        editBtn.onclick = () => editAndResend(idx);
        actions.appendChild(editBtn);
      } else if (idx === activeSession().messages.length - 1) {
        const regenBtn = document.createElement("button");
        regenBtn.textContent = "↻ 重新生成";
        regenBtn.onclick = () => regenerateLast();
        actions.appendChild(regenBtn);
      }
      wrap.appendChild(actions);
    }
    return { wrap, thinkDet, thinkSum, thinkPre, body, statsEl };
  }

  function updateAssistantDom(m, dom, isStreamingThis) {
    const trimmed = m.reasoning ? m.reasoning.trim() : "";
    if (trimmed.length > 0) {
      dom.thinkDet.style.display = "block";
      const elapsed = isStreamingThis && state.streamStartMs > 0
        ? ` · ${((performance.now() - state.streamStartMs) / 1000).toFixed(1)}s`
        : "";
      dom.thinkSum.textContent = isStreamingThis && !m.content
        ? `思考过程 (Reasoning · 思考中${elapsed})`
        : `思考过程 (Reasoning · ${trimmed.length} 字符)`;
      dom.thinkPre.textContent = trimmed;
      if (isStreamingThis && !m.content && m.thinkOpen === undefined) {
        dom.thinkDet.open = true;
      } else if (m.content && m.thinkOpen === undefined) {
        dom.thinkDet.open = false;
      }
    }
    if (m.content) {
      dom.body.innerHTML = window.OmniMarkdown.render(m.content);
    } else if (!trimmed) {
      dom.body.innerHTML = "<p>...</p>";
    } else {
      dom.body.innerHTML = "";
    }
  }

  const PELICAN_TEST_PROMPT =
    "创建一个HTML，内容是SVG绘制一个鹈鹕骑自行车的2D动画，你不需要任何测试创建一个HTML，你不需要任何测试。";

  function renderMessages() {
    const container = $("messages");
    container.innerHTML = "";
    state.activeMsgDom = null;
    const sess = activeSession();
    updateContextBar(sess);
    if (!sess || sess.messages.length === 0) {
      container.innerHTML = `
        <div class="empty-state">
          <h2>Omni-Runtime Native GPU Workbench</h2>
          <p>支持多模态看图、代码实时预览、Markdown 表格与数学公式、DFlash2 投机解码与实时硬件监控。</p>
          <div class="starter-grid">
            <button class="starter-card" onclick="window.OmniApp.quickPrompt('请写一个炫酷的交互式粒子星云 HTML 页面，包含单文件完整代码。')">✨ 生成可实时预览的 HTML 网页</button>
            <button class="starter-card" onclick="window.OmniApp.quickPrompt('用表格对比 FlashAttention、GQA 与 QSA 稀疏注意力的时间与显存复杂度，并给出公式。')">📐 表格与数学公式推导</button>
            <button class="starter-card" onclick="window.OmniApp.quickPrompt('用 Python 编写一个带类型注解的异步 LRU 缓存并给出测试用例。')">🐍 Python 算法与代码高亮</button>
            <button class="starter-card" onclick="window.OmniApp.quickPrompt('解释 NVIDIA Blackwell SM121 架构上 NVFP4 块量化与 DFlash2 投机解码的加速原理。')">⚡ Blackwell / DFlash2 原理</button>
            <button class="starter-card full-span" onclick="window.OmniApp.quickPrompt(window.OmniApp.pelicanPrompt)">🚲 鹈鹕测试（SVG 鹈鹕骑自行车 2D 动画）</button>
          </div>
        </div>`;
      return;
    }
    sess.messages.forEach((m, idx) => {
      const isStreamingThis = Boolean(state.activeRequestId) && idx === sess.messages.length - 1;
      const dom = createMessageElement(m, idx, isStreamingThis);
      container.appendChild(dom.wrap);
      if (isStreamingThis) state.activeMsgDom = dom;
    });
    if (state.autoFollowScroll) {
      container.scrollTop = container.scrollHeight;
    }
  }

  function scheduleStreamingUpdate(asstMsg) {
    if (state.streamRaf) return;
    state.streamRaf = requestAnimationFrame(() => {
      state.streamRaf = null;
      if (state.activeMsgDom) {
        updateAssistantDom(asstMsg, state.activeMsgDom, true);
        if (state.autoFollowScroll) {
          const c = $("messages");
          c.scrollTop = c.scrollHeight;
        }
      }
    });
  }

  function editAndResend(userIdx) {
    const sess = activeSession();
    if (!sess || state.activeRequestId) return;
    const target = sess.messages[userIdx];
    if (!target || target.role !== "user") return;
    sess.messages = sess.messages.slice(0, userIdx);
    $("promptInput").value = target.content || "";
    const imgs = target.images || (target.imageDataUrl ? [target.imageDataUrl] : []);
    state.pendingImages = imgs.map((url, i) => ({ dataUrl: url, name: `image-${i + 1}` }));
    state.pendingFiles = Array.isArray(target.files) ? [...target.files] : [];
    renderAttachments();
    renderMessages();
    $("promptInput").focus();
  }

  function regenerateLast() {
    const sess = activeSession();
    if (!sess || sess.messages.length < 2 || state.activeRequestId) return;
    let userIdx = sess.messages.length - 1;
    if (sess.messages[userIdx].role === "assistant") --userIdx;
    editAndResend(userIdx);
    sendMessage();
  }

  /* -------------------- Attachments -------------------- */
  function renderAttachments() {
    const row = $("attachmentPreviewRow");
    row.innerHTML = "";
    if (state.pendingImages.length === 0 && state.pendingFiles.length === 0) {
      row.style.display = "none";
      return;
    }
    row.style.display = "flex";
    state.pendingImages.forEach((img, idx) => {
      const chip = document.createElement("div");
      chip.className = "preview-chip";
      chip.innerHTML = `<img src="${img.dataUrl}" alt="img" /><span>${window.OmniMarkdown.escapeHtml(img.name)}</span>`;
      const btn = document.createElement("button");
      btn.className = "ghost";
      btn.textContent = "✕";
      btn.onclick = () => { state.pendingImages.splice(idx, 1); renderAttachments(); };
      chip.appendChild(btn);
      row.appendChild(chip);
    });
    state.pendingFiles.forEach((f, idx) => {
      const chip = document.createElement("div");
      chip.className = "preview-chip";
      chip.innerHTML = `<span>📄 ${window.OmniMarkdown.escapeHtml(f.name)} (${f.content.length} chars)</span>`;
      const btn = document.createElement("button");
      btn.className = "ghost";
      btn.textContent = "✕";
      btn.onclick = () => { state.pendingFiles.splice(idx, 1); renderAttachments(); };
      chip.appendChild(btn);
      row.appendChild(chip);
    });
  }

  function attachImageFiles(files) {
    for (const file of Array.from(files || [])) {
      if (!file.type.startsWith("image/")) continue;
      const reader = new FileReader();
      reader.onload = () => {
        state.pendingImages.push({ dataUrl: reader.result, name: file.name || "image.png" });
        renderAttachments();
      };
      reader.readAsDataURL(file);
    }
  }

  function attachTextFiles(files) {
    for (const file of Array.from(files || [])) {
      const reader = new FileReader();
      reader.onload = () => {
        const text = String(reader.result || "").slice(0, 24000);
        state.pendingFiles.push({ name: file.name, content: text });
        renderAttachments();
      };
      reader.readAsText(file);
    }
  }

  /* -------------------- Send Chat -------------------- */
  function setStatus(text, mode = "ok") {
    $("statusText").textContent = text;
    $("statusDot").className = "status-dot" + (mode === "busy" ? " busy" : mode === "err" ? " err" : "");
  }

  async function sendMessage() {
    const rawText = $("promptInput").value.trim();
    if ((!rawText && state.pendingFiles.length === 0) || state.activeRequestId) return;
    const sess = activeSession();
    if (!sess) return;
    if (sess.messages.length === 0) {
      sess.title = (rawText || state.pendingFiles[0]?.name || "新对话").slice(0, 26);
      renderSessions();
    }
    const userMsg = {
      role: "user",
      content: rawText,
      images: state.pendingImages.map((i) => i.dataUrl),
      files: state.pendingFiles.map((f) => ({ name: f.name, content: f.content })),
    };
    sess.messages.push(userMsg);
    const asstMsg = { role: "assistant", content: "", reasoning: "", stats: null };
    sess.messages.push(asstMsg);
    $("promptInput").value = "";
    state.pendingImages = [];
    state.pendingFiles = [];
    renderAttachments();

    const apiMessages = [];
    const sysPrompt = $("systemPromptInput").value.trim();
    if (sysPrompt) {
      apiMessages.push({ role: "system", content: sysPrompt });
    }
    for (const m of sess.messages.slice(0, -1)) {
      let text = m.content || "";
      if (Array.isArray(m.files) && m.files.length > 0) {
        const fileCtx = m.files.map((f) => `\n\n--- File: ${f.name} ---\n\`\`\`\n${f.content}\n\`\`\``).join("");
        text = (text + fileCtx).trim();
      }
      const imgs = m.images || (m.imageDataUrl ? [m.imageDataUrl] : []);
      if (imgs.length > 0) {
        const parts = imgs.map((url) => ({ type: "image_url", image_url: { url } }));
        parts.push({ type: "text", text });
        apiMessages.push({ role: m.role, content: parts });
      } else {
        const full = m.role === "assistant" && m.reasoning
          ? `<think>${m.reasoning}</think>\n\n${text}`
          : text;
        apiMessages.push({ role: m.role, content: full });
      }
    }

    const reqId = "web-" + Date.now();
    state.activeRequestId = reqId;
    state.abortController = new AbortController();
    state.autoFollowScroll = true;
    state.streamStartMs = performance.now();
    $("sendBtn").style.display = "none";
    $("stopBtn").style.display = "inline-block";
    setStatus("推理中...", "busy");
    renderMessages();

    try {
      const res = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.abortController.signal,
        body: JSON.stringify({
          request_id: reqId,
          model: state.model,
          messages: apiMessages,
          stream: true,
          max_tokens: state.maxContextTokens || 100000,
          temperature: parseFloat($("tempSlider").value || "0"),
          top_p: parseFloat($("topPSlider").value || "1"),
          top_k: parseInt($("topKSlider")?.value || "0", 10),
          presence_penalty: parseFloat($("penaltySlider")?.value || "0"),
          enable_thinking: $("chkEnableThinking") ? $("chkEnableThinking").checked : true,
          thinking_budget:
            ($("chkEnableThinking") ? $("chkEnableThinking").checked : true) && $("thinkingBudgetSlider")
              ? parseInt($("thinkingBudgetSlider").value || "0", 10)
              : 0,
          enable_prefix_cache: $("chkCache").checked,
          enable_speculative: $("chkSpec").checked,
          strip_thinking_history: $("chkStripThink").checked,
          enable_tools: $("chkEnableTools").checked,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const payload = line.slice(6).trim();
          if (payload === "[DONE]") continue;
          const obj = JSON.parse(payload);
          if (obj.error) {
            asstMsg.content += `\n[Error: ${obj.error.message}]`;
          }
          const delta = obj.choices?.[0]?.delta;
          if (delta?.reasoning_content) asstMsg.reasoning += delta.reasoning_content;
          if (delta?.content) asstMsg.content += delta.content;
          if (obj.omni_stats) asstMsg.stats = obj.omni_stats;
          scheduleStreamingUpdate(asstMsg);
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        asstMsg.content += `\n[请求失败: ${err.message}]`;
        toast(`请求失败: ${err.message}`, "err");
      }
    } finally {
      state.activeRequestId = null;
      state.abortController = null;
      $("sendBtn").style.display = "inline-block";
      $("stopBtn").style.display = "none";
      setStatus("就绪", "ok");
      await syncSessionToServer(sess);
      renderMessages();
    }
  }

  /* -------------------- Artifact Preview -------------------- */
  function openArtifact(code, lang) {
    state.artifact = { code, lang };
    $("artifactTitle").textContent = `实时预览 (${lang})`;
    const body = $("artifactBody");
    const l = (lang || "").toLowerCase();
    if (l === "html" || l === "svg") {
      body.innerHTML = `<iframe id="artifactFrame" sandbox="allow-scripts"></iframe>`;
      const frame = $("artifactFrame");
      const previewStyle =
        `<style data-omni-preview>svg[viewBox]{max-width:100%;height:auto;}</style>`;
      if (l === "svg") {
        frame.srcdoc = `<!doctype html><html><head>${previewStyle}</head><body style="margin:0;display:grid;place-items:center;min-height:100vh;background:#fff;">${code}</body></html>`;
      } else {
        // Inject responsive SVG aspect-ratio guard into preview only (original source stays untouched).
        frame.srcdoc = /<\/head>/i.test(code)
          ? code.replace(/<\/head>/i, `${previewStyle}</head>`)
          : `${previewStyle}${code}`;
      }
    } else if (l === "markdown" || l === "md") {
      body.innerHTML = `<div class="md">${window.OmniMarkdown.render(code)}</div>`;
    } else {
      body.innerHTML = `<div class="code-block" style="margin:0;"><pre>${window.OmniMarkdown.escapeHtml(code)}</pre></div>`;
    }
    $("samplingDrawer").classList.remove("open");
    $("artifactPanel").classList.add("open");
  }

  function initArtifactPanelResize() {
    const panel = $("artifactPanel");
    const resizer = $("artifactResizer");
    const expandBtn = $("artifactExpandBtn");
    const container = $("view-chat");
    if (!panel || !resizer || !container) return;

    const DEFAULT_WIDTH = 440;
    const MIN_WIDTH = 320;
    const MIN_CHAT_WIDTH = 320;
    const STORAGE_KEY = "omni_artifact_width";
    let isExpanded = false;
    let savedWidth = Number(localStorage.getItem(STORAGE_KEY)) || DEFAULT_WIDTH;

    const clampWidth = (raw) => {
      const containerW = container.getBoundingClientRect().width || window.innerWidth;
      const maxW = Math.max(MIN_WIDTH, Math.floor(containerW - MIN_CHAT_WIDTH));
      return Math.round(Math.min(Math.max(raw, MIN_WIDTH), maxW));
    };

    const syncExpandBtn = () => {
      if (!expandBtn) return;
      expandBtn.textContent = isExpanded ? "⤡ 还原" : "⤢ 展开";
    };

    const applyWidth = (width, persist = false) => {
      const w = clampWidth(width);
      panel.style.width = `${w}px`;
      if (persist) {
        savedWidth = w;
        try { localStorage.setItem(STORAGE_KEY, String(w)); } catch (_) {}
      }
      return w;
    };

    if (localStorage.getItem(STORAGE_KEY)) {
      applyWidth(savedWidth, false);
    }

    let dragging = false;
    let startX = 0;
    let startW = DEFAULT_WIDTH;
    let activePointerId = null;

    const endDrag = () => {
      if (!dragging) return;
      dragging = false;
      resizer.classList.remove("dragging");
      document.body.classList.remove("is-resizing-panel");
      if (activePointerId !== null) {
        try { resizer.releasePointerCapture(activePointerId); } catch (_) {}
        activePointerId = null;
      }
      const finalW = panel.getBoundingClientRect().width;
      if (finalW >= MIN_WIDTH) {
        applyWidth(finalW, true);
      }
    };

    resizer.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || window.innerWidth <= 900) return;
      e.preventDefault();
      dragging = true;
      isExpanded = false;
      syncExpandBtn();
      startX = e.clientX;
      startW = panel.getBoundingClientRect().width || DEFAULT_WIDTH;
      activePointerId = e.pointerId;
      resizer.classList.add("dragging");
      document.body.classList.add("is-resizing-panel");
      try { resizer.setPointerCapture(e.pointerId); } catch (_) {}
    });

    window.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const delta = startX - e.clientX;
      applyWidth(startW + delta, false);
    });

    window.addEventListener("pointerup", endDrag);
    window.addEventListener("pointercancel", endDrag);
    window.addEventListener("blur", endDrag);

    resizer.addEventListener("dblclick", () => {
      isExpanded = false;
      syncExpandBtn();
      savedWidth = DEFAULT_WIDTH;
      try { localStorage.removeItem(STORAGE_KEY); } catch (_) {}
      applyWidth(DEFAULT_WIDTH, false);
    });

    if (expandBtn) {
      expandBtn.onclick = () => {
        if (!isExpanded) {
          savedWidth = Math.round(panel.getBoundingClientRect().width) || savedWidth;
          const containerW = container.getBoundingClientRect().width || window.innerWidth;
          isExpanded = true;
          applyWidth(Math.round(containerW * 0.72), false);
        } else {
          isExpanded = false;
          applyWidth(savedWidth || DEFAULT_WIDTH, false);
        }
        syncExpandBtn();
      };
    }

    window.addEventListener("resize", () => {
      if (window.innerWidth <= 900 || !panel.classList.contains("open")) return;
      if (isExpanded) {
        const containerW = container.getBoundingClientRect().width || window.innerWidth;
        applyWidth(Math.round(containerW * 0.72), false);
      } else if (panel.style.width) {
        applyWidth(parseFloat(panel.style.width) || DEFAULT_WIDTH, false);
      }
    });
  }

  /* -------------------- Health & Model Switching -------------------- */
  function applyHealth(data) {
    state.model = data.model || "omni-model";
    state.supportsActions = !!data.supports_actions;
    state.contextTier = data.context_tier || "low";
    state.maxContextTokens = Number(data.max_context_tokens || 100000);
    const sel = $("modelSelect");
    const models = Array.isArray(data.available_models) && data.available_models.length > 0
      ? data.available_models
      : [state.model];
    sel.innerHTML = "";
    for (const name of models) {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name;
      if (name === state.model) opt.selected = true;
      sel.appendChild(opt);
    }
    $("archName").textContent = data.architecture || "native";
    $("backendName").textContent = data.backend || "cuda";
    const archLower = String(data.architecture || "").toLowerCase();
    const modelLower = String(state.model || "").toLowerCase();
    const draftLabel =
      archLower === "qwen35" || modelLower.startsWith("qwen3.8")
        ? "DSpine Spec"
        : "DFlash2 Spec";
    $("draftBadge").textContent = draftLabel;
    $("draftBadge").style.display = data.has_draft ? "inline-block" : "none";
    syncContextTierUI();
    updateContextBar(activeSession());
    renderServingView();
  }

  async function loadHealth() {
    try {
      const res = await fetch("/health");
      const data = await res.json();
      applyHealth(data);
      setStatus("就绪", "ok");
    } catch (_) {
      $("modelSelect").innerHTML = '<option value="">未连接</option>';
      setStatus("未连接", "err");
    }
  }

  async function switchModel(target) {
    if (!target || target === state.model || state.activeRequestId) return;
    $("modelSelect").disabled = true;
    $("sendBtn").disabled = true;
    setStatus(`正在切换至 ${target}...`, "busy");
    toast(`正在加载模型 ${target}，请稍候...`);
    try {
      const res = await fetch("/v1/models/switch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: target }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error?.message || "switch failed");
      applyHealth(data);
      setStatus("就绪", "ok");
      toast(`已切换至 ${target}`, "ok");
      if (state.view === "models") loadModelsCatalog();
      if (state.view === "eval" && window.OmniEval && window.OmniEval.onModelSwitched) {
        window.OmniEval.onModelSwitched(target);
      }
      if (state.view === "vla" && window.OmniVlaStudio && window.OmniVlaStudio.onModelSwitched) {
        window.OmniVlaStudio.onModelSwitched(target);
      }
      if (state.view === "embodied" && window.OmniEmbodiedSim && window.OmniEmbodiedSim.onModelSwitched) {
        window.OmniEmbodiedSim.onModelSwitched(target);
      }
    } catch (err) {
      toast("切换模型失败: " + err.message, "err");
      $("modelSelect").value = state.model;
      setStatus("就绪", "ok");
    } finally {
      $("modelSelect").disabled = false;
      $("sendBtn").disabled = false;
    }
  }

  async function switchContextTier(tier) {
    if (!tier || tier === state.contextTier || state.activeRequestId) {
      syncContextTierUI();
      return;
    }
    const label = TIER_LABELS[tier] || tier;
    $("contextTierSelect").disabled = true;
    $("modelSelect").disabled = true;
    $("sendBtn").disabled = true;
    document.querySelectorAll("#contextTierGroup .tier-btn").forEach((b) => { b.disabled = true; });
    setStatus(`正在切换至 ${label}...`, "busy");
    toast(`正在将最大 Token 切换至 ${label} 并重载 KV Cache，请稍候...`);
    try {
      const res = await fetch("/v1/context/tier", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tier }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error?.message || "switch context tier failed");
      applyHealth(data);
      setStatus("就绪", "ok");
      toast(`已切换至最大 Token 档位：${label}`, "ok");
    } catch (err) {
      toast("切换档位失败: " + err.message, "err");
      syncContextTierUI();
      setStatus("就绪", "ok");
    } finally {
      $("contextTierSelect").disabled = false;
      $("modelSelect").disabled = false;
      $("sendBtn").disabled = false;
      document.querySelectorAll("#contextTierGroup .tier-btn").forEach((b) => { b.disabled = false; });
    }
  }

  /* -------------------- Monitor View -------------------- */
  function renderSparkline(svgId, values, color) {
    const svg = $(svgId);
    if (!svg) return;
    if (!values || values.length === 0) {
      svg.innerHTML = `<text x="50%" y="50%" text-anchor="middle" fill="#8c96ad" font-size="12">暂无推理数据，发送消息后自动绘制</text>`;
      return;
    }
    const w = 480;
    const h = 140;
    const pad = 16;
    const maxV = Math.max(...values, 1);
    const stepX = values.length > 1 ? (w - 2 * pad) / (values.length - 1) : 0;
    const pts = values.map((v, i) => {
      const x = pad + i * stepX;
      const y = h - pad - ((v / maxV) * (h - 2 * pad));
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const last = values[values.length - 1];
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.innerHTML = `
      <polyline fill="none" stroke="${color}" stroke-width="2.4" points="${pts.join(" ")}" />
      <text x="${pad}" y="14" fill="#8c96ad" font-size="11">Peak: ${maxV.toFixed(1)} tok/s · Latest: ${last.toFixed(1)} tok/s</text>`;
  }

  async function loadMonitor() {
    try {
      const res = await fetch("/v1/monitor");
      if (!res.ok) return;
      const d = await res.json();
      const gpu = d.hardware?.gpu || {};
      const memUsed = gpu.vram_used_mib ? (gpu.vram_used_mib / 1024).toFixed(1) : "-";
      const memTotal = gpu.vram_total_mib ? (gpu.vram_total_mib / 1024).toFixed(1) : "-";
      const memLabel = gpu.is_unified_memory ? "统一内存占用" : "显存占用";
      $("monitorCards").innerHTML = `
        <div class="card"><div class="card-label">GPU 设备</div><div class="card-val" style="font-size:16px;">${window.OmniMarkdown.escapeHtml(gpu.name || "CUDA GPU")}</div><div class="card-sub">利用率: ${gpu.util_pct ?? "-"}% · 温度: ${gpu.temp_c ?? "-"}°C · 功耗: ${gpu.power_w ?? "-"}W</div></div>
        <div class="card"><div class="card-label">${memLabel}</div><div class="card-val">${memUsed} / ${memTotal} GiB</div><div class="card-sub">运行时间: ${d.uptime_sec}s · 后端: ${d.backend}</div></div>
        <div class="card"><div class="card-label">平均 Decode 吞吐</div><div class="card-val" style="color:var(--success);">${d.totals.avg_decode_tps} tok/s</div><div class="card-sub">累计生成 ${d.totals.completion_tokens} tok (${d.totals.request_count} 次请求)</div></div>
        <div class="card"><div class="card-label">平均 Prefill 吞吐</div><div class="card-val" style="color:var(--accent);">${d.totals.avg_prefill_tps} tok/s</div><div class="card-sub">累计输入 ${d.totals.prompt_tokens} tok</div></div>`;
      const reqs = d.recent_requests || [];
      renderSparkline("decodeChart", reqs.map((r) => r.decode_tps), "#3fb950");
      renderSparkline("prefillChart", reqs.map((r) => r.prefill_tps), "#4f8cff");
      $("monitorTableBody").innerHTML = reqs.slice().reverse().map((r) => `
        <tr>
          <td>${new Date(r.ts * 1000).toLocaleTimeString()}</td>
          <td>${window.OmniMarkdown.escapeHtml(r.model)}</td>
          <td>${r.prefill_tokens} tok</td>
          <td><b>${r.prefill_tps.toFixed(1)}</b> tok/s</td>
          <td>${r.decode_tokens} tok</td>
          <td style="color:var(--success);"><b>${r.decode_tps.toFixed(2)}</b> tok/s</td>
          <td>${r.ttft_ms} ms</td>
          <td>${r.avg_tok_per_step.toFixed(2)}</td>
        </tr>`).join("") || `<tr><td colspan="8" style="color:var(--muted);text-align:center;">暂无请求记录</td></tr>`;
    } catch (_) {}
  }

  /* -------------------- Models Catalog View -------------------- */
  async function loadModelsCatalog() {
    try {
      const res = await fetch("/v1/models/catalog");
      if (!res.ok) return;
      const d = await res.json();
      $("modelsGrid").innerHTML = (d.configured_models || []).map((m) => {
        const fitCls = m.memory_fit === "excellent" ? "ok" : "warn";
        const fitText = m.memory_fit === "excellent" ? "内存充裕" : m.memory_fit === "tight" ? "内存偏紧" : "超出内存";
        return `
          <div class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong>${window.OmniMarkdown.escapeHtml(m.id)}</strong>
              <span class="badge ${fitCls}">${fitText} (~${m.estimated_memory_gib} GiB)</span>
            </div>
            <div class="card-sub">精度: ${m.compute_dtype} · 上下文: ${m.max_context_tokens} tok · ${m.supports_images ? "多模态" : "纯文本"}</div>
            <div class="card-sub">权重: ${m.model_size_gib} GiB${m.mmproj_size_gib ? ` + ViT ${m.mmproj_size_gib} GiB` : ""}${m.has_draft ? ` + Draft ${m.draft_size_gib} GiB (B=${m.draft_block_size})` : ""}</div>
            <div style="margin-top:6px;">
              ${m.active
                ? `<span class="badge ok">当前运行中</span>`
                : `<button class="primary" onclick="window.OmniApp.switchModel('${m.id}')">切换并加载</button>`}
            </div>
          </div>`;
      }).join("");
      const extras = d.local_gguf_files || [];
      $("extraGgufCard").style.display = extras.length > 0 ? "flex" : "none";
      $("extraGgufBody").innerHTML = extras.map((f) =>
        `<tr><td>${window.OmniMarkdown.escapeHtml(f.name)}</td><td>${window.OmniMarkdown.escapeHtml(f.path)}</td><td>${f.size_gib} GiB</td></tr>`
      ).join("");
    } catch (_) {}
  }

  /* -------------------- Serving View -------------------- */
  function renderServingView() {
    const origin = window.location.origin;
    $("openaiUrl").textContent = `${origin}/v1/chat/completions`;
    $("anthropicUrl").textContent = `${origin}/v1/messages`;
    const snippets = [
      {
        title: "cURL (OpenAI 兼容)",
        lang: "bash",
        code: `curl ${origin}/v1/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"${state.model}","messages":[{"role":"user","content":"Hello"}],"stream":true}'`,
      },
      {
        title: "Python OpenAI SDK",
        lang: "python",
        code: `from openai import OpenAI\nclient = OpenAI(base_url="${origin}/v1", api_key="omni-local")\nresp = client.chat.completions.create(model="${state.model}", messages=[{"role":"user","content":"Hello"}])\nprint(resp.choices[0].message.content)`,
      },
      {
        title: "Claude Code / Anthropic 兼容环境变量",
        lang: "bash",
        code: `export ANTHROPIC_BASE_URL="${origin}"\nexport ANTHROPIC_API_KEY="omni-local"\nexport ANTHROPIC_MODEL="${state.model}"`,
      },
    ];
    $("servingSnippets").innerHTML = snippets.map((s) =>
      `<div><div class="card-label" style="margin-bottom:4px;">${s.title}</div>${window.OmniMarkdown.render("```" + s.lang + "\n" + s.code + "\n```")}</div>`
    ).join("");
  }

  /* -------------------- Tools / MCP View -------------------- */
  async function loadToolsConfig() {
    try {
      const res = await fetch("/v1/tools");
      if (!res.ok) return;
      state.toolsConfig = await res.json();
      $("systemPromptInput").value = state.toolsConfig.system_prompt || "";
      $("toolDatetime").checked = Boolean(state.toolsConfig.builtin_tools?.datetime);
      $("toolCalc").checked = Boolean(state.toolsConfig.builtin_tools?.calculator);
      $("toolSearch").checked = Boolean(state.toolsConfig.builtin_tools?.web_search);
      renderMcpTable();
    } catch (_) {}
  }

  function renderMcpTable() {
    const list = state.toolsConfig.mcp_servers || [];
    $("mcpTableBody").innerHTML = list.map((s, idx) => `
      <tr>
        <td>${window.OmniMarkdown.escapeHtml(s.name)}</td>
        <td>${window.OmniMarkdown.escapeHtml(s.transport)}</td>
        <td><code>${window.OmniMarkdown.escapeHtml(s.endpoint)}</code></td>
        <td><span class="badge ${s.enabled ? "ok" : ""}">${s.enabled ? "启用" : "停用"}</span></td>
        <td><button onclick="window.OmniApp.removeMcp(${idx})">删除</button></td>
      </tr>`).join("") || `<tr><td colspan="5" style="color:var(--muted);text-align:center;">尚未添加 MCP 服务器</td></tr>`;
  }

  async function saveToolsConfig() {
    const payload = {
      system_prompt: $("systemPromptInput").value,
      builtin_tools: {
        datetime: $("toolDatetime").checked,
        calculator: $("toolCalc").checked,
        web_search: $("toolSearch").checked,
      },
      mcp_servers: state.toolsConfig.mcp_servers || [],
    };
    try {
      const res = await fetch("/v1/tools", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error("save failed");
      state.toolsConfig = await res.json();
      toast("配置已保存", "ok");
    } catch (err) {
      toast("保存失败: " + err.message, "err");
    }
  }

  /* -------------------- Navigation & Command Palette -------------------- */
  function switchView(view) {
    state.view = view;
    document.querySelectorAll(".rail-btn[data-view]").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === view);
    });
    document.querySelectorAll(".view-pane").forEach((p) => {
      p.classList.toggle("active", p.id === `view-${view}`);
    });
    $("chatSidebar").classList.toggle("hidden", view !== "chat");
    if (state.monitorTimer) {
      clearInterval(state.monitorTimer);
      state.monitorTimer = null;
    }
    if (view === "monitor") {
      loadMonitor();
      state.monitorTimer = setInterval(loadMonitor, 2000);
    } else if (view === "models") {
      loadModelsCatalog();
    } else if (view === "serving") {
      renderServingView();
    } else if (view === "tools") {
      loadToolsConfig();
    } else if (view === "eval" && window.OmniEval) {
      window.OmniEval.onEnter();
    } else if (view === "vla" && window.OmniVlaStudio) {
      window.OmniVlaStudio.onEnter();
    } else if (view === "embodied" && window.OmniEmbodiedSim) {
      window.OmniEmbodiedSim.onEnter();
    }
    if (view !== "eval" && window.OmniEval) {
      window.OmniEval.onLeave();
    }
    if (view !== "vla" && window.OmniVlaStudio) {
      window.OmniVlaStudio.onLeave();
    }
    if (view !== "embodied" && window.OmniEmbodiedSim) {
      window.OmniEmbodiedSim.onLeave();
    }
  }

  const PALETTE_CMDS = [
    { label: "新建对话", kbd: "N", run: () => { switchView("chat"); createSession(); } },
    { label: "运行内置测试：鹈鹕测试（SVG 鹈鹕骑自行车 2D 动画）", kbd: "🚲", run: () => { switchView("chat"); createSession(); window.OmniApp.quickPrompt(PELICAN_TEST_PROMPT); } },
    { label: "切换至：对话工作台", kbd: "Ctrl+1", run: () => switchView("chat") },
    { label: "切换至：实时硬件监控", kbd: "Ctrl+2", run: () => switchView("monitor") },
    { label: "切换至：本地模型库", kbd: "Ctrl+3", run: () => switchView("models") },
    { label: "切换至：API 接入指南", kbd: "Ctrl+4", run: () => switchView("serving") },
    { label: "切换至：工具与 MCP", kbd: "Ctrl+5", run: () => switchView("tools") },
    { label: "切换至：模型效果评估", kbd: "Ctrl+6", run: () => switchView("eval") },
    { label: "切换至：智驾滚动规划与长视频", kbd: "Ctrl+7", run: () => switchView("vla") },
    { label: "切换至：具身智能 Pi0.5 闭环仿真", kbd: "Ctrl+8", run: () => switchView("embodied") },
    { label: "切换最大 Token 档位：低 100K", kbd: "100K", run: () => switchContextTier("low") },
    { label: "切换最大 Token 档位：中 200K", kbd: "200K", run: () => switchContextTier("medium") },
    { label: "切换最大 Token 档位：高 1M", kbd: "1M", run: () => switchContextTier("high") },
    { label: "打开/关闭 推理参数抽屉", kbd: "⚙", run: () => { switchView("chat"); $("samplingDrawer").classList.toggle("open"); } },
    { label: "打开/关闭 实时预览面板", kbd: "▣", run: () => { switchView("chat"); $("artifactPanel").classList.toggle("open"); } },
    { label: "切换 深色 / 浅色 主题", kbd: "🌓", run: () => applyTheme(document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light") },
  ];

  function openPalette() {
    $("paletteModal").classList.add("open");
    $("paletteInput").value = "";
    renderPalette("");
    $("paletteInput").focus();
  }

  function closePalette() {
    $("paletteModal").classList.remove("open");
  }

  function renderPalette(q) {
    const low = q.trim().toLowerCase();
    const list = $("paletteList");
    list.innerHTML = "";
    for (const cmd of PALETTE_CMDS) {
      if (low && !cmd.label.toLowerCase().includes(low)) continue;
      const item = document.createElement("div");
      item.className = "palette-item";
      item.innerHTML = `<span>${cmd.label}</span><span class="kbd">${cmd.kbd}</span>`;
      item.onclick = () => { closePalette(); cmd.run(); };
      list.appendChild(item);
    }
  }

  /* -------------------- Public API & Event Bindings -------------------- */
  window.OmniApp = {
    copyCode: (id, btn) => {
      const item = window.OmniMarkdown.getCode(id);
      if (!item) return;
      navigator.clipboard.writeText(item.code).then(() => {
        btn.textContent = "已复制";
        setTimeout(() => { btn.textContent = "复制"; }, 1200);
      });
    },
    previewCode: (id) => {
      const item = window.OmniMarkdown.getCode(id);
      if (item) openArtifact(item.code, item.lang);
    },
    quickPrompt: (text) => {
      $("promptInput").value = text;
      sendMessage();
    },
    pelicanPrompt: PELICAN_TEST_PROMPT,
    switchModel,
    switchContextTier,
    removeMcp: (idx) => {
      state.toolsConfig.mcp_servers.splice(idx, 1);
      renderMcpTable();
      saveToolsConfig();
    },
    toast,
    reloadHealth: loadHealth,
  };

  function bindEvents() {
    document.querySelectorAll(".rail-btn[data-view]").forEach((btn) => {
      btn.onclick = () => switchView(btn.dataset.view);
    });
    $("toggleSidebarBtn").onclick = () => $("chatSidebar").classList.toggle("hidden");
    $("themeToggleBtn").onclick = () => {
      const cur = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
      applyTheme(cur);
    };
    $("cmdPaletteBtn").onclick = openPalette;
    $("paletteModal").onclick = (e) => { if (e.target === $("paletteModal")) closePalette(); };
    $("paletteInput").oninput = (e) => renderPalette(e.target.value);

    $("newChatBtn").onclick = createSession;
    $("sessionSearch").oninput = (e) => { state.searchQuery = e.target.value; renderSessions(); };
    $("modelSelect").onchange = (e) => switchModel(e.target.value);
    $("contextTierSelect").onchange = (e) => switchContextTier(e.target.value);
    document.querySelectorAll("#contextTierGroup .tier-btn").forEach((btn) => {
      btn.onclick = () => switchContextTier(btn.dataset.tier);
    });

    $("toggleSamplingBtn").onclick = () => {
      $("artifactPanel").classList.remove("open");
      $("samplingDrawer").classList.toggle("open");
    };
    $("closeSamplingBtn").onclick = () => $("samplingDrawer").classList.remove("open");
    $("toggleArtifactBtn").onclick = () => {
      $("samplingDrawer").classList.remove("open");
      $("artifactPanel").classList.toggle("open");
    };
    $("closeArtifactBtn").onclick = () => $("artifactPanel").classList.remove("open");
    initArtifactPanelResize();
    $("artifactCopyBtn").onclick = () => {
      if (state.artifact) navigator.clipboard.writeText(state.artifact.code).then(() => toast("已复制预览源码", "ok"));
    };
    $("artifactDownloadBtn").onclick = () => {
      if (!state.artifact) return;
      const ext = state.artifact.lang === "html" ? "html" : state.artifact.lang === "svg" ? "svg" : "txt";
      const blob = new Blob([state.artifact.code], { type: "text/plain;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `artifact.${ext}`;
      a.click();
    };

    $("tempSlider").oninput = (e) => { $("tempVal").textContent = Number(e.target.value).toFixed(2); };
    $("topPSlider").oninput = (e) => { $("topPVal").textContent = Number(e.target.value).toFixed(2); };
    if ($("topKSlider")) $("topKSlider").oninput = (e) => { $("topKVal").textContent = String(parseInt(e.target.value, 10)); };
    if ($("penaltySlider")) $("penaltySlider").oninput = (e) => { $("penaltyVal").textContent = Number(e.target.value).toFixed(2); };

    const syncThinkingBudgetUi = (budgetRaw) => {
      const budget = Math.max(0, Math.min(16384, parseInt(budgetRaw, 10) || 0));
      if ($("thinkingBudgetSlider")) $("thinkingBudgetSlider").value = String(budget);
      if ($("thinkingBudgetVal")) {
        $("thinkingBudgetVal").textContent = budget === 0 ? "不限" : `${budget} tok`;
      }
      const exact = EFFORT_PRESETS.find((p) => p.budget === budget);
      let activeId = exact ? exact.id : "";
      let activeLabel = exact ? exact.label : (budget === 0 ? "不限" : "Custom");
      if (!exact && budget > 0) {
        if (budget <= 1536) activeLabel = "Low (Custom)";
        else if (budget <= 3072) activeLabel = "Medium (Custom)";
        else if (budget <= 8192) activeLabel = "High (Custom)";
        else activeLabel = "Extra High (Custom)";
      }
      if ($("effortLevelLabel")) $("effortLevelLabel").textContent = activeLabel;
      document.querySelectorAll("#effortLevelGroup .effort-btn").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.effort === activeId);
      });
      try { localStorage.setItem(THINKING_BUDGET_KEY, String(budget)); } catch (_) {}
    };

    const syncThinkingToggleState = () => {
      const enabled = $("chkEnableThinking") ? $("chkEnableThinking").checked : true;
      if ($("thinkingBudgetGroup")) {
        $("thinkingBudgetGroup").classList.toggle("disabled", !enabled);
      }
    };

    if ($("thinkingBudgetSlider")) {
      const savedBudget = localStorage.getItem(THINKING_BUDGET_KEY);
      syncThinkingBudgetUi(savedBudget !== null ? savedBudget : 4096);
      $("thinkingBudgetSlider").oninput = (e) => syncThinkingBudgetUi(e.target.value);
      document.querySelectorAll("#effortLevelGroup .effort-btn").forEach((btn) => {
        btn.onclick = () => syncThinkingBudgetUi(btn.dataset.budget);
      });
    }
    if ($("chkEnableThinking")) {
      $("chkEnableThinking").onchange = syncThinkingToggleState;
      syncThinkingToggleState();
    }
    $("saveSystemPromptBtn").onclick = saveToolsConfig;
    $("saveToolsBtn").onclick = saveToolsConfig;
    $("addMcpBtn").onclick = () => {
      const name = $("mcpName").value.trim();
      const endpoint = $("mcpEndpoint").value.trim();
      if (!name || !endpoint) { toast("请填写名称和端点", "err"); return; }
      state.toolsConfig.mcp_servers = state.toolsConfig.mcp_servers || [];
      state.toolsConfig.mcp_servers.push({ name, transport: $("mcpTransport").value, endpoint, enabled: true });
      $("mcpName").value = "";
      $("mcpEndpoint").value = "";
      renderMcpTable();
      saveToolsConfig();
    };

    $("refreshMonitorBtn").onclick = loadMonitor;
    $("refreshModelsBtn").onclick = loadModelsCatalog;

    $("sendBtn").onclick = sendMessage;
    $("stopBtn").onclick = () => {
      if (state.activeRequestId) {
        fetch("/v1/cancel", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ request_id: state.activeRequestId }),
        }).catch(() => {});
      }
      if (state.abortController) state.abortController.abort();
    };

    $("attachImgBtn").onclick = () => $("imageInput").click();
    $("attachFileBtn").onclick = () => $("fileInput").click();
    $("imageInput").onchange = (e) => { attachImageFiles(e.target.files); e.target.value = ""; };
    $("fileInput").onchange = (e) => { attachTextFiles(e.target.files); e.target.value = ""; };
    $("promptInput").addEventListener("paste", (e) => {
      const items = e.clipboardData?.items || [];
      const imgs = [];
      for (const item of items) {
        if (item.type.startsWith("image/")) imgs.push(item.getAsFile());
      }
      if (imgs.length > 0) { attachImageFiles(imgs); e.preventDefault(); }
    });
    $("promptInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        sendMessage();
      }
    });

    const dropZone = $("chatDropZone");
    dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("drop-active"); });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drop-active"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("drop-active");
      const files = Array.from(e.dataTransfer?.files || []);
      attachImageFiles(files.filter((f) => f.type.startsWith("image/")));
      attachTextFiles(files.filter((f) => !f.type.startsWith("image/")));
    });

    // Smart follow-scroll: stop auto-scroll when user scrolls up
    $("messages").addEventListener("scroll", () => {
      const c = $("messages");
      state.autoFollowScroll = (c.scrollHeight - c.scrollTop - c.clientHeight) < 80;
    });

    window.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        $("paletteModal").classList.contains("open") ? closePalette() : openPalette();
      } else if (e.key === "Escape") {
        closePalette();
      } else if ((e.ctrlKey || e.metaKey) && ["1", "2", "3", "4", "5", "6", "7", "8"].includes(e.key)) {
        e.preventDefault();
        const map = { "1": "chat", "2": "monitor", "3": "models", "4": "serving", "5": "tools", "6": "eval", "7": "vla", "8": "embodied" };
        switchView(map[e.key]);
      }
    });
  }

  async function init() {
    applyTheme(localStorage.getItem(THEME_KEY) || "dark");
    bindEvents();
    await Promise.all([loadHealth(), loadToolsConfig(), loadAllSessions()]);
    renderSessions();
    renderMessages();
  }

  init();
})();
