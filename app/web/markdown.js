/* Rich Markdown, GFM Tables, Offline LaTeX Math, and Syntax Highlighting */

window.OmniMarkdown = (() => {
  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  const GREEK = {
    alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", zeta: "ζ",
    eta: "η", theta: "θ", lambda: "λ", mu: "μ", nu: "ν", pi: "π", rho: "ρ",
    sigma: "σ", tau: "τ", phi: "φ", psi: "ψ", omega: "ω",
    Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ", Pi: "Π", Sigma: "Σ",
    Phi: "Φ", Psi: "Ψ", Omega: "Ω",
    times: "×", div: "÷", pm: "±", cdot: "·", le: "≤", leq: "≤", ge: "≥",
    geq: "≥", ne: "≠", neq: "≠", approx: "≈", infty: "∞", sum: "∑", prod: "∏",
    int: "∫", partial: "∂", nabla: "∇", to: "→", rightarrow: "→",
    Rightarrow: "⇒", leftarrow: "←", in: "∈", subset: "⊂", forall: "∀", exists: "∃",
  };

  function renderMathExpr(tex) {
    let s = escapeHtml(tex.trim());
    s = s.replace(/\\text\{([^{}]*)\}/g, "<span>$1</span>");
    s = s.replace(/\\mathrm\{([^{}]*)\}/g, "<span>$1</span>");
    s = s.replace(/\\mathbf\{([^{}]*)\}/g, "<strong>$1</strong>");
    // Up to 2 nested \frac{a}{b}
    for (let i = 0; i < 2; ++i) {
      s = s.replace(/\\frac\{([^{}]*)\}\{([^{}]*)\}/g, '<span class="math-frac"><span class="num">$1</span><span class="den">$2</span></span>');
    }
    s = s.replace(/\\sqrt\{([^{}]*)\}/g, "√($1)");
    s = s.replace(/\\([A-Za-z]+)/g, (_, cmd) => GREEK[cmd] || cmd);
    s = s.replace(/\^\{([^{}]+)\}/g, "<sup>$1</sup>").replace(/\^([A-Za-z0-9])/g, "<sup>$1</sup>");
    s = s.replace(/_\{([^{}]+)\}/g, "<sub>$1</sub>").replace(/_([A-Za-z0-9])/g, "<sub>$1</sub>");
    s = s.replace(/\\[,;! ]/g, " ");
    return s;
  }

  function highlightCode(code, lang) {
    const escaped = escapeHtml(code);
    const l = (lang || "").toLowerCase();
    if (!l || l === "text" || l === "plaintext") return escaped;

    let cmtPat;
    if (["python", "py", "bash", "sh", "yaml", "yml"].includes(l)) {
      cmtPat = "#[^\\n]*";
    } else if (["html", "xml", "svg"].includes(l)) {
      cmtPat = "&lt;!--[\\s\\S]*?--&gt;|\\/\\*[\\s\\S]*?\\*\\/";
    } else {
      cmtPat = "\\/\\/[^\\n]*|\\/\\*[\\s\\S]*?\\*\\/";
    }

    const strPat = "&quot;(?:\\\\.|[^&\\n]|&(?!quot;))*?&quot;|'(?:\\\\.|[^'\\n])*?'";
    const kwPat =
      "\\b(?:def|class|return|import|from|as|if|elif|else|for|while|break|continue|try|except|finally|with|yield|lambda|async|await|True|False|None|const|let|var|function|export|default|struct|enum|namespace|template|typename|constexpr|static|inline|virtual|override|final|public|private|protected|using|auto|void|bool|int|float|double|switch|case|new|delete|nullptr|__global__|__device__|__shared__|__host__|echo|fi|then|do|done)\\b";
    const tyPat =
      "\\b(?:int8_t|int16_t|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|size_t|string|vector|List|Dict|Optional|Tuple|Any|float4|uint4|__nv_bfloat16|__half)\\b";
    const numPat = "\\b(?:0x[0-9a-fA-F]+|\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)\\b";

    // Single-pass tokenizer avoids placeholder collisions between strings, comments, and numbers.
    const tokenizer = new RegExp(
      `(${cmtPat})|(${strPat})|(${kwPat})|(${tyPat})|(${numPat})`,
      "g"
    );
    return escaped.replace(tokenizer, (m, cmt, str, kw, ty, num) => {
      if (cmt !== undefined) return `<span class="tok-cmt">${cmt}</span>`;
      if (str !== undefined) return `<span class="tok-str">${str}</span>`;
      if (kw !== undefined) return `<span class="tok-kw">${kw}</span>`;
      if (ty !== undefined) return `<span class="tok-ty">${ty}</span>`;
      if (num !== undefined) return `<span class="tok-num">${num}</span>`;
      return m;
    });
  }

  function renderInline(text) {
    const mathStashes = [];
    let raw = String(text);
    raw = raw.replace(/\$([^$\n]+?)\$|\\\((.+?)\\\)/g, (_, a, b) => {
      const idx = mathStashes.length;
      mathStashes.push(`<span class="math-inline">${renderMathExpr(a || b)}</span>`);
      return `\u0001${idx}\u0001`;
    });
    let s = escapeHtml(raw);
    s = s.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
    s = s.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
    return s.replace(/\u0001(\d+)\u0001/g, (_, idx) => mathStashes[Number(idx)]);
  }

  function isTableSep(line) {
    return /^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(line);
  }

  function splitTableRow(line) {
    let t = line.trim();
    if (t.startsWith("|")) t = t.slice(1);
    if (t.endsWith("|")) t = t.slice(0, -1);
    return t.split("|").map((c) => c.trim());
  }

  const codeStore = new Map();

  function normalizeCodeFences(md) {
    let text = String(md);
    // 1. Handle raw HTML/SVG documents emitted without an opening ``` fence
    //    (including models that append a stray closing ``` after </html> or </svg>).
    const trimmed = text.trimStart();
    if (!trimmed.startsWith("```")) {
      const htmlStart = trimmed.match(/^(<!DOCTYPE\s+html\b|<html\b)/i);
      const svgStart = trimmed.match(/^<svg\b/i);
      if (htmlStart || svgStart) {
        const lang = htmlStart ? "html" : "svg";
        const closeTag = htmlStart ? /<\/html\s*>/i : /<\/svg\s*>/i;
        const closeMatch = closeTag.exec(trimmed);
        if (closeMatch) {
          const endIdx = closeMatch.index + closeMatch[0].length;
          const docCode = trimmed.slice(0, endIdx);
          let rest = trimmed.slice(endIdx).replace(/^\s*```[ \t]*\r?\n?/, "");
          text = "```" + lang + "\n" + docCode + "\n```" + (rest.trim() ? "\n\n" + rest.trim() : "");
        } else {
          // Still streaming an unfenced HTML/SVG document.
          text = "```" + lang + "\n" + trimmed.replace(/\s*```[ \t]*$/, "") + "\n```";
        }
      }
    }
    // 2. If there is an unclosed opening ``` fence (e.g. while streaming), close it for rendering.
    const fenceMatches = text.match(/```/g);
    if (fenceMatches && fenceMatches.length % 2 === 1) {
      text += "\n```";
    }
    return text;
  }

  function render(md) {
    if (!md) return "";
    const normalized = normalizeCodeFences(md);
    // Split fenced code blocks first, then block math $$...$$ / \[...\]
    const segments = normalized.split(/(```[\s\S]*?```)/g);
    let html = "";
    for (const seg of segments) {
      if (seg.startsWith("```")) {
        const inner = seg.slice(3, seg.endsWith("```") ? -3 : undefined);
        const nl = inner.indexOf("\n");
        const lang = nl !== -1 ? inner.slice(0, nl).trim() : "";
        const code = nl !== -1 ? inner.slice(nl + 1) : inner;
        const id = "code-" + Math.random().toString(36).slice(2, 10);
        codeStore.set(id, { lang: lang || "text", code });
        const canPreview = ["html", "svg", "markdown", "md", "javascript", "js", "python", "py", "json", "css"].includes((lang || "").toLowerCase());
        const previewBtn = canPreview
          ? `<button onclick="window.OmniApp.previewCode('${id}')">▶ 预览</button>`
          : "";
        html += `<div class="code-block"><div class="code-header"><span>${escapeHtml(lang || "code")}</span><div class="code-header-actions">${previewBtn}<button onclick="window.OmniApp.copyCode('${id}', this)">复制</button></div></div><pre>${highlightCode(code, lang)}</pre></div>`;
        continue;
      }

      const mathSplit = seg.split(/(\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\])/g);
      for (const chunk of mathSplit) {
        if ((chunk.startsWith("$$") && chunk.endsWith("$$")) || (chunk.startsWith("\\[") && chunk.endsWith("\\]"))) {
          const expr = chunk.slice(2, -2);
          html += `<div class="math-block">${renderMathExpr(expr)}</div>`;
          continue;
        }
        const lines = chunk.split("\n");
        let i = 0;
        while (i < lines.length) {
          const line = lines[i];
          // GFM Table
          if (line.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
            const headers = splitTableRow(line);
            i += 2;
            const rows = [];
            while (i < lines.length && lines[i].includes("|") && lines[i].trim() !== "") {
              rows.push(splitTableRow(lines[i]));
              ++i;
            }
            html += `<div class="table-wrap"><table><thead><tr>${headers.map((h) => `<th>${renderInline(h)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${headers.map((_, ci) => `<td>${renderInline(r[ci] || "")}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
            continue;
          }
          // Blockquote
          if (/^\s*>\s?/.test(line)) {
            const qLines = [];
            while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
              qLines.push(lines[i].replace(/^\s*>\s?/, ""));
              ++i;
            }
            html += `<blockquote>${qLines.map((l) => renderInline(l)).join("<br/>")}</blockquote>`;
            continue;
          }
          // Unordered list
          if (/^\s*[-*+]\s+/.test(line)) {
            html += "<ul>";
            while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
              html += `<li>${renderInline(lines[i].replace(/^\s*[-*+]\s+/, ""))}</li>`;
              ++i;
            }
            html += "</ul>";
            continue;
          }
          // Ordered list
          if (/^\s*\d+\.\s+/.test(line)) {
            html += "<ol>";
            while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
              html += `<li>${renderInline(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`;
              ++i;
            }
            html += "</ol>";
            continue;
          }
          const heading = line.match(/^(#{1,6})\s+(.*)$/);
          if (heading) {
            const lvl = heading[1].length;
            html += `<h${lvl}>${renderInline(heading[2])}</h${lvl}>`;
          } else if (/^\s*([-*_])\1{2,}\s*$/.test(line)) {
            html += "<hr/>";
          } else if (line.trim() !== "") {
            html += `<p>${renderInline(line)}</p>`;
          }
          ++i;
        }
      }
    }
    return html;
  }

  return { render, escapeHtml, getCode: (id) => codeStore.get(id) };
})();
