/* Core application navigation, API client, Markdown/Code renderer, Dashboard & Models */
(function () {
  const VIEW_TITLES = {
    dashboard: "Dashboard",
    assistant: "AI Assistant Workspace",
    github: "GitHub Repository Analyzer",
    knowledge: "Knowledge-Base Management",
    models: "Models & System Diagnostics",
  };

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, type = "info") {
    const container = document.getElementById("toastContainer");
    if (!container) return;
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
      toast.remove();
    }, 4200);
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, options);
    const isJson = (resp.headers.get("content-type") || "").includes("application/json");
    const data = isJson ? await resp.json() : await resp.text();
    if (!resp.ok) {
      const detail = (data && data.detail) || (typeof data === "string" ? data : `HTTP ${resp.status}`);
      throw new Error(detail);
    }
    return data;
  }

  function highlightCode(rawCode) {
    let html = escapeHtml(rawCode);
    // Comments (# ... or // ...)
    html = html.replace(/(^|\s)(#[^\n]*|\/\/[^\n]*)/gm, '$1<span class="tok-com">$2</span>');
    // Strings
    html = html.replace(/(&quot;.*?&quot;|&#39;.*?&#39;)/g, '<span class="tok-str">$1</span>');
    // Keywords
    html = html.replace(
      /\b(def|class|return|import|from|as|if|elif|else|for|while|try|except|finally|with|async|await|yield|lambda|const|let|var|function|export|public|private|static|void|int|float|bool|str|True|False|None|null|undefined|SELECT|FROM|WHERE|JOIN)\b/g,
      '<span class="tok-kw">$1</span>'
    );
    // Numbers
    html = html.replace(/\b(\d+(\.\d+)?)\b/g, '<span class="tok-num">$1</span>');
    return html;
  }

  function renderMarkdown(mdText) {
    const text = String(mdText || "");
    const codeBlocks = [];
    const placeholderText = text.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      const safeLang = escapeHtml(lang || "code");
      const highlighted = highlightCode(code.replace(/\n$/, ""));
      const rawEncoded = encodeURIComponent(code.replace(/\n$/, ""));
      codeBlocks.push(
        `<div class="code-block-wrap">` +
          `<div class="code-block-header"><span>${safeLang}</span>` +
          `<button type="button" class="btn btn-sm btn-secondary copy-code-btn" data-code="${rawEncoded}">Copy</button></div>` +
          `<pre><code>${highlighted}</code></pre></div>`
      );
      return `@@CODE_BLOCK_${idx}@@`;
    });

    const lines = placeholderText.split("\n");
    let html = "";
    let inList = false;

    for (const rawLine of lines) {
      const line = rawLine.trimEnd();
      if (line.startsWith("@@CODE_BLOCK_") && line.endsWith("@@")) {
        if (inList) { html += "</ul>"; inList = false; }
        const idx = Number(line.slice(13, -2));
        html += codeBlocks[idx] || "";
        continue;
      }

      if (/^#{1,4}\s+/.test(line)) {
        if (inList) { html += "</ul>"; inList = false; }
        const level = Math.min(4, line.match(/^#+/)[0].length);
        const content = formatInline(line.replace(/^#{1,4}\s+/, ""));
        html += `<h${level}>${content}</h${level}>`;
      } else if (/^>\s+/.test(line)) {
        if (inList) { html += "</ul>"; inList = false; }
        html += `<blockquote>${formatInline(line.replace(/^>\s+/, ""))}</blockquote>`;
      } else if (/^[-*]\s+/.test(line)) {
        if (!inList) { html += "<ul>"; inList = true; }
        html += `<li>${formatInline(line.replace(/^[-*]\s+/, ""))}</li>`;
      } else if (/^\d+\.\s+/.test(line)) {
        if (!inList) { html += "<ul>"; inList = true; }
        html += `<li>${formatInline(line.replace(/^\d+\.\s+/, ""))}</li>`;
      } else if (line.trim() === "") {
        if (inList) { html += "</ul>"; inList = false; }
      } else {
        if (inList) { html += "</ul>"; inList = false; }
        html += `<p>${formatInline(line)}</p>`;
      }
    }
    if (inList) html += "</ul>";
    return html;
  }

  function formatInline(line) {
    let out = escapeHtml(line);
    out = out.replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    return out;
  }

  function renderSources(sources, onRepoFileClick) {
    if (!sources || !sources.length) return null;
    const box = document.createElement("div");
    box.className = "sources-box";

    const title = document.createElement("div");
    title.className = "sources-title";
    title.textContent = `Supporting Sources (${sources.length})`;
    box.appendChild(title);

    const grid = document.createElement("div");
    grid.className = "sources-grid";

    for (const src of sources) {
      const card = document.createElement("div");
      card.className = "source-card" + (src.file_path && onRepoFileClick ? " clickable" : "");

      const locParts = [];
      if (src.function_name) locParts.push(`fn: ${src.function_name}`);
      if (src.class_name) locParts.push(`cls: ${src.class_name}`);
      if (src.start_line) locParts.push(`L${src.start_line}${src.end_line ? "-" + src.end_line : ""}`);
      if (src.section) locParts.push(src.section);

      const scorePct = Math.round((src.score || 0) * 100);
      card.innerHTML =
        `<div class="source-head"><span class="truncate">${escapeHtml(src.document_name)}</span>` +
        `<span class="badge badge-neutral">${scorePct}%</span></div>` +
        (locParts.length ? `<div class="muted small">${escapeHtml(locParts.join(" • "))}</div>` : "") +
        `<div class="source-snippet">${escapeHtml(src.snippet || "")}</div>`;

      if (src.file_path && onRepoFileClick) {
        card.addEventListener("click", () => onRepoFileClick(src.file_path));
      }
      grid.appendChild(card);
    }

    box.appendChild(grid);
    return box;
  }

  function switchView(viewName) {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    document.querySelectorAll(".view").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${viewName}`);
    });
    document.getElementById("pageTitle").textContent = VIEW_TITLES[viewName] || "CodeInsight AI";
    document.getElementById("sidebar").classList.remove("open");

    if (viewName === "dashboard") refreshDashboard();
    if (viewName === "models") refreshModels();
    if (viewName === "knowledge" && window.KnowledgeUI) window.KnowledgeUI.refresh();
    if (viewName === "github" && window.GithubUI) window.GithubUI.refresh();
    if (viewName === "assistant" && window.AssistantUI) window.AssistantUI.refreshHistory();
  }

  async function refreshDashboard() {
    try {
      const status = await apiFetch("/api/system/status");
      updateStatusBadges(status);

      const kb = status.knowledge_base;
      document.getElementById("dashKbDocs").textContent = `${kb.indexed_documents} / ${kb.total_documents} Docs`;
      document.getElementById("dashKbChunks").textContent = `${kb.total_chunks} chunks • ${kb.index_size_vectors} vectors`;
      document.getElementById("dashRepoCount").textContent = `${status.repositories_count} Connected`;
      document.getElementById("dashRepoIndexed").textContent = `${status.indexed_repositories_count} indexed`;
      document.getElementById("dashModelName").textContent = status.llm.model_id;
      document.getElementById("dashModelMode").textContent =
        `${status.llm.inference_mode === "local" ? "Local" : "External API"} • ${status.llm.model_loaded ? "Ready" : "On-demand"}`;
      document.getElementById("dashConvCount").textContent = String(status.conversations_count);
      document.getElementById("dashEmbedModel").textContent = `Embeddings: ${status.embeddings.model_name.split("/").pop()}`;

      const [convs, repos] = await Promise.all([
        apiFetch("/api/assistant/history"),
        apiFetch("/api/github/repositories"),
      ]);

      const convWrap = document.getElementById("dashRecentConvs");
      if (!convs.length) {
        convWrap.innerHTML = '<div class="empty-state">No conversations yet.</div>';
      } else {
        convWrap.innerHTML = "";
        for (const c of convs.slice(0, 5)) {
          const item = document.createElement("div");
          item.className = "list-item";
          item.innerHTML =
            `<span class="truncate">${escapeHtml(c.title)}</span>` +
            `<span class="badge badge-neutral">${c.messages.length} msgs</span>`;
          item.addEventListener("click", () => {
            switchView("assistant");
            if (window.AssistantUI) window.AssistantUI.loadConversation(c.conversation_id);
          });
          convWrap.appendChild(item);
        }
      }

      const repoWrap = document.getElementById("dashRecentRepos");
      if (!repos.length) {
        repoWrap.innerHTML = '<div class="empty-state">No repositories connected yet.</div>';
      } else {
        repoWrap.innerHTML = "";
        for (const r of repos.slice(0, 5)) {
          const badgeClass = r.status === "indexed" ? "badge-success" : r.status === "failed" ? "badge-danger" : "badge-warning";
          const item = document.createElement("div");
          item.className = "list-item";
          item.innerHTML =
            `<span class="truncate">${escapeHtml(r.full_name)} <span class="muted small">(${escapeHtml(r.selected_branch)})</span></span>` +
            `<span class="badge ${badgeClass}">${escapeHtml(r.status)}</span>`;
          item.addEventListener("click", () => {
            switchView("github");
            if (window.GithubUI) window.GithubUI.selectRepo(r.repository_id);
          });
          repoWrap.appendChild(item);
        }
      }
    } catch (err) {
      showToast(`Dashboard refresh failed: ${err.message}`, "error");
    }
  }

  function updateStatusBadges(status) {
    const llm = status.llm;
    const hw = status.hardware;
    const dot = document.getElementById("sidebarStatusDot");
    dot.className = "dot " + (llm.model_loaded ? "ok" : llm.loading_error ? "err" : "");

    document.getElementById("sidebarModelLabel").textContent = llm.model_id.split("/").pop();
    document.getElementById("sidebarProviderLabel").textContent =
      `${llm.provider} • ${llm.model_loaded ? "Loaded" : "Lazy/API"}`;

    document.getElementById("topbarHardwareBadge").textContent =
      `${hw.architecture} • ${hw.total_ram_gb} GB RAM • ${hw.recommended_device.toUpperCase()}`;
    const modelBadge = document.getElementById("topbarModelBadge");
    modelBadge.textContent = `${llm.model_id.split("/").pop()} (${llm.model_loaded ? "Ready" : "Idle"})`;
    modelBadge.className = "badge " + (llm.model_loaded ? "badge-success" : "badge-info");
  }

  async function refreshModels() {
    try {
      const data = await apiFetch("/api/models");
      const hw = data.hardware;
      const hwList = document.getElementById("hardwareDetails");
      hwList.innerHTML = [
        ["Operating System", `${hw.os} (${hw.architecture})`],
        ["System RAM", `${hw.total_ram_gb} GB`],
        ["PyTorch Device", `${hw.recommended_device.toUpperCase()} (MPS: ${hw.mps_available}, CUDA: ${hw.cuda_available})`],
        ["Embedding Model", data.embedding_model],
        ["Active Provider", data.active_provider],
        ["Active LLM", data.active_model_id],
        ["Model Status", data.model_loaded ? "Loaded & Ready" : "Not loaded yet (loads on demand or click Apply)"],
      ]
        .map(([k, v]) => `<div class="kv-row"><span class="muted">${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong></div>`)
        .join("");

      if (data.loading_error) {
        hwList.innerHTML += `<div class="msg error small">${escapeHtml(data.loading_error)}</div>`;
      }

      document.getElementById("providerSelect").value = data.active_provider;
      toggleProviderFields(data.active_provider);

      const select = document.getElementById("modelIdSelect");
      select.innerHTML = "";
      for (const c of data.candidates) {
        const opt = document.createElement("option");
        opt.value = c.model_id;
        opt.textContent = `${c.display_name} (${c.parameter_size}) — ${c.local_feasible ? "Local OK" : "API / >=15GB RAM"}`;
        if (c.model_id === data.active_model_id) opt.selected = true;
        select.appendChild(opt);
      }

      const grid = document.getElementById("candidateModelsGrid");
      grid.innerHTML = "";
      for (const c of data.candidates) {
        const card = document.createElement("div");
        card.className = "candidate-card" + (c.model_id === data.active_model_id ? " active" : "");
        card.innerHTML =
          `<div class="row-actions" style="justify-content:space-between">` +
            `<strong>${escapeHtml(c.display_name)}</strong>` +
            `<span class="badge ${c.local_feasible ? "badge-success" : "badge-warning"}">${c.local_feasible ? "Local Feasible" : "API Recommended"}</span>` +
          `</div>` +
          `<div class="muted small">${escapeHtml(c.family)} &bull; ${escapeHtml(c.parameter_size)} &bull; Min RAM: ${c.recommended_min_ram_gb} GB</div>` +
          `<div class="small">${escapeHtml(c.description)}</div>` +
          `<button type="button" class="btn btn-sm btn-secondary select-candidate-btn" data-model="${escapeHtml(c.model_id)}">Select Model</button>`;
        grid.appendChild(card);
      }

      grid.querySelectorAll(".select-candidate-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.getElementById("modelIdSelect").value = btn.dataset.model;
          showToast(`Selected ${btn.dataset.model}. Click "Apply & Load Model" to activate.`, "info");
        });
      });
    } catch (err) {
      showToast(`Failed to load models: ${err.message}`, "error");
    }
  }

  function toggleProviderFields(provider) {
    document.getElementById("hfTokenField").style.display = provider === "hf_inference" ? "flex" : "none";
    document.getElementById("openaiBaseField").style.display = provider === "openai_compatible" ? "flex" : "none";
    document.getElementById("openaiKeyField").style.display = provider === "openai_compatible" ? "flex" : "none";
  }

  function initNavigation() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    document.querySelectorAll("[data-jump-view]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.jumpView));
    });

    document.querySelectorAll("[data-jump-task]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const task = btn.dataset.jumpTask;
        switchView("assistant");
        if (window.AssistantUI) window.AssistantUI.setTask(task);
      });
    });

    document.getElementById("mobileMenuBtn").addEventListener("click", () => {
      document.getElementById("sidebar").classList.toggle("open");
    });

    document.addEventListener("click", async (e) => {
      const copyBtn = e.target.closest(".copy-code-btn");
      if (!copyBtn) return;
      const code = decodeURIComponent(copyBtn.dataset.code || "");
      try {
        await navigator.clipboard.writeText(code);
        copyBtn.textContent = "Copied!";
        setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
      } catch {
        showToast("Clipboard permission unavailable.", "error");
      }
    });

    document.getElementById("providerSelect").addEventListener("change", (e) => {
      toggleProviderFields(e.target.value);
    });

    document.getElementById("refreshSystemBtn").addEventListener("click", refreshModels);

    document.getElementById("modelConfigForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = document.getElementById("applyModelBtn");
      const provider = document.getElementById("providerSelect").value;
      const model_id = document.getElementById("modelIdSelect").value;
      const hf_api_token = document.getElementById("hfApiTokenInput").value || null;
      const api_base_url = document.getElementById("apiBaseUrlInput").value || null;
      const api_key = document.getElementById("apiKeyInput").value || null;

      btn.disabled = true;
      btn.innerHTML = '<span class="spinner"></span> Applying...';
      try {
        await apiFetch("/api/models/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            provider,
            model_id,
            load_now: provider === "local_hf",
            hf_api_token,
            api_base_url,
            api_key,
          }),
        });
        showToast(`Active model configured: ${model_id}`, "success");
        await refreshModels();
        await refreshDashboard();
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "Apply & Load Model";
      }
    });
  }

  window.CodeInsight = {
    apiFetch,
    showToast,
    escapeHtml,
    renderMarkdown,
    renderSources,
    switchView,
    refreshDashboard,
  };

  document.addEventListener("DOMContentLoaded", () => {
    initNavigation();
    refreshDashboard();
  });
})();
