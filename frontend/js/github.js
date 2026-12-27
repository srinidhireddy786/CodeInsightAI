/* GitHub Repository Analyzer Workspace controller */
(function () {
  const { apiFetch, showToast, escapeHtml, renderMarkdown, renderSources } = window.CodeInsight;

  let activeRepoId = null;
  let activeRepoFiles = [];
  let activeRepoConvId = null;
  let targetFilePath = null;
  let pollTimer = null;

  function statusBadge(status) {
    if (status === "indexed") return "badge-success";
    if (status === "failed") return "badge-danger";
    if (status === "indexing") return "badge-info";
    return "badge-warning";
  }

  async function refresh() {
    try {
      const repos = await apiFetch("/api/github/repositories");
      renderRepoList(repos);
      if (!activeRepoId && repos.length) {
        await selectRepo(repos[0].repository_id);
      } else if (activeRepoId) {
        const current = repos.find((r) => r.repository_id === activeRepoId);
        if (current) renderRepoOverview(current);
      }
    } catch (err) {
      showToast(`Failed to load repositories: ${err.message}`, "error");
    }
  }

  function renderRepoList(repos) {
    const list = document.getElementById("repoList");
    if (!repos.length) {
      list.innerHTML = '<div class="empty-state">No repositories connected yet.</div>';
      return;
    }
    list.innerHTML = "";
    for (const r of repos) {
      const card = document.createElement("div");
      card.className = "repo-card" + (r.repository_id === activeRepoId ? " active" : "");
      card.innerHTML =
        `<div class="repo-card-title"><span class="truncate">${escapeHtml(r.full_name)}</span>` +
        `<span class="badge ${statusBadge(r.status)}">${escapeHtml(r.status)}</span></div>` +
        `<div class="muted small">${escapeHtml(r.selected_branch)} &bull; ${r.total_files} files &bull; ${r.total_chunks} chunks</div>` +
        (r.status === "indexing"
          ? `<div class="progress-track"><div class="progress-fill" style="width:${r.progress}%"></div></div>`
          : "");
      card.addEventListener("click", () => selectRepo(r.repository_id));
      list.appendChild(card);
    }
  }

  async function selectRepo(repositoryId) {
    activeRepoId = repositoryId;
    activeRepoConvId = null;
    targetFilePath = null;
    updateTargetFileBanner();
    document.getElementById("fileViewerPanel").classList.add("hidden");

    try {
      const repo = await apiFetch(`/api/github/repository/${repositoryId}`);
      renderRepoOverview(repo);
      const repos = await apiFetch("/api/github/repositories");
      renderRepoList(repos);

      if (repo.status === "indexing") {
        startPolling(repositoryId);
      } else {
        stopPolling();
      }

      if (repo.status === "indexed" || repo.indexed_files.length) {
        const filesData = await apiFetch(`/api/github/repository/${repositoryId}/files`);
        activeRepoFiles = filesData.files || [];
        renderFileTree(activeRepoFiles);
      } else {
        activeRepoFiles = [];
        renderFileTree([]);
      }
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function startPolling(repositoryId) {
    stopPolling();
    pollTimer = setInterval(async () => {
      try {
        const repo = await apiFetch(`/api/github/repository/${repositoryId}`);
        renderRepoOverview(repo);
        const repos = await apiFetch("/api/github/repositories");
        renderRepoList(repos);
        if (repo.status !== "indexing") {
          stopPolling();
          if (repo.status === "indexed") {
            showToast(`Indexed ${repo.full_name}: ${repo.total_chunks} chunks across ${repo.total_files} files.`, "success");
            const filesData = await apiFetch(`/api/github/repository/${repositoryId}/files`);
            activeRepoFiles = filesData.files || [];
            renderFileTree(activeRepoFiles);
          } else if (repo.status === "failed") {
            showToast(`Indexing failed: ${repo.error || "Unknown error"}`, "error");
          }
        }
      } catch {
        stopPolling();
      }
    }, 1800);
  }

  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  function renderRepoOverview(repo) {
    const card = document.getElementById("repoOverviewCard");
    const shortSha = repo.indexed_commit_sha ? repo.indexed_commit_sha.slice(0, 7) : "not indexed";
    card.innerHTML =
      `<div class="repo-header-top">` +
        `<div>` +
          `<div class="row-actions">` +
            `<h3 style="margin:0">${escapeHtml(repo.full_name)}</h3>` +
            `<span class="badge ${statusBadge(repo.status)}">${escapeHtml(repo.status)}${repo.status === "indexing" ? " (" + repo.progress + "%)" : ""}</span>` +
            `<span class="badge badge-neutral">branch: ${escapeHtml(repo.selected_branch)}</span>` +
            `<span class="badge badge-neutral">commit: ${escapeHtml(shortSha)}</span>` +
          `</div>` +
          `<p class="muted small" style="margin:6px 0 0">${escapeHtml(repo.description || "No repository description.")}</p>` +
          `<div class="muted small" style="margin-top:4px">` +
            `<a href="${escapeHtml(repo.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(repo.url)}</a>` +
            ` &bull; ${repo.total_files} indexed files &bull; ${repo.skipped_files} skipped &bull; ${repo.total_chunks} chunks` +
          `</div>` +
          (repo.error ? `<div class="msg error small" style="margin-top:8px">${escapeHtml(repo.error)}</div>` : "") +
        `</div>` +
        `<div class="row-actions">` +
          `<button type="button" class="btn btn-sm btn-secondary" id="checkUpdatesBtn">Check Updates</button>` +
          `<button type="button" class="btn btn-sm btn-primary" id="reindexRepoBtn">Re-index</button>` +
          `<button type="button" class="btn btn-sm btn-danger" id="disconnectRepoBtn">Disconnect</button>` +
        `</div>` +
      `</div>`;

    document.getElementById("checkUpdatesBtn").addEventListener("click", () => checkUpdates(repo.repository_id));
    document.getElementById("reindexRepoBtn").addEventListener("click", () => reindexRepo(repo.repository_id));
    document.getElementById("disconnectRepoBtn").addEventListener("click", () => disconnectRepo(repo.repository_id));
  }

  function renderFileTree(files) {
    const filter = (document.getElementById("fileFilterInput").value || "").toLowerCase();
    const filtered = filter ? files.filter((f) => f.toLowerCase().includes(filter)) : files;
    document.getElementById("fileCountBadge").textContent = `${files.length} files`;

    const tree = document.getElementById("repoFileList");
    if (!filtered.length) {
      tree.innerHTML = '<div class="empty-state">No files match or repository not indexed yet.</div>';
      return;
    }
    tree.innerHTML = "";
    for (const filePath of filtered) {
      const el = document.createElement("div");
      el.className = "file-item" + (filePath === targetFilePath ? " active" : "");
      el.textContent = filePath;
      el.title = filePath;
      el.addEventListener("click", () => openFile(filePath));
      tree.appendChild(el);
    }
  }

  async function openFile(filePath) {
    if (!activeRepoId) return;
    try {
      const data = await apiFetch(
        `/api/github/repository/${activeRepoId}/file?path=${encodeURIComponent(filePath)}`
      );
      document.getElementById("viewerFileName").textContent = filePath;
      document.getElementById("fileViewerContent").textContent = data.content;
      document.getElementById("fileViewerPanel").classList.remove("hidden");
      document.getElementById("askAboutFileBtn").onclick = () => {
        targetFilePath = filePath;
        updateTargetFileBanner();
        renderFileTree(activeRepoFiles);
        document.getElementById("repoQueryInput").focus();
      };
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function updateTargetFileBanner() {
    const banner = document.getElementById("repoTargetFileBanner");
    document.getElementById("repoTargetFileLabel").textContent = targetFilePath || "";
    banner.classList.toggle("hidden", !targetFilePath);
  }

  async function connectRepository(e) {
    e.preventDefault();
    const url = document.getElementById("repoUrlInput").value.trim();
    const branch = document.getElementById("repoBranchInput").value.trim() || null;
    const github_token = document.getElementById("repoTokenInput").value.trim() || null;
    const btn = document.getElementById("connectRepoBtn");

    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Connecting...';
    try {
      const repo = await apiFetch("/api/github/connect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url, branch, github_token, auto_index: true }),
      });
      document.getElementById("repoTokenInput").value = "";
      showToast(`Connected ${repo.full_name}. Indexing started in background.`, "success");
      await selectRepo(repo.repository_id);
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Connect & Index";
    }
  }

  async function checkUpdates(repositoryId) {
    try {
      const res = await apiFetch(`/api/github/repository/${repositoryId}/updates`);
      if (res.has_updates) {
        showToast("New commits detected on GitHub! Click Re-index to refresh.", "info");
      } else {
        showToast("Repository index is up to date with latest commit.", "success");
      }
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function reindexRepo(repositoryId) {
    try {
      await apiFetch(`/api/github/repository/${repositoryId}/reindex`, { method: "POST" });
      showToast("Repository re-indexing started.", "info");
      await selectRepo(repositoryId);
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function disconnectRepo(repositoryId) {
    try {
      await apiFetch(`/api/github/repository/${repositoryId}`, { method: "DELETE" });
      showToast("Repository disconnected and index deleted.", "info");
      if (activeRepoId === repositoryId) {
        activeRepoId = null;
        activeRepoFiles = [];
        document.getElementById("repoOverviewCard").innerHTML =
          '<div class="empty-state">Select or connect a GitHub repository.</div>';
        renderFileTree([]);
      }
      await refresh();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function appendRepoMessage(msg) {
    const container = document.getElementById("repoMessages");
    const empty = container.querySelector(".empty-chat");
    if (empty) empty.remove();

    const card = document.createElement("div");
    card.className = `msg ${msg.role}`;

    const header = document.createElement("div");
    header.className = "msg-header";
    header.innerHTML =
      `<span class="msg-role">${msg.role === "user" ? "You" : msg.role === "error" ? "Error" : "Repo Analyzer AI"}</span>` +
      `<span>${escapeHtml(msg.metaText || "")}</span>`;
    card.appendChild(header);

    const body = document.createElement("div");
    body.className = "msg-body";
    body.innerHTML = msg.role === "error" ? escapeHtml(msg.content) : renderMarkdown(msg.content);
    card.appendChild(body);

    const srcEl = renderSources(msg.sources, openFile);
    if (srcEl) card.appendChild(srcEl);

    container.appendChild(card);
    container.scrollTop = container.scrollHeight;
  }

  async function runRepoQuery(queryText) {
    if (!activeRepoId) {
      showToast("Please connect and select a repository first.", "error");
      return;
    }
    appendRepoMessage({ role: "user", content: queryText, metaText: targetFilePath ? `File: ${targetFilePath}` : "" });

    const btn = document.getElementById("repoQuerySubmitBtn");
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Analyzing...';
    try {
      const resp = await apiFetch(`/api/github/repository/${activeRepoId}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: queryText,
          file_path: targetFilePath,
          conversation_id: activeRepoConvId,
        }),
      });
      activeRepoConvId = resp.conversation_id;
      appendRepoMessage({
        role: "assistant",
        content: resp.answer,
        sources: resp.sources,
        metaText: `${resp.model_used.split("/").pop()} • ${resp.total_latency_ms} ms`,
      });
    } catch (err) {
      appendRepoMessage({ role: "error", content: err.message });
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Ask Repo";
    }
  }

  async function runPresetAnalysis(analysisType, label) {
    if (!activeRepoId) {
      showToast("Please connect and select a repository first.", "error");
      return;
    }
    appendRepoMessage({ role: "user", content: `Analyze repository: ${label}` });
    const btn = document.getElementById("repoQuerySubmitBtn");
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Analyzing...';
    try {
      const resp = await apiFetch(`/api/github/repository/${activeRepoId}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          analysis_type: analysisType,
          target_file: targetFilePath,
        }),
      });
      appendRepoMessage({
        role: "assistant",
        content: resp.answer,
        sources: resp.sources,
        metaText: `${label} • ${resp.total_latency_ms} ms`,
      });
    } catch (err) {
      appendRepoMessage({ role: "error", content: err.message });
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Ask Repo";
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("connectRepoForm").addEventListener("submit", connectRepository);
    document.getElementById("refreshReposBtn").addEventListener("click", refresh);
    document.getElementById("fileFilterInput").addEventListener("input", () => renderFileTree(activeRepoFiles));
    document.getElementById("closeFileViewerBtn").addEventListener("click", () => {
      document.getElementById("fileViewerPanel").classList.add("hidden");
    });
    document.getElementById("clearTargetFileBtn").addEventListener("click", () => {
      targetFilePath = null;
      updateTargetFileBanner();
      renderFileTree(activeRepoFiles);
    });
    document.getElementById("repoQueryForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const input = document.getElementById("repoQueryInput");
      const text = input.value.trim();
      if (!text) return;
      input.value = "";
      runRepoQuery(text);
    });
    document.getElementById("analysisButtonsBar").addEventListener("click", (e) => {
      const chip = e.target.closest(".chip-btn");
      if (!chip) return;
      runPresetAnalysis(chip.dataset.analysis, chip.textContent.trim());
    });
  });

  window.GithubUI = {
    refresh,
    selectRepo,
  };
})();
