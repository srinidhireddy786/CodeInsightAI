/* AI Assistant Workspace controller */
(function () {
  const { apiFetch, showToast, escapeHtml, renderMarkdown, renderSources } = window.CodeInsight;

  let activeConversationId = null;

  const taskSelect = () => document.getElementById("taskSelect");
  const langSelect = () => document.getElementById("languageSelect");
  const topKSelect = () => document.getElementById("topKSelect");
  const useRagToggle = () => document.getElementById("useRagToggle");
  const codeWrapper = () => document.getElementById("codeInputWrapper");
  const codeInput = () => document.getElementById("codeInput");
  const errorMsgInput = () => document.getElementById("errorMsgInput");
  const showCodeBtn = () => document.getElementById("showCodeBtn");
  const promptInput = () => document.getElementById("promptInput");
  const messagesEl = () => document.getElementById("assistantMessages");

  function syncTaskControls() {
    const task = taskSelect().value;
    const needsCode = ["explain", "debug", "optimize", "document"].includes(task);
    errorMsgInput().classList.toggle("hidden", task !== "debug");
    if (needsCode) {
      codeWrapper().classList.remove("hidden");
      showCodeBtn().style.display = "none";
    }
    const placeholders = {
      query: "Ask a programming question (uses indexed Knowledge Base if enabled)...",
      generate: "Describe the program, function, or algorithm you want generated...",
      explain: "What should I focus on while explaining this code? (e.g., Explain flow & complexity)",
      debug: "Describe the bug or unexpected behavior...",
      optimize: "Describe optimization goals (e.g., Reduce time complexity and memory)...",
      document: "Describe documentation style (e.g., Google-style docstrings and README usage)...",
    };
    promptInput().placeholder = placeholders[task] || placeholders.query;
  }

  function setTask(task) {
    taskSelect().value = task;
    syncTaskControls();
  }

  function appendMessage(msg) {
    const container = messagesEl();
    const empty = container.querySelector(".empty-chat");
    if (empty) empty.remove();

    const card = document.createElement("div");
    card.className = `msg ${msg.role === "user" ? "user" : msg.role === "error" ? "error" : "assistant"}`;

    const metaBits = [];
    if (msg.task_type) metaBits.push(msg.task_type.toUpperCase());
    if (msg.language) metaBits.push(msg.language);
    if (msg.metaText) metaBits.push(msg.metaText);

    const header = document.createElement("div");
    header.className = "msg-header";
    header.innerHTML =
      `<span class="msg-role">${msg.role === "user" ? "You" : msg.role === "error" ? "Error" : "CodeInsight AI"}</span>` +
      `<span>${escapeHtml(metaBits.join(" • "))}</span>`;
    card.appendChild(header);

    const body = document.createElement("div");
    body.className = "msg-body";
    if (msg.role === "user") {
      let contentMd = msg.content || "";
      if (msg.code) {
        contentMd += `\n\n\`\`\`${msg.language || ""}\n${msg.code}\n\`\`\``;
      }
      body.innerHTML = renderMarkdown(contentMd);
    } else if (msg.role === "error") {
      body.textContent = msg.content;
    } else {
      body.innerHTML = renderMarkdown(msg.content);
    }
    card.appendChild(body);

    const srcEl = renderSources(msg.sources);
    if (srcEl) card.appendChild(srcEl);

    container.appendChild(card);
    container.scrollTop = container.scrollHeight;
  }

  async function refreshHistory() {
    try {
      const convs = await apiFetch("/api/assistant/history");
      const list = document.getElementById("convList");
      const assistantConvs = convs.filter((c) => !c.repository_id);
      if (!assistantConvs.length) {
        list.innerHTML = '<div class="empty-state">No saved conversations.</div>';
        return;
      }
      list.innerHTML = "";
      for (const c of assistantConvs) {
        const item = document.createElement("div");
        item.className = "conv-item" + (c.conversation_id === activeConversationId ? " active" : "");
        item.innerHTML =
          `<span class="conv-title" title="${escapeHtml(c.title)}">${escapeHtml(c.title)}</span>` +
          `<button type="button" class="btn-link del-conv-btn" title="Delete">&times;</button>`;
        item.addEventListener("click", (e) => {
          if (e.target.closest(".del-conv-btn")) {
            deleteConversation(c.conversation_id);
            return;
          }
          loadConversation(c.conversation_id);
        });
        list.appendChild(item);
      }
    } catch (err) {
      showToast(`Failed to load conversations: ${err.message}`, "error");
    }
  }

  async function loadConversation(conversationId) {
    try {
      const conv = await apiFetch(`/api/assistant/history/${conversationId}`);
      activeConversationId = conv.conversation_id;
      const container = messagesEl();
      container.innerHTML = "";
      for (const m of conv.messages) {
        appendMessage(m);
      }
      await refreshHistory();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function deleteConversation(conversationId) {
    try {
      await apiFetch(`/api/assistant/history/${conversationId}`, { method: "DELETE" });
      if (activeConversationId === conversationId) startNewConversation();
      await refreshHistory();
      showToast("Conversation deleted.", "info");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function startNewConversation() {
    activeConversationId = null;
    messagesEl().innerHTML =
      '<div class="empty-chat"><h3>New Assistant Session</h3>' +
      '<p class="muted">Choose a task, optionally paste code, and submit your request.</p></div>';
    refreshHistory();
  }

  async function submitAssistant(e) {
    e.preventDefault();
    const task = taskSelect().value;
    const query = promptInput().value.trim();
    const code = codeInput().value.trim();
    const language = langSelect().value;
    const use_rag = useRagToggle().checked;
    const top_k = Number(topKSelect().value);
    const error_message = errorMsgInput().value.trim();

    if (!query) {
      showToast("Please enter a prompt or question.", "error");
      return;
    }

    appendMessage({ role: "user", content: query, code: code || null, task_type: task, language });

    const submitBtn = document.getElementById("assistantSubmitBtn");
    submitBtn.disabled = true;
    submitBtn.innerHTML = '<span class="spinner"></span> Thinking...';

    try {
      const endpoint = `/api/assistant/${task}`;
      const resp = await apiFetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          code: code || null,
          language,
          task_type: task,
          conversation_id: activeConversationId,
          use_rag,
          top_k,
          error_message: error_message || null,
        }),
      });

      activeConversationId = resp.conversation_id;
      promptInput().value = "";
      appendMessage({
        role: "assistant",
        content: resp.answer,
        task_type: resp.task_type,
        language,
        sources: resp.sources,
        metaText: `${resp.model_used.split("/").pop()} • ${resp.total_latency_ms} ms`,
      });
      await refreshHistory();
    } catch (err) {
      appendMessage({ role: "error", content: err.message });
      showToast(err.message, "error");
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Run Assistant";
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    taskSelect().addEventListener("change", syncTaskControls);
    document.getElementById("toggleCodeBtn").addEventListener("click", () => {
      codeWrapper().classList.add("hidden");
      showCodeBtn().style.display = "inline-flex";
    });
    showCodeBtn().addEventListener("click", () => {
      codeWrapper().classList.remove("hidden");
      showCodeBtn().style.display = "none";
    });
    document.getElementById("newConvBtn").addEventListener("click", startNewConversation);
    document.getElementById("assistantForm").addEventListener("submit", submitAssistant);
    promptInput().addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        document.getElementById("assistantForm").requestSubmit();
      }
    });
    syncTaskControls();
  });

  window.AssistantUI = {
    setTask,
    refreshHistory,
    loadConversation,
  };
})();
