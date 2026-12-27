/* Knowledge-Base Management Workspace controller */
(function () {
  const { apiFetch, showToast, escapeHtml } = window.CodeInsight;

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  async function refresh() {
    try {
      const [status, docs] = await Promise.all([
        apiFetch("/api/knowledge/status"),
        apiFetch("/api/knowledge/documents"),
      ]);

      document.getElementById("kbTotalDocs").textContent = String(status.total_documents);
      document.getElementById("kbIndexedDocs").textContent = String(status.indexed_documents);
      document.getElementById("kbTotalChunks").textContent = String(status.total_chunks);
      document.getElementById("kbVectorCount").textContent = String(status.index_size_vectors);
      document.getElementById("kbStoreStatus").textContent = status.vector_store_ready
        ? `Ready (${status.embedding_model.split("/").pop()})`
        : "Not built yet";

      const tbody = document.getElementById("kbDocumentsBody");
      if (!docs.length) {
        tbody.innerHTML = '<tr><td colspan="7" class="empty-cell">No documents uploaded yet.</td></tr>';
        return;
      }

      tbody.innerHTML = "";
      for (const doc of docs) {
        const tr = document.createElement("tr");
        const badgeClass = doc.status === "indexed" ? "badge-success" : doc.status === "failed" ? "badge-danger" : "badge-warning";
        tr.innerHTML =
          `<td><strong>${escapeHtml(doc.filename)}</strong>` +
            (doc.error ? `<div class="muted small">${escapeHtml(doc.error)}</div>` : "") +
          `</td>` +
          `<td><span class="badge badge-neutral">${escapeHtml(doc.file_type)}</span></td>` +
          `<td>${formatBytes(doc.size_bytes)}</td>` +
          `<td>${doc.chunk_count}</td>` +
          `<td><span class="badge ${badgeClass}">${escapeHtml(doc.status)}</span></td>` +
          `<td class="muted small">${doc.indexed_at ? new Date(doc.indexed_at).toLocaleString() : "-"}</td>` +
          `<td><button type="button" class="btn btn-sm btn-danger del-doc-btn">Delete</button></td>`;
        tr.querySelector(".del-doc-btn").addEventListener("click", () => deleteDocument(doc.document_id, doc.filename));
        tbody.appendChild(tr);
      }
    } catch (err) {
      showToast(`Knowledge base refresh failed: ${err.message}`, "error");
    }
  }

  async function uploadFiles(fileList) {
    if (!fileList || !fileList.length) return;
    const uploadBtn = document.getElementById("kbUploadBtn");
    uploadBtn.disabled = true;
    uploadBtn.innerHTML = '<span class="spinner"></span> Indexing...';

    let successCount = 0;
    for (const file of fileList) {
      const formData = new FormData();
      formData.append("file", file);
      try {
        await apiFetch("/api/knowledge/upload?auto_index=true", {
          method: "POST",
          body: formData,
        });
        successCount += 1;
      } catch (err) {
        showToast(`${file.name}: ${err.message}`, "error");
      }
    }

    if (successCount > 0) {
      showToast(`Indexed ${successCount} document(s) into FAISS.`, "success");
    }

    uploadBtn.disabled = false;
    uploadBtn.textContent = "Select Files";
    document.getElementById("kbFileInput").value = "";
    await refresh();
  }

  async function reindexAll() {
    const btn = document.getElementById("kbReindexBtn");
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Re-indexing...';
    try {
      await apiFetch("/api/knowledge/index", { method: "POST" });
      showToast("Knowledge base re-indexed successfully.", "success");
      await refresh();
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Re-index All";
    }
  }

  async function deleteDocument(documentId, filename) {
    try {
      await apiFetch(`/api/knowledge/documents/${documentId}`, { method: "DELETE" });
      showToast(`Removed '${filename}' and updated FAISS index.`, "info");
      await refresh();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const fileInput = document.getElementById("kbFileInput");
    const dropzone = document.getElementById("kbDropzone");

    document.getElementById("kbUploadBtn").addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", (e) => uploadFiles(e.target.files));
    document.getElementById("kbReindexBtn").addEventListener("click", reindexAll);
    document.getElementById("kbRefreshBtn").addEventListener("click", refresh);

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      uploadFiles(e.dataTransfer.files);
    });
  });

  window.KnowledgeUI = {
    refresh,
  };
})();
