const id = (name) => document.getElementById(name);
const pdf = id("pdf");
const question = id("question");
const documentScope = id("document-scope");
const askButton = id("ask-button");
const uploadButton = id("upload-button");
const sampleButton = id("sample-button");
const removeDialog = id("remove-dialog");
const confirmRemove = id("confirm-remove");
const cancelRemove = id("cancel-remove");
const sampleQuestion = "Which color permit is needed for weekend archive access?";
const fileLimit = 5 * 1024 * 1024;
const collection = browserCollection();
let indexedDocuments = [];
let indexing = false;
let asking = false;
let removing = false;
let pendingRemoval = null;
let evidenceRequest = 0;
let documentsRequest = 0;

function browserCollection() {
  const key = "docqa-workspace";
  const fresh = "web-" + Array.from(crypto.getRandomValues(new Uint8Array(16)),
    (byte) => byte.toString(16).padStart(2, "0")).join("");
  try {
    const saved = localStorage.getItem(key);
    if (saved && /^web-[a-f0-9]{32}$/.test(saved)) return saved;
    localStorage.setItem(key, fresh);
  } catch {
    // Browsers that block storage use an isolated collection for this tab.
  }
  return fresh;
}

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(typeof payload.detail === "string" ? payload.detail : "The request could not be completed. Try again.");
  }
  return response;
}

function status(name, message, kind = "") {
  const node = id(name);
  node.textContent = message;
  node.dataset.kind = kind;
}

function updateControls() {
  pdf.disabled = indexing || removing;
  uploadButton.disabled = pdf.disabled || !pdf.files.length;
  sampleButton.disabled = pdf.disabled;
  askButton.disabled = asking || indexing || removing || !indexedDocuments.length || !question.value.trim();
  documentScope.disabled = asking || indexing || removing || !indexedDocuments.length;
  confirmRemove.disabled = removing;
  cancelRemove.disabled = removing;
  for (const button of id("documents").querySelectorAll("button")) {
    button.disabled = asking || indexing || removing;
  }
}

async function updateDocuments() {
  const current = ++documentsRequest;
  const query = new URLSearchParams({collection});
  const data = await (await request("/documents?" + query)).json();
  if (documentsRequest !== current) return;
  indexedDocuments = data.documents;
  renderDocuments();
}

function renderDocuments() {
  const selection = documentScope.value;
  const titleCounts = new Map();
  for (const doc of indexedDocuments) {
    titleCounts.set(doc.title, (titleCounts.get(doc.title) || 0) + 1);
  }
  const options = indexedDocuments.map((doc) => {
    const duplicate = titleCounts.get(doc.title) > 1;
    const label = duplicate ? doc.title + " · " + doc.document_id.slice(0, 8) : doc.title;
    return new Option(label, doc.document_id);
  });
  documentScope.replaceChildren(new Option("All documents", ""), ...options);
  documentScope.value = indexedDocuments.some((doc) => doc.document_id === selection) ? selection : "";

  const rows = indexedDocuments.map((doc) => {
    const item = document.createElement("li");
    const details = document.createElement("div");
    details.className = "document-details";
    const title = document.createElement("strong");
    title.textContent = doc.title;
    const count = document.createElement("span");
    count.textContent = doc.chunks === 1 ? "1 indexed passage" : doc.chunks + " indexed passages";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "remove-document";
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", "Remove " + doc.title);
    remove.addEventListener("click", () => {
      pendingRemoval = doc;
      id("remove-title").textContent = doc.title;
      status("remove-error", "");
      removeDialog.showModal();
    });
    details.append(title, count);
    item.append(details, remove);
    return item;
  });
  id("documents").replaceChildren(...rows);
  id("document-count").textContent = String(rows.length);
  if (!asking && !id("answer-text").childElementCount && !id("answer-badge").textContent) {
    status("answer-status", rows.length ? "Ask a question to see a cited answer." : "Index a PDF or load the sample to start.");
  }
  updateControls();
}

id("remove-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!pendingRemoval || removing) return;
  const doc = pendingRemoval;
  removing = true;
  updateControls();
  status("remove-error", "Removing indexed passages…");
  let removed = false;
  try {
    const query = new URLSearchParams({collection});
    const result = await fetch("/documents/" + encodeURIComponent(doc.document_id) + "?" + query, {
      method: "DELETE",
    });
    if (result.status !== 204 && result.status !== 404) {
      throw new Error("Could not remove the document. Try again.");
    }
    documentsRequest += 1;
    indexedDocuments = indexedDocuments.filter((item) => item.document_id !== doc.document_id);
    clearAnswer();
    renderDocuments();
    status("upload-status", doc.title + " removed.");
    removeDialog.close();
    removed = true;
  } catch (error) {
    status("remove-error", error.message, "error");
  } finally {
    removing = false;
    updateControls();
    if (removed) (id("documents").querySelector("button") || pdf).focus();
  }
});
cancelRemove.addEventListener("click", () => removeDialog.close());
removeDialog.addEventListener("cancel", (event) => {
  if (removing) event.preventDefault();
});
removeDialog.addEventListener("close", () => { pendingRemoval = null; });

async function index(source, title, fillExample = false) {
  indexing = true;
  updateControls();
  status("upload-status", "Indexing " + title + "…");
  try {
    const file = await source();
    if (file.size > fileLimit) throw new Error("Choose a PDF no larger than 5 MB.");
    const query = new URLSearchParams({collection, title});
    const response = await request("/documents/pdf?" + query, {
      method: "POST", headers: {"Content-Type": "application/pdf"}, body: file,
    });
    const result = await response.json();
    status("upload-status", result.created ? title + " indexed." : title + " was already indexed.");
    if (!fillExample) {
      pdf.value = "";
      status("file-hint", "Text PDFs up to 5 MB");
    }
    if (fillExample && !question.value.trim()) {
      question.value = sampleQuestion;
      question.focus();
    }
    await updateDocuments();
  } catch (error) {
    status("upload-status", error.message, "error");
  } finally {
    indexing = false;
    updateControls();
  }
}

function resetEvidence(message) {
  evidenceRequest += 1;
  id("evidence-body").hidden = true;
  status("evidence-status", message);
}

function clearAnswer() {
  const badge = id("answer-badge");
  badge.hidden = true;
  badge.textContent = "";
  id("answer-text").replaceChildren();
  resetEvidence("Select a citation to inspect the passage it came from.");
}

function renderPassage(body, quote) {
  const passage = id("evidence-passage");
  const text = body.replace(/\s+/g, " ").trim();
  const start = text.indexOf(quote);
  if (start < 0) {
    passage.textContent = text;
    return;
  }
  const mark = document.createElement("mark");
  mark.textContent = quote;
  passage.replaceChildren(text.slice(0, start), mark, text.slice(start + quote.length));
}

async function inspect(citation, moveFocus = true) {
  resetEvidence("Loading source passage…");
  const current = evidenceRequest;
  if (moveFocus) id("evidence-heading").focus();
  try {
    const query = new URLSearchParams({collection});
    const response = await request("/passages/" + encodeURIComponent(citation.chunk_id) + "?" + query);
    const source = await response.json();
    if (evidenceRequest !== current) return;
    id("evidence-title").textContent = source.title;
    id("evidence-page").textContent = "Page " + source.page + " · Passage " + source.chunk_id;
    renderPassage(source.body, citation.quote);
    id("evidence-body").hidden = false;
    status("evidence-status", "");
  } catch (error) {
    if (evidenceRequest === current) status("evidence-status", error.message, "error");
  }
}

function renderAnswer(result) {
  const badge = id("answer-badge");
  badge.hidden = false;
  if (result.abstained || !result.claims.length) {
    badge.textContent = "Insufficient evidence";
    badge.dataset.kind = "abstained";
    status("answer-status", "No passage supported an answer to this question.");
    return;
  }
  status("answer-status", "");
  badge.textContent = "Cited";
  badge.dataset.kind = "cited";
  for (const claim of result.claims) {
    const row = document.createElement("p");
    row.textContent = claim.statement;
    const citation = document.createElement("button");
    citation.type = "button";
    citation.className = "citation";
    citation.textContent = "[" + claim.citation.source + "]";
    citation.setAttribute("aria-label", "Inspect " + claim.citation.title + ", page " + claim.citation.page);
    citation.addEventListener("click", () => inspect(claim.citation));
    row.append(" ", citation);
    id("answer-text").append(row);
  }
  void inspect(result.claims[0].citation, false);
}

pdf.addEventListener("change", () => {
  status("file-hint", pdf.files[0]?.name || "Text PDFs up to 5 MB");
  updateControls();
});
question.addEventListener("input", updateControls);
documentScope.addEventListener("change", () => {
  clearAnswer();
  status("answer-status", "Ask a question to see a cited answer.");
});

id("upload-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const file = pdf.files[0];
  if (file && !indexing) void index(() => file, file.name.replace(/\.pdf$/i, "").trim().slice(0, 180).trim() || "Untitled PDF");
});

sampleButton.addEventListener("click", () => {
  if (!indexing) void index(async () => (await request("/assets/archive-guide.pdf")).blob(), "Archive Access Guide", true);
});

id("ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (askButton.disabled) return;
  asking = true;
  updateControls();
  clearAnswer();
  status("answer-status", "Checking the indexed passages…");
  try {
    const response = await request("/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        collection, question: question.value.trim(), mode: id("mode").value,
        document_id: documentScope.value || null,
      }),
    });
    renderAnswer(await response.json());
  } catch (error) {
    status("answer-status", error.message, "error");
  } finally {
    asking = false;
    updateControls();
  }
});

updateDocuments().catch((error) => status("upload-status", error.message, "error"));
