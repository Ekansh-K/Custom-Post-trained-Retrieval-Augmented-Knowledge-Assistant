const $ = (id) => document.getElementById(id);
const state = { ready: false, generationReady: false, busy: false, originalQuestion: "", lastRequest: null, source: null, sourceRequest: 0 };

function setConnection(ready, label) {
  state.ready = ready;
  $("connection").className = `connection ${ready ? "ready" : "offline"}`;
  $("connection-text").textContent = label;
  $("reconnect").hidden = ready;
  updateControls();
}

function updateControls() {
  $("runtime").disabled = state.busy || $("start-session").disabled;
  $("answer-button").hidden = !state.generationReady;
  $("answer-button").disabled = state.busy || !state.ready || !state.generationReady;
  for (const id of ["search-button", "followup-button", "retry"]) $(id).disabled = state.busy || !state.ready;
  for (const id of ["question", "followup-query", "new-search"]) $(id).disabled = state.busy;
  document.querySelectorAll("[data-example]").forEach((button) => { button.disabled = state.busy || !state.ready; });
  $("search-form").setAttribute("aria-busy", String(state.busy));
  $("results").setAttribute("aria-busy", String(state.busy));
}

async function readJson(response) {
  if (!response.ok) {
    const error = new Error("The search service is unavailable. Reconnect and try again.");
    error.status = response.status;
    if (response.status === 429) {
      const seconds = Math.max(1, Math.min(60, Number(response.headers.get("Retry-After")) || 1));
      error.message = `Another search is running. Try again in ${seconds} second${seconds === 1 ? "" : "s"}.`;
    } else if (response.status === 422) error.message = "Enter a question between 1 and 2,000 characters.";
    else if (response.status === 503) {
      const body = await response.json().catch(() => ({}));
      if (body.detail?.code === "generation_unavailable") {
        error.code = body.detail.code;
        error.message = body.detail.message;
      }
    }
    throw error;
  }
  return response.json();
}

async function requestJson(url, options = {}, timeoutMs = 10000) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await readJson(await fetch(url, { ...options, signal: controller.signal }));
  } catch (error) {
    if (controller.signal.aborted) {
      const timeoutError = new Error("The request timed out.");
      timeoutError.name = "TimeoutError";
      throw timeoutError;
    }
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

async function connect() {
  $("reconnect").disabled = true;
  $("connection-text").textContent = "Connecting";
  try {
    const [corpus, ready, generation] = await Promise.all([
      requestJson("/v1/corpus", { cache: "no-store" }),
      requestJson("/readyz", { cache: "no-store" }),
      requestJson("/v1/generation", { cache: "no-store" }).catch(() => ({ ready: false })),
    ]);
    if (ready.index_fingerprint !== corpus.index_fingerprint) throw new Error("Collection mismatch");
    $("sidebar-count").textContent = `${Number(corpus.document_count).toLocaleString()} passages`;
    $("corpus-kind").textContent = corpus.baseline_kind === "beir_hotpot_v1" ? "Full BEIR HotpotQA"
      : corpus.baseline_kind.startsWith("reconstructed") ? "Reconstructed collection" : "Prepared collection";
    setGeneration(generation);
    setConnection(true, "Ready to search");
  } catch {
    $("sidebar-count").textContent = "Corpus unavailable";
    setConnection(false, "Service unavailable");
  } finally {
    $("reconnect").disabled = false;
  }
}

function setGeneration(generation) {
  const remote = generation.runtime === "kaggle";
  state.generationReady = generation.ready === true;
  $("runtime").hidden = !remote;
  $("mode").hidden = remote;
  $("runtime").textContent = state.generationReady ? "Disconnect Kaggle" : "Connect Kaggle";
  $("page-note").textContent = remote
    ? (state.generationReady ? "Qwen answers use your private Kaggle session. Searches run locally."
      : "Connect Kaggle to generate answers with Qwen.")
    : (state.generationReady ? "Open a source to check the answer's evidence." : "Generated answers are unavailable on this runtime.");
  updateControls();
}

async function changeSession(disconnect) {
  const body = disconnect ? { disconnect: true } : { url: $("session-url").value.trim() };
  $("session-url").value = "";
  $("start-session").disabled = $("session-url").disabled = true;
  $("session-status").textContent = "Loading Qwen on Kaggle. This can take several minutes.";
  updateControls();
  try {
    const result = await requestJson("/v1/generation/session", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
    }, 960000);
    setGeneration(result);
    $("session-dialog").close();
    $("error-box").hidden = true;
    $("request-status").textContent = disconnect
      ? "Disconnected. Stop the Kaggle session to release the GPUs." : "Qwen is ready.";
  } catch (error) {
    const message = error.code === "generation_unavailable" ? error.message : "Could not update the Kaggle session.";
    if ($("session-dialog").open) $("session-status").textContent = message;
    else showError(message);
  } finally {
    $("start-session").disabled = $("session-url").disabled = false;
    updateControls();
  }
}

$("runtime").addEventListener("click", () => {
  if (state.generationReady) return changeSession(true);
  $("session-status").textContent = "";
  $("session-dialog").showModal();
  $("session-url").focus();
});
$("session-form").addEventListener("submit", event => {
  event.preventDefault();
  if (!$("start-session").disabled) changeSession(false);
});
$("cancel-session").addEventListener("click", () => $("session-dialog").close());
$("session-dialog").addEventListener("close", () => { $("session-url").value = ""; });
document.addEventListener("visibilitychange", async () => {
  if (document.hidden || $("runtime").hidden || state.busy || $("start-session").disabled) return;
  const status = await requestJson("/v1/generation", { cache: "no-store" }).catch(() => null);
  if (!status || state.busy || $("start-session").disabled) return;
  if (state.generationReady && !status.ready) $("request-status").textContent = "Kaggle disconnected. Local search is available.";
  setGeneration(status);
});

function showError(message, retry = false) {
  $("error-message").textContent = message;
  $("error-box").hidden = false;
  $("retry").hidden = !retry;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function renderResults(data) {
  const generated = data.search_type === "answer";
  $("answer-section").hidden = !generated;
  $("generated-answer").textContent = generated ? (data.answer || "No answer was produced.") : "";
  const queries = generated ? data.search_queries ?? [] : [];
  const article = generated && data.related_article;
  $("related-article").hidden = !article;
  $("read-related").onclick = article ? () => openSource(article, data.index_fingerprint, true) : null;
  $("search-history").hidden = !queries.length;
  $("search-history").textContent = queries.length ? "Qwen searched for " + queries.map(q => "“" + q + "”").join(" and ") + "." : "";
  $("results-heading").textContent = generated ? "Retrieved evidence" : "Retrieved sources";
  $("results").replaceChildren();
  for (const passage of data.passages) {
    const card = element("article", "source-card");
    const heading = element("div", "card-heading");
    const rank = element("span", "rank", String(passage.rank));
    rank.setAttribute("aria-label", `Rank ${passage.rank}`);
    heading.append(rank, element("h3", "", passage.title));
    const footer = element("div", "card-footer");
    const open = element("button", "open-source", "Read source");
    open.type = "button";
    open.setAttribute("aria-label", `Read source: ${passage.title}`);
    open.addEventListener("click", () => openSource(passage, data.index_fingerprint));
    footer.append(element("span", "source-caption", "Retrieved passage"), open);
    card.append(heading, element("p", "passage-preview", passage.text), footer);
    $("results").append(card);
  }
  $("results-meta").textContent = `${data.passages.length} passages · ${(data.elapsed_ms / 1000).toFixed(2)} s`;
  $("search-type").textContent = generated ? "Answer evidence" : data.search_type === "followup" ? "Follow-up search" : "Initial search";
  $("followup-context").textContent = `Question: ${data.question}`;
  $("results-section").hidden = false;
  $("empty-state").hidden = true;
  $("examples").hidden = true;
}

async function search(query, question = null) {
  if (state.busy || !state.ready) return;
  query = query.trim();
  if (!query || query.length > 2000) {
    $("request-status").textContent = "";
    showError("Enter a question between 1 and 2,000 characters.");
    return;
  }
  return submitRequest({ kind: "retrieve", query, question });
}

async function submitRequest(request) {
  const generated = request.kind === "answer";
  if (state.busy || !state.ready || (generated && !state.generationReady)) return;
  const { query, question } = request;
  state.busy = true;
  state.lastRequest = request;
  $("error-box").hidden = true;
  $("request-status").textContent = generated ? "Generating answer…" : "Searching the collection…";
  $("request-status").classList.add("loading");
  updateControls();
  try {
    const data = await requestJson(generated ? "/v1/answer" : "/v1/retrieve", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(generated ? { question } : question ? { query, question } : { query }),
    }, generated ? 180000 : 30000);
    renderResults(data);
    state.originalQuestion = data.question;
    $("followup-query").value = "";
    $("request-status").textContent = generated
      ? "Check the sources below. They may support only part of the answer."
      : "Search complete. Open a source to inspect the evidence.";
  } catch (error) {
    const timedOut = error.name === "TimeoutError";
    const message = timedOut ? (generated ? "The answer took too long. Try again. Generation may still be running." : "Search took too long. Try again. The previous search may still be running.")
      : error instanceof TypeError ? "The API could not be reached. Reconnect and try again." : error.message;
    if (!timedOut && error.code !== "generation_unavailable" && (!error.status || error.status === 503)) setConnection(false, "Service unavailable");
    if (error.code === "generation_unavailable" && !$("runtime").hidden) {
      setGeneration(await requestJson("/v1/generation").catch(() => ({ runtime: "kaggle", ready: false })));
    }
    showError(message, !generated || state.generationReady);
    $("request-status").textContent = generated ? "Answer generation did not complete." : "Search did not complete.";
  } finally {
    state.busy = false;
    $("request-status").classList.remove("loading");
    updateControls();
  }
}

async function openSource(passage, fingerprint, related = false) {
  const request = ++state.sourceRequest;
  state.source = null;
  $("source-kind").textContent = related ? "Related article" : "Retrieved passage";
  $("source-title").textContent = passage.title;
  $("source-id").textContent = passage.source_id;
  $("source-text").textContent = "";
  $("source-status").textContent = "Verifying source…";
  $("copy-source").disabled = true;
  $("copy-source").textContent = "Copy passage";
  $("source-dialog").showModal();
  try {
    const data = await requestJson(`/v1/sources/${encodeURIComponent(passage.source_id)}`, { cache: "no-store" });
    if (request !== state.sourceRequest || !$("source-dialog").open) return;
    if (data.index_fingerprint !== fingerprint || data.source.source_id !== passage.source_id
        || data.source.title !== passage.title) {
      $("source-status").textContent = "The collection changed. Close this panel and run your search again.";
      return;
    }
    state.source = data.source;
    $("source-title").textContent = data.source.title;
    $("source-text").textContent = data.source.text;
    $("source-status").textContent = related ? "Title match found after generation" : "Source verified";
    $("copy-source").disabled = false;
  } catch (error) {
    if (request === state.sourceRequest && $("source-dialog").open) {
      $("source-status").textContent = error.status === 404 ? "This source is no longer available."
        : error.name === "TimeoutError" ? "Source verification took too long. Close this panel and try again."
        : "Source could not be verified. Close this panel and try again.";
    }
  }
}

$("search-form").addEventListener("submit", (event) => { event.preventDefault(); search($("question").value); });
$("question").addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") { event.preventDefault(); $("search-form").requestSubmit(); }
});
$("followup-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.originalQuestion) search($("followup-query").value, state.originalQuestion);
});
document.querySelectorAll("[data-example]").forEach((button) => button.addEventListener("click", () => {
  $("question").value = button.dataset.example;
  search(button.dataset.example);
}));
$("retry").addEventListener("click", () => {
  if (state.lastRequest) submitRequest(state.lastRequest);
});
$("answer-button").addEventListener("click", () => {
  if (state.originalQuestion) submitRequest({ kind: "answer", question: state.originalQuestion });
});
$("reconnect").addEventListener("click", connect);
$("new-search").addEventListener("click", () => {
  if (state.busy) return;
  state.originalQuestion = "";
  state.lastRequest = null;
  $("question").value = "";
  $("followup-query").value = "";
  $("results").replaceChildren();
  $("results-section").hidden = true;
  $("answer-section").hidden = true;
  $("related-article").hidden = true;
  $("read-related").onclick = null;
  $("generated-answer").textContent = "";
  $("empty-state").hidden = false;
  $("examples").hidden = false;
  $("error-box").hidden = true;
  $("request-status").textContent = "";
  $("question").focus();
});
$("close-source").addEventListener("click", () => $("source-dialog").close());
$("source-dialog").addEventListener("close", () => { state.sourceRequest++; state.source = null; });
$("copy-source").addEventListener("click", async () => {
  if (!state.source) return;
  try {
    await navigator.clipboard.writeText(`${state.source.title}\n\n${state.source.text}\n\nSource ID: ${state.source.source_id}`);
    $("copy-source").textContent = "Copied";
  } catch {
    $("source-status").textContent = "Copy is unavailable. Select the passage text to copy it.";
  }
});
connect();
