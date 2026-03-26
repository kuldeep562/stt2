// =====================================================
// app.js — Frontend WebSocket + UI handler
// =====================================================
// CHANGES FROM PREVIOUS VERSION
// ─────────────────────────────────────────────────────
// JS-01  sanitizeConsultationText() — strips ICD/SNOMED artifacts
//        before text is sent to the WebSocket (carried forward).
//
// JS-02  submitData() sanitizes textarea before sending (carried forward).
//
// JS-03  Progress bar uses TOTAL_FIELDS = 16 (carried forward).
//
// JS-04  ICD CODE BADGE SYSTEM — new feature.
//        After AI chips render, each chip text is looked up against
//        the backend /autocomplete_disease endpoint. If a match is
//        found in the ICD-10 database, a clickable ICD badge is
//        appended to the chip showing the code (e.g. [E11.9]).
//        Clicking the badge opens a small tooltip with full ICD name.
//        Only chips in ICD_ENRICHED_FIELDS get this treatment.
//        Lookup is debounced/batched and runs silently in background.
//
// JS-05  enrichAllChipsWithIcd() — scans all rendered chips in
//        ICD_ENRICHED_FIELDS after AI populates them, queries the
//        backend, and attaches badges. Called once after msg.done.
//
// JS-06  isProcessing global lock — prevents duplicate submissions.
//        When user closes popup mid-processing and reopens it, the
//        submit button stays locked. Lock is only released on
//        msg.done, msg.error, ws.onerror, or unexpected ws.onclose.
//        openAiPopup() restores the "Analyzing" state if reopened
//        during an active run so the user sees live progress.
// ─────────────────────────────────────────────────────

// =====================================================
// Field → target element ID mapping
// =====================================================
const FIELD_MAP = {
  "chief_complaints":                     "chief_complaints",
  "history_of_present_illness":           "history",
  "current_symptoms":                     "history",
  "past_medical_history":                 "history",
  "hospitalization_and_surgical_history": "history",
  "allergies_and_hypersensitivities":     "history",
  "lifestyle_and_social_activity":        "history",
  "family_history":                       "history",
  "gynecological_history":                "history",
  "medication_usage_and_compliance":      "medication_usage_and_compliance",
  "physical_examination":                 "physical_examination",
  "investigations":                       "investigations",
  "diagnosis_assessment":                 "diagnosis_assessment",
  "doctor_advice_and_plan":               "doctor_advice_and_plan",
  "referral_and_redflags":                "referral_and_redflags",
  "brief_medical_history":                null,
};

const FIELD_LABELS = {
  "history_of_present_illness":           "History of Present Illness",
  "current_symptoms":                     "Current Symptoms",
  "past_medical_history":                 "Past Medical History",
  "hospitalization_and_surgical_history": "Hospitalization & Surgical History",
  "allergies_and_hypersensitivities":     "Allergies",
  "lifestyle_and_social_activity":        "Lifestyle & Activity",
  "family_history":                       "Family History",
  "gynecological_history":                "Gynaecological History",
};

const HISTORY_FIELDS = [
  "history_of_present_illness", "current_symptoms", "past_medical_history",
  "hospitalization_and_surgical_history", "allergies_and_hypersensitivities",
  "lifestyle_and_social_activity", "family_history", "gynecological_history",
];

const TEXTAREA_FIELDS = new Set(["physical_examination"]);

// JS-03
const TOTAL_FIELDS = Object.keys(FIELD_MAP).length; // 16

// JS-04 — Fields whose chips get ICD code badge enrichment.
// These are the clinically meaningful fields where ICD codes apply.
const ICD_ENRICHED_FIELDS = new Set([
  "chief_complaints",
  "current_symptoms",
  "past_medical_history",
  "diagnosis_assessment",
  "hospitalization_and_surgical_history",
  "allergies_and_hypersensitivities",
  "investigations",
  "doctor_advice_and_plan",
  "referral_and_redflags",
]);

// =====================================================
// State
// =====================================================
const aiStateEl   = document.getElementById("aiState");
const progressBar = document.getElementById("progressBar");
const aiStatusEl  = document.getElementById("aiStatus");
const submitBtn   = document.getElementById("submitBtn");

let pendingResults = {};
let historyAccum   = {};
let completedCount = 0;

// ── Active WebSocket tracker ────────────────────────────────────────────────
// Keeps a reference to the current extraction WebSocket so closeAiPopup()
// and ws.onclose know which instance they belong to. Prevents stale WS events
// from interfering with a newer submission.
let activeWs = null;

// JS-06 — Global processing lock.
// Persists across popup open/close so the user cannot resubmit
// the same note while the LLM is still working. The flag is set
// to true when submitData() fires and only cleared when the WS
// receives msg.done, msg.error, or ws.onerror.
let isProcessing = false;

// =====================================================
// JS-01 — Input sanitization
// =====================================================
function sanitizeConsultationText(text) {
  let cleaned = text;
  cleaned = cleaned.replace(/\bEmergency use of\s+[A-Z]\d+[\w.]*\b/gi, "");
  cleaned = cleaned.replace(/\b[A-Z]\d{2}\.?\d*\b/g, "");
  cleaned = cleaned.replace(/\b\d{6,}\b/g, "");
  cleaned = cleaned.replace(/ {2,}/g, " ");
  cleaned = cleaned.replace(/\n{3,}/g, "\n\n");
  return cleaned.trim();
}

// =====================================================
// Popup open / close
// =====================================================
function openAiPopup() {
  document.getElementById("aiOverlay").classList.remove("hidden");
  // JS-06 — If processing is active, show the live state so the user
  // can see the progress bar and knows a request is already running.
  if (isProcessing) {
    submitBtn.disabled = true;
    submitBtn.innerHTML = `<span class="thinking-dots">Analyzing</span>`;
  } else {
    document.getElementById("patientText").focus();
  }
}

function closeAiPopup() {
  document.getElementById("aiOverlay").classList.add("hidden");
  // Close the active extraction WebSocket if still open.
  // Don't set isProcessing=false here — the WS onclose handler does it.
  if (activeWs && activeWs.readyState === WebSocket.OPEN) {
    activeWs.close();
  }
  // JS-06 — Only reset button/status if NOT currently processing.
  // If processing is active, the popup closes but the button stays
  // locked so the user cannot resubmit.
  if (!isProcessing) {
    aiStatusEl.textContent = "";
    progressBar.style.width = "0%";
    submitBtn.disabled = false;
    submitBtn.innerHTML = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg> Summarize with AI`;
  }
}

// =====================================================
// HTML helpers
// =====================================================
function esc(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

// ── JS-04 — makeChips now accepts a fieldName so ICD_ENRICHED_FIELDS
//    chips get a data-field attribute used later by enrichAllChipsWithIcd()
function makeChips(items, aiGenerated = false, fieldName = "") {
  if (!items || !items.length) return "";
  const enrichable = fieldName && ICD_ENRICHED_FIELDS.has(fieldName);
  return items.map(item =>
    `<div class="item-chip${aiGenerated ? " ai-generated" : ""}"${enrichable ? ` data-field="${esc(fieldName)}"` : ""}>
      <span class="item-chip-dot"></span>
      <span class="item-chip-text">${esc(item)}</span>
      <span class="item-chip-remove" onclick="this.parentElement.remove()">×</span>
    </div>`
  ).join("");
}

function buildHistoryHtml(accum, aiGenerated = false) {
  const parts = HISTORY_FIELDS.map(f => {
    const val = accum[f];
    if (!val) return "";
    if (Array.isArray(val) && !val.length) return "";
    if (typeof val === "string" && !val.trim()) return "";

    const label = FIELD_LABELS[f] || f;
    let content = "";
    if (Array.isArray(val)) {
      // JS-04 — pass fieldName for ICD enrichment
      content = makeChips(val, aiGenerated, f);
    } else {
      const enrichable = ICD_ENRICHED_FIELDS.has(f);
      content = `<div class="item-chip${aiGenerated ? " ai-generated" : ""}"${enrichable ? ` data-field="${esc(f)}"` : ""}>
        <span class="item-chip-dot"></span>
        <span class="item-chip-text">${esc(val)}</span>
        <span class="item-chip-remove" onclick="this.parentElement.remove()">×</span>
      </div>`;
    }
    return `<div class="history-section">
      <div class="history-section-label">${esc(label)}</div>
      ${content}
    </div>`;
  }).filter(Boolean);

  return parts.join("") || "";
}

// =====================================================
// JS-04 — ICD Code Badge System
// =====================================================

// Simple in-memory cache: term (lowercase) → { code, name } | null
const _icdCache = new Map();

/**
 * Look up a single term against the ICD-10 autocomplete endpoint.
 * Returns { code, name } if a confident match is found, else null.
 * Uses a 2-layer heuristic:
 *   1. Exact name match (case-insensitive)
 *   2. First result if its name starts with the query term
 */
async function lookupIcdCode(term) {
  // ── Clean the chip text down to a short medical term ──────────────────────
  // Strip everything after an em dash (descriptor/qualifier)
  let cleaned = term.replace(/\s*[—–]\s*.*$/g, "");

  // Strip common medical note suffixes
  cleaned = cleaned
    .replace(/\b(described as|radiating to|occurring on|relieved by|worse (at|in|during)|for \d.*|since \d.*|per day.*|per month.*|on exertion.*|on climbing.*|at night.*|twice daily.*|once daily.*|as needed.*)\b.*/gi, "")
    .replace(/\b(diagnosed|ago|years?|months?|days?|weeks?|stage \d.*)\b.*/gi, "")
    .replace(/\b(ordered|requested|also requested|sent for)\b.*/gi, "")
    .replace(/\b(advised|recommended|instructed|given|referral|urgent|strict|low[-\s])\b.*/gi, "")
    .replace(/[^a-zA-Z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();

  // Hard limit — if still more than 4 words, it's unlikely to be a clean
  // ICD term and will just waste a backend call. Skip it.
  if (!cleaned || cleaned.length < 3 || cleaned.split(" ").length > 4) return null;

  // Cache hit
  if (_icdCache.has(cleaned)) return _icdCache.get(cleaned);

  try {
    const res = await fetch(`/autocomplete_disease?query=${encodeURIComponent(cleaned)}`);
    if (!res.ok) { _icdCache.set(cleaned, null); return null; }

    const results = await res.json();
    if (!results || !results.length) { _icdCache.set(cleaned, null); return null; }

    // Exact name match first
    const exactMatch = results.find(r => r.name.toLowerCase() === cleaned);
    if (exactMatch) {
      _icdCache.set(cleaned, { code: exactMatch.code, name: exactMatch.name });
      return { code: exactMatch.code, name: exactMatch.name };
    }

    // First result whose name starts with the first word of the cleaned term
    const firstWord = cleaned.split(" ")[0];
    const startsMatch = results.find(r => r.name.toLowerCase().startsWith(firstWord));
    if (startsMatch) {
      _icdCache.set(cleaned, { code: startsMatch.code, name: startsMatch.name });
      return { code: startsMatch.code, name: startsMatch.name };
    }

    _icdCache.set(cleaned, null);
    return null;

  } catch (e) {
    _icdCache.set(cleaned, null);
    return null;
  }
}

/**
 * Given a chip element, fetch its ICD code and attach a badge.
 * If no match → do nothing (chip stays clean).
 */
async function enrichChip(chipEl) {
  // Skip if already enriched
  if (chipEl.querySelector(".icd-badge")) return;

  const textEl = chipEl.querySelector(".item-chip-text");
  if (!textEl) return;

  const termText = textEl.textContent.trim();
  const match = await lookupIcdCode(termText);
  if (!match) return;

  // Build badge element
  const badge = document.createElement("span");
  badge.className = "icd-badge";
  badge.textContent = match.code;
  badge.title = match.name;                // native browser tooltip
  badge.setAttribute("data-icd-code", match.code);
  badge.setAttribute("data-icd-name", match.name);

  // Tooltip popup on click (more visible than title on mobile)
  badge.addEventListener("click", (e) => {
    e.stopPropagation();
    showIcdTooltip(badge, match.code, match.name);
  });

  // Insert badge before the remove button
  const removeBtn = chipEl.querySelector(".item-chip-remove");
  chipEl.insertBefore(badge, removeBtn);
}

/**
 * Show a small floating tooltip near the clicked badge.
 * Auto-dismisses after 3s or on next click anywhere.
 */
function showIcdTooltip(anchorEl, code, name) {
  // Remove any existing tooltip
  document.querySelectorAll(".icd-tooltip-popup").forEach(t => t.remove());

  const tip = document.createElement("div");
  tip.className = "icd-tooltip-popup";
  tip.innerHTML = `
    <span class="icd-tooltip-code">${esc(code)}</span>
    <span class="icd-tooltip-name">${esc(name)}</span>
  `;

  document.body.appendChild(tip);

  // Position relative to badge using fixed so it follows scroll correctly
  const rect = anchorEl.getBoundingClientRect();
  tip.style.left = `${rect.left}px`;
  tip.style.top  = `${rect.bottom + 4}px`;

  // Auto-dismiss
  const dismiss = () => tip.remove();
  setTimeout(dismiss, 3500);
  document.addEventListener("click", dismiss, { once: true });
}

/**
 * JS-05 — After all AI fields are rendered, scan every chip in
 * ICD_ENRICHED_FIELDS and enrich with ICD badges in the background.
 * Uses small batches with a tiny delay so the page stays responsive.
 */
async function enrichAllChipsWithIcd() {
  // Collect all enrichable chips across all target containers
  const chips = [];

  // Chips directly in list containers (chief_complaints, diagnosis_assessment, etc.)
  for (const fieldName of ICD_ENRICHED_FIELDS) {
    const targetId = FIELD_MAP[fieldName];
    if (!targetId || targetId === "history") continue;
    const container = document.getElementById(targetId);
    if (!container) continue;
    container.querySelectorAll(".item-chip[data-field]").forEach(c => chips.push(c));
    // Also enrich chips without data-field in these containers
    container.querySelectorAll(".item-chip:not([data-field])").forEach(c => {
      c.setAttribute("data-field", fieldName);
      chips.push(c);
    });
  }

  // Chips inside history sections (past_medical_history, current_symptoms, etc.)
  const historyContainer = document.getElementById("history");
  if (historyContainer) {
    historyContainer.querySelectorAll(".item-chip[data-field]").forEach(c => chips.push(c));
  }

  if (!chips.length) return;

  // Process in batches of 5 with 50ms gap — prevents flooding the backend
  const BATCH_SIZE = 5;
  const BATCH_DELAY_MS = 50;

  for (let i = 0; i < chips.length; i += BATCH_SIZE) {
    const batch = chips.slice(i, i + BATCH_SIZE);
    await Promise.all(batch.map(chip => enrichChip(chip)));
    if (i + BATCH_SIZE < chips.length) {
      await new Promise(r => setTimeout(r, BATCH_DELAY_MS));
    }
  }
}

// =====================================================
// Vitals auto-fill
// =====================================================
function fillVitalsFromExam(examItems) {
  if (!examItems || !examItems.length) return;

  const text = examItems.join(" ").toLowerCase();

  function setVital(placeholder, value) {
    const el = document.querySelector(`input[placeholder="${placeholder}"]`);
    if (el && value !== null && value !== undefined) {
      el.value = value;
      el.style.background = "#eff6ff";
    }
  }

  const bpMatch = text.match(/(?:bp|blood pressure)[^\d]*(\d{2,3})\s*\/\s*(\d{2,3})/);
  if (bpMatch) { setVital("SBP", bpMatch[1]); setVital("DBP", bpMatch[2]); }

  const hrMatch = text.match(/(?:heart rate|hr|pulse)[^\d]*(\d{2,3})/);
  if (hrMatch) setVital("Pulse", hrMatch[1]);

  const tempMatch = text.match(/(?:temp(?:erature)?)[^\d]*(\d{2,3}(?:\.\d)?)/);
  if (tempMatch) setVital("Temp", tempMatch[1]);

  const spo2Match = text.match(/(?:spo2|oxygen saturation|o2 sat)[^\d]*(\d{2,3})/);
  if (spo2Match) setVital("SpO2", spo2Match[1]);

  const rrMatch = text.match(/(?:rr|respiratory rate)[^\d]*(\d{1,3})/);
  if (rrMatch) setVital("RR", rrMatch[1]);

  const wtMatch = text.match(/weight[^\d]*(\d{2,3}(?:\.\d)?)/);
  if (wtMatch) setVital("Weight", wtMatch[1]);

  const htMatch = text.match(/height[^\d]*(\d{2,3}(?:\.\d)?)/);
  if (htMatch) { setVital("Height", htMatch[1]); calcBmi(); }

  const rbsMatch = text.match(/(?:rbs|random blood sugar)[^\d]*(\d{2,3})/);
  if (rbsMatch) setVital("RBS", rbsMatch[1]);

  const pefrMatch = text.match(/pefr[^\d]*(\d{2,4})/);
  if (pefrMatch) setVital("PEFR", pefrMatch[1]);
}

// =====================================================
// Render AI results into preview containers
// =====================================================
function renderPreview(field, data) {
  const targetId = FIELD_MAP[field];
  if (!targetId) return;

  if (targetId === "history") {
    historyAccum[field] = data;
    const el = document.getElementById("history");
    if (el) el.innerHTML = buildHistoryHtml(historyAccum, true) || `<span class="no-records">No records</span>`;
    return;
  }

  const el = document.getElementById(targetId);
  if (!el) return;

  if (TEXTAREA_FIELDS.has(targetId)) {
    const arr = Array.isArray(data) ? data : (data ? [String(data)] : []);
    el.value = arr.join("\n");
    fillVitalsFromExam(arr);
    return;
  }

  // JS-04 — pass field name so chips get data-field attribute
  const chips = Array.isArray(data)
    ? makeChips(data, true, field)
    : (data && typeof data === "string" ? makeChips([data], true, field) : "");
  el.innerHTML = chips || `<span class="no-records">No records</span>`;
}

// =====================================================
// Accept / Discard banner
// =====================================================
function showAcceptBanner() {
  document.querySelectorAll(".ai-banner").forEach(b => b.remove());

  const banner = document.createElement("div");
  banner.className = "ai-banner";
  banner.id = "aiBanner";
  banner.innerHTML = `
    <span>✦ AI suggestions applied — review and confirm</span>
    <div class="ai-banner-actions">
      <button class="btn-accept" onclick="acceptResults()">✓ Accept All</button>
      <button class="btn-discard" onclick="discardResults()">✕ Discard</button>
    </div>
  `;
  const wrapper = document.querySelector(".page-wrapper");
  wrapper.insertBefore(banner, wrapper.children[1]);
}

function acceptResults() {
  document.querySelectorAll(".ai-generated").forEach(el => {
    el.classList.remove("ai-generated");
  });
  document.querySelectorAll(".vital-input[style*='background']").forEach(el => {
    el.style.background = "";
  });
  document.querySelectorAll(".ai-banner").forEach(b => b.remove());
}

function discardResults() {
  // Remove all AI-generated chips
  document.querySelectorAll(".ai-generated").forEach(el => el.remove());

  // Clear all textareas (exam sections, history, etc.)
  document.querySelectorAll(".exam-textarea, textarea").forEach(ta => {
    ta.value = "";
  });

  // Clear vital inputs that were AI-populated
  document.querySelectorAll(".vital-input").forEach(el => {
    el.value = "";
    el.style.background = "";
  });

  // Reset all item-lists to "No records"
  document.querySelectorAll(".item-list").forEach(list => {
    list.innerHTML = `<span class="no-records">No records</span>`;
  });

  // Remove all dynamically added history sections
  document.querySelectorAll(".history-section").forEach(s => s.remove());

  // Remove banner + ICD tooltips
  document.querySelectorAll(".ai-banner").forEach(b => b.remove());
  document.querySelectorAll(".icd-tooltip-popup").forEach(t => t.remove());

  // Clear the AI input textarea
  const patientText = document.getElementById("patientText");
  if (patientText) patientText.value = "";

  // Reset word count, status, progress bar
  const wc = document.getElementById("wordCount");
  if (wc) wc.textContent = "0 words";
  if (aiStatusEl)  aiStatusEl.textContent = "";
  if (progressBar) progressBar.style.width = "0%";

  // Reset internal state
  pendingResults = {};
  historyAccum   = {};
  completedCount = 0;
  _icdCache.clear();

  // Reset AI state indicator
  setAiState("idle");
}

// =====================================================
// Submit
// =====================================================
async function submitData() {
  // JS-06 — Hard lock: if a request is already in flight, ignore this call.
  // This fires when the user reopens the popup and hits submit again.
  if (isProcessing) {
    aiStatusEl.textContent = "⏳ Already processing — please wait…";
    return;
  }

  const textarea = document.getElementById("patientText");
  let text = textarea.value.trim();
  if (!text) { alert("Enter consultation notes first."); return; }

  // JS-02 — Sanitize before sending
  const cleaned = sanitizeConsultationText(text);
  if (cleaned !== text) {
    textarea.value = cleaned;
    text = cleaned;
  }
  if (!text) { alert("Consultation text is empty after cleanup."); return; }

  pendingResults = {};
  historyAccum   = {};
  completedCount = 0;
  _icdCache.clear();

  // ── Targeted cleanup — clear previous AI results without touching the popup ──
  // Remove previous AI-generated chips from all section cards
  document.querySelectorAll(".ai-generated").forEach(el => el.remove());
  // Remove any stale history sections from prior runs
  document.querySelectorAll(".history-section").forEach(s => s.remove());
  // Clear the history container
  const historyEl = document.getElementById("history");
  if (historyEl) historyEl.innerHTML = `<span class="no-records">No records</span>`;
  // Remove stale "no-records" placeholders from list containers
  document.querySelectorAll(".item-list .no-records").forEach(el => el.remove());
  // Reset item-lists that may still have stale chips
  const LIST_CONTAINERS = [
    "chief_complaints", "diagnosis_assessment", "medication_usage_and_compliance",
    "investigations", "referral_consulting", "referral_and_redflags",
    "doctor_advice_and_plan",
  ];
  for (const id of LIST_CONTAINERS) {
    const el = document.getElementById(id);
    if (el && el.children.length === 0) {
      el.innerHTML = `<span class="no-records">No records</span>`;
    }
  }
  // Reset progress bar (don't touch textarea — it holds the user's input)
  progressBar.style.width = "0%";

  // JS-06 — Set processing lock BEFORE any async work
  isProcessing = true;
  submitBtn.disabled = true;
  submitBtn.innerHTML = `<span class="thinking-dots">Analyzing</span>`;
  aiStatusEl.textContent = "Connecting…";
  setAiState("thinking");

  const proto = location.protocol === "https:" ? "wss://" : "ws://";
  const ws = new WebSocket(proto + location.host + "/stream_plain_text");
  activeWs = ws;  // track so closeAiPopup can close the right instance

  ws.onopen = () => {
    ws.send(JSON.stringify({ text }));
    aiStatusEl.textContent = "Sent to AI — waiting for response…";
  };

  ws.onmessage = e => {
    // Guard: ignore messages from a stale WS after we've switched to a new one
    if (ws !== activeWs) return;

    let msg;
    try {
      msg = JSON.parse(e.data);
    } catch (_) {
      return;
    }

    if (msg.done) {
      // JS-06 — Release lock on successful completion
      isProcessing = false;
      activeWs = null;
      setAiState("done");
      progressBar.style.width = "100%";
      submitBtn.disabled = false;
      submitBtn.innerHTML = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg> Summarize with AI`;
      aiStatusEl.textContent = "Done ✓";
      showAcceptBanner();
      closeAiPopup();
      ws.close();
      enrichAllChipsWithIcd();
      return;
    }

    if (msg.error) {
      // JS-06 — Release lock on server error
      isProcessing = false;
      activeWs = null;
      aiStatusEl.textContent = "⚠ " + msg.error;
      setAiState("idle");
      submitBtn.disabled = false;
      submitBtn.innerHTML = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg> Summarize with AI`;
      return;
    }

    if (msg.ping) return;

    if (msg.queued) {
      // Show queue position in the popup status + progress bar
      const pos = msg.position || 1;
      aiStatusEl.textContent = `⏳ Queued — ${pos} request(s) ahead`;
      // Animate the progress bar to show queue activity
      progressBar.style.width = "15%";
      progressBar.style.background = "var(--warning, #d97706)";
      return;
    }

    if (msg.processing) {
      // User's turn has arrived — LLM is working
      aiStatusEl.textContent = "Extracting fields…";
      progressBar.style.width = "20%";
      progressBar.style.background = "";
      return;
    }

    // Field data from the LLM
    if (msg.field) {
      renderPreview(msg.field, msg.data);
      completedCount++;
      // Progress: 20–95% proportional to fields received
      const pct = Math.min(95, 20 + (completedCount / TOTAL_FIELDS) * 75);
      progressBar.style.width = pct + "%";
    }
  };

  ws.onerror = () => {
    // Guard: ignore errors from a stale WS
    if (ws !== activeWs) return;
    // JS-06 — Release lock on connection error
    isProcessing = false;
    activeWs = null;
    setAiState("idle");
    aiStatusEl.textContent = "Connection error. Please retry.";
    submitBtn.disabled = false;
    submitBtn.innerHTML = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg> Summarize with AI`;
  };

  ws.onclose = (_event) => {
    // Guard: only handle close for the currently active WS.
    // Prevents stale close events from a previous connection
    // clearing state for the current one.
    if (ws !== activeWs) return;
    // JS-06 — Safety net: if WS closes unexpectedly without done/error,
    // release the lock so the user is never permanently stuck.
    isProcessing = false;
    activeWs = null;
    setAiState("idle");
    aiStatusEl.textContent = "Connection closed unexpectedly. Please retry.";
    submitBtn.disabled = false;
    submitBtn.innerHTML = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg> Summarize with AI`;
  };
}

function setAiState(state) {
  const icons = {
    idle:     `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><path d="M12 8v4l3 3"/></svg>`,
    thinking: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg>`,
    done:     `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"/></svg>`,
  };
  const labels = { idle: "Idle", thinking: "Processing…", done: "Completed" };
  aiStateEl.className = `ai-state-${state}`;
  aiStateEl.innerHTML = `${icons[state]} ${labels[state]}`;
}

// =====================================================
// BMI auto-calc
// =====================================================
function calcBmi() {
  const h = parseFloat(document.querySelector('[placeholder="Height"]')?.value);
  const w = parseFloat(document.querySelector('[placeholder="Weight"]')?.value);
  const bmiEl = document.querySelector('.bmi-auto');
  if (h > 0 && w > 0 && bmiEl) {
    bmiEl.value = (w / ((h / 100) ** 2)).toFixed(1);
  }
}
document.querySelectorAll('[placeholder="Height"], [placeholder="Weight"]')
  .forEach(el => el.addEventListener("input", calcBmi));

// =====================================================
// Manual add item
// =====================================================
function addItem(listId) {
  const text = prompt("Add item:");
  if (!text?.trim()) return;
  const list = document.getElementById(listId);
  if (!list) return;
  list.querySelector(".no-records")?.remove();
  const chip = document.createElement("div");
  chip.className = "item-chip";
  chip.innerHTML = `
    <span class="item-chip-dot"></span>
    <span class="item-chip-text">${esc(text.trim())}</span>
    <span class="item-chip-remove" onclick="this.parentElement.remove()">×</span>
  `;
  list.appendChild(chip);
  // JS-04 — also enrich manually added chips
  enrichChip(chip);
}

// =====================================================
// Disease autocomplete (200ms debounce)
// =====================================================
let selectedDiseases = [];
let acTimer = null;

function getCaretCoordinates(textarea) {
  const div = document.createElement("div");
  const s = window.getComputedStyle(textarea);
  Object.assign(div.style, {
    position:"absolute", visibility:"hidden", whiteSpace:"pre-wrap",
    wordWrap:"break-word", font:s.font, padding:s.padding,
    border:s.border, width:textarea.offsetWidth+"px", lineHeight:s.lineHeight
  });
  div.textContent = textarea.value.substring(0, textarea.selectionStart);
  const span = document.createElement("span");
  span.textContent = "|";
  div.appendChild(span);
  textarea.parentNode.appendChild(div);
  const r = { top: span.offsetTop, left: span.offsetLeft };
  textarea.parentNode.removeChild(div);
  return r;
}

async function handleTyping() {
  clearTimeout(acTimer);
  acTimer = setTimeout(async () => {
    const textarea = document.getElementById("patientText");
    const suggestionBox = document.getElementById("suggestions");
    if (!textarea || !suggestionBox) return;
    const words = textarea.value.split(" ");
    const lastWord = words[words.length - 1];
    if (lastWord.length < 2) { suggestionBox.style.display = "none"; return; }
    try {
      const res = await fetch(`/autocomplete_disease?query=${encodeURIComponent(lastWord)}`);
      if (!res.ok) { suggestionBox.style.display = "none"; return; }
      const data = await res.json();
      if (!data.length) { suggestionBox.style.display = "none"; return; }
      suggestionBox.innerHTML = "";
      data.forEach(item => {
        const div = document.createElement("div");
        div.className = "suggestion-item";
        div.textContent = `${item.name} (${item.code})`;
        div.onclick = async () => {
          // Insert disease NAME only — no ICD code in textarea text
          words[words.length - 1] = item.name;
          textarea.value = words.join(" ");
          suggestionBox.style.display = "none";
          const sr = await fetch(`/get_snomed?term=${encodeURIComponent(item.name)}`);
          const sd = await sr.json();
          selectedDiseases.push({
            icd_code: item.code,
            icd_name: item.name,
            snomed_code: sd.code,
            snomed_display: sd.display,
          });
        };
        suggestionBox.appendChild(div);
      });
      const c = getCaretCoordinates(textarea);
      suggestionBox.style.left = (c.left - textarea.scrollLeft) + "px";
      suggestionBox.style.top  = (c.top + 18 - textarea.scrollTop) + "px";
      suggestionBox.style.display = "block";
    } catch(err) { console.error("Autocomplete error:", err); }
  }, 200);
}

document.addEventListener("click", e => {
  const sb = document.getElementById("suggestions");
  if (sb && !sb.contains(e.target) && e.target.id !== "patientText") {
    sb.style.display = "none";
  }
});

document.getElementById("aiOverlay")?.addEventListener("click", e => {
  if (e.target === document.getElementById("aiOverlay")) closeAiPopup();
});

// =====================================================
// Provider / Model Selector  (searchable dropdown)
// =====================================================
let _activeProvider = "ollama";
let _activeModel    = "";
let _allModels      = { ollama: [], openai: [] };  // full fetched lists

// ── Tag labels shown in the model list ─────────────────────
const MODEL_TAGS = {
  "claude-sonnet-4-6":              "Anthropic",
  "claude-opus-4-6":                "Anthropic",
  "claude-haiku-4-5-20251001":      "Anthropic",
  "claude-sonnet-4-5-20250929":     "Anthropic",
  "claude-opus-4-5-20251101":       "Anthropic",
  "claude-sonnet-4-20250514":       "Anthropic",
  "claude-opus-4-20250514":         "Anthropic",
  "claude-sonnet-4-5":              "Anthropic",
  "claude-opus-4-5":                "Anthropic",
  "claude-haiku-4-5":               "Anthropic",
  "gpt-4o":                         "OpenAI",
  "gpt-4o-mini":                    "OpenAI",
  "gpt-4-turbo":                    "OpenAI",
  "gpt-4":                          "OpenAI",
  "gpt-3.5-turbo":                  "OpenAI",
  "llama-3.3-70b-versatile":        "Groq",
  "llama-3.1-70b-versatile":        "Groq",
  "llama-3.1-8b-instant":           "Groq",
  "mixtral-8x7b-32768":             "Groq",
  "gemma2-9b-it":                   "Groq",
  "mistral-large-latest":           "Mistral",
  "mistral-medium-latest":          "Mistral",
  "mistral-small-latest":           "Mistral",
};
function _modelTag(name) {
  if (MODEL_TAGS[name]) return MODEL_TAGS[name];
  if (name.startsWith("claude-"))   return "Anthropic";
  if (name.startsWith("gpt-"))      return "OpenAI";
  if (name.startsWith("meta-llama")) return "Together";
  if (name.startsWith("google/"))   return "Together";
  return "";
}

async function loadProviderState() {
  try {
    const res = await fetch("/models");
    if (!res.ok) throw new Error("fetch failed");
    const data = await res.json();
    _allModels      = { ollama: data.ollama || [], openai: data.openai || [] };
    _activeProvider = data.active_provider || "ollama";
    _activeModel    = data.active_model    || "";
    _syncProviderTabs(_activeProvider);
    _renderModelList(_activeProvider, _activeModel, "");
    _setProviderDot(true);
  } catch (err) {
    console.warn("Could not load provider state:", err);
    document.getElementById("modelTriggerLabel").textContent = "Unavailable";
    _setProviderDot(false);
  }
}

function _syncProviderTabs(provider) {
  document.getElementById("tabOllama").classList.toggle("active", provider === "ollama");
  document.getElementById("tabOpenai").classList.toggle("active", provider === "openai");
}

function _renderModelList(provider, activeModel, query) {
  const list   = _allModels[provider] || [];
  const ul     = document.getElementById("modelList");
  const q      = query.toLowerCase();
  const filtered = list.filter(m => !q || m.toLowerCase().includes(q));

  ul.innerHTML = "";
  if (!filtered.length) {
    ul.innerHTML = `<li class="model-list-empty">${query ? "No matches" : provider === "ollama" ? "No local models found" : "No models"}</li>`;
    return;
  }

  filtered.forEach(name => {
    const li   = document.createElement("li");
    const tag  = _modelTag(name);
    li.innerHTML = `<span>${esc(name)}</span>${tag ? `<span class="model-tag">${esc(tag)}</span>` : ""}`;
    if (name === activeModel) li.classList.add("selected");
    li.onclick = () => _selectModel(name);
    ul.appendChild(li);
  });

  // Update trigger label
  document.getElementById("modelTriggerLabel").textContent = activeModel || (list[0] || "Pick model");
}

function filterModels(query) {
  _renderModelList(_activeProvider, _activeModel, query);
}

function toggleModelPicker(e) {
  e.stopPropagation();
  const dd = document.getElementById("modelDropdown");
  const open = !dd.classList.contains("hidden");
  if (open) {
    _closeModelPicker();
  } else {
    dd.classList.remove("hidden");
    document.getElementById("modelSearch").value = "";
    _renderModelList(_activeProvider, _activeModel, "");
    setTimeout(() => document.getElementById("modelSearch").focus(), 60);
  }
}

function _closeModelPicker() {
  document.getElementById("modelDropdown").classList.add("hidden");
}

// Close when clicking outside
document.addEventListener("click", e => {
  if (!document.getElementById("modelPicker")?.contains(e.target)) _closeModelPicker();
});

async function _selectModel(model) {
  _closeModelPicker();
  if (model === _activeModel) return;
  try {
    await _postProvider(_activeProvider, model);
    _activeModel = model;
    _renderModelList(_activeProvider, _activeModel, "");
    _setProviderDot(true);
  } catch (err) {
    console.error("Model change failed:", err);
    _setProviderDot(false);
  }
}

function _setProviderDot(ok) {
  const dot = document.getElementById("providerStatus");
  dot.className = "provider-status-dot " + (ok === true ? "provider-ok" : ok === false ? "provider-err" : "provider-warn");
}

async function switchProviderTab(provider) {
  if (provider === _activeProvider) return;
  _syncProviderTabs(provider);

  // Refresh model list from server
  try {
    const res  = await fetch("/models");
    const data = await res.json();
    _allModels  = { ollama: data.ollama || [], openai: data.openai || [] };
    const list  = _allModels[provider] || [];
    const model = list[0] || "";
    _renderModelList(provider, model, "");
    await _postProvider(provider, model);
    _activeProvider = provider;
    _activeModel    = model;
    _setProviderDot(true);
  } catch (err) {
    console.error("Provider switch failed:", err);
    _setProviderDot(false);
    _syncProviderTabs(_activeProvider);  // revert
  }
}

async function _postProvider(provider, model) {
  const res = await fetch("/provider", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ provider, model }),
  });
  if (!res.ok) throw new Error(`POST /provider → ${res.status}`);
}

// Load on page start
loadProviderState();