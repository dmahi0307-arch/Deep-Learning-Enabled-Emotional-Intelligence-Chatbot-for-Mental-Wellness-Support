const EMOTION_COLORS = {
  Happy: "#16a34a",
  Sad: "#2563eb",
  Angry: "#dc2626",
  Anxiety: "#d97706",
  Fear: "#7c3aed",
  Stress: "#ea580c",
  Neutral: "#64748b",
};

const PULSE_AFFIRMATIONS = {
  Happy: "Pause for 10 seconds to savor what brought this bright feeling forward.",
  Neutral: "Steadiness is valuable — thank you for checking in with calm awareness.",
  Stress: "You do not have to finish everything at once. Choose just one small 5-minute step.",
  Anxiety: "You are safe in this present minute. Try one slow 4-7-8 breath out.",
  Sad: "Heavy feelings are temporary weather, not who you are. Be gentle with yourself today.",
  Angry: "Anger signals a boundary that matters. Give yourself a calm 90-second reset.",
  Fear: "Courage starts with one steady breath. Anchor both feet gently onto the floor.",
};

const TOKEN_STORAGE_KEY = "solace_auth_token";
const THEME_STORAGE_KEY = "solace_theme";

const state = {
  token: localStorage.getItem(TOKEN_STORAGE_KEY) || "",
  user: null,
  profile: null,
  activeConversationId: null,
  wellnessCatalog: null,
  breathingTimer: null,
  inputMode: "text",
  soundCtx: null,
  soundPlaying: false,
  selectedAvatarColor: "#1A3C34",
  ttsEnabled: false,
  voiceSession: null,
  isSending: false,
};

const el = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function applyTheme(theme) {
  const chosen = ["sanctuary", "midnight", "lavender"].includes(theme) ? theme : "sanctuary";
  document.documentElement.setAttribute("data-theme", chosen);
  localStorage.setItem(THEME_STORAGE_KEY, chosen);
  document.querySelectorAll(".theme-card").forEach((card) => {
    card.classList.toggle("active", card.dataset.themeChoice === chosen);
  });
  document.querySelectorAll("#topbarThemePills .mini-theme-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.themeChoice === chosen);
  });
}

async function api(path, options = {}) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (state.token) {
    headers.Authorization = `Bearer ${state.token}`;
  }
  const res = await fetch(path, { ...options, headers });
  if (res.status === 401 && !path.startsWith("/api/auth/login") && !path.startsWith("/api/auth/register")) {
    clearSession();
    throw new Error("Session expired. Please sign in again.");
  }
  if (!res.ok) {
    let message = `HTTP ${res.status}`;
    try {
      const errJson = await res.json();
      message = errJson.detail || message;
    } catch {
      const txt = await res.text();
      if (txt) message = txt;
    }
    throw new Error(message);
  }
  return res.json();
}

function showAuthError(msg) {
  const box = el("authErrorBanner");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = msg;
  box.classList.remove("hidden");
}

function clearSession() {
  state.token = "";
  state.user = null;
  state.profile = null;
  state.activeConversationId = null;
  localStorage.removeItem(TOKEN_STORAGE_KEY);
  el("appShell").classList.add("hidden");
  el("authGate").classList.remove("hidden");
  stopSoundscape();
  stopBreathing();
}

async function enterAuthenticatedApp(authPayload) {
  state.token = authPayload.token;
  state.user = authPayload.user;
  state.profile = authPayload.profile;
  localStorage.setItem(TOKEN_STORAGE_KEY, state.token);

  showAuthError("");
  el("authGate").classList.add("hidden");
  el("appShell").classList.remove("hidden");

  syncProfileUi();
  renderWelcomeMessage();
  await Promise.all([
    loadHealth(),
    loadConversations(),
    loadWellnessCatalog(),
    loadHomeSanctuary(),
  ]);
  switchView("homeView");
}

function syncProfileUi() {
  const profile = state.profile || {};
  const user = state.user || {};
  const name = profile.display_name || user.display_name || "Friend";
  const initial = name.charAt(0).toUpperCase();
  const color = profile.avatar_color || user.avatar_color || "#1A3C34";
  const theme = profile.theme || "sanctuary";
  const toneLabels = {
    empathetic: "Empathetic",
    cbt_coach: "CBT Coach",
    actionable: "Actionable",
    mindful: "Mindful",
  };

  applyTheme(theme);

  el("profileNameDisplay").textContent = name;
  el("profileAvatar").textContent = initial;
  el("profileAvatar").style.background = color;
  el("profileToneDisplay").textContent = `@${user.username || "user"} · ${toneLabels[profile.preferred_tone] || "Empathetic"}`;

  // Settings view fields
  state.selectedAvatarColor = color;
  el("accountUsernameBadge").textContent = `@${user.username || "user"} · ${user.email || ""}`;
  el("settingsAvatarPreview").textContent = initial;
  el("settingsAvatarPreview").style.background = color;
  el("setDisplayName").value = name;
  el("setBio").value = profile.bio || "";
  el("setGoal").value = profile.wellness_goal || "";
  el("setTone").value = profile.preferred_tone || "empathetic";
  el("setEmergName").value = profile.emergency_contact_name || "";
  el("setEmergPhone").value = profile.emergency_contact_phone || "";
  el("setShowTelemetry").checked = profile.show_nlp_telemetry !== false;

  document.querySelectorAll("#avatarColorPicker .swatch").forEach((sw) => {
    sw.classList.toggle("active", sw.dataset.color === color);
  });

  // Personal emergency contact card inside Wellness Toolkit
  const emergBanner = el("personalEmergencyBanner");
  if (profile.emergency_contact_name || profile.emergency_contact_phone) {
    emergBanner.innerHTML = `<strong>Your Trusted Emergency Contact:</strong> ${escapeHtml(profile.emergency_contact_name || "Trusted Contact")} — ${escapeHtml(profile.emergency_contact_phone || "No phone saved")}`;
    emergBanner.classList.remove("hidden");
  } else {
    emergBanner.classList.add("hidden");
  }
}

function switchView(viewId) {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewId);
  });
  document.querySelectorAll(".view").forEach((sec) => {
    sec.classList.toggle("active", sec.id === viewId);
  });

  const titles = {
    homeView: "Daily Sanctuary",
    chatView: "AI Emotional Companion",
    journalView: "CBT Thought Journal",
    wellnessView: "Breath & Calm Soundscape",
    analyticsView: "Mood Trends & Analytics",
    modelView: "Deep Learning Engine & Metrics",
    settingsView: "Profile, Theme & Account Settings",
  };
  el("activeViewTitle").textContent = titles[viewId] || "Solace";

  if (viewId === "homeView") loadHomeSanctuary();
  if (viewId === "chatView") setTimeout(() => el("messageInput")?.focus(), 40);
  if (viewId === "journalView") loadJournalEntries();
  if (viewId === "analyticsView") loadAnalytics();
  if (viewId === "modelView") loadModelInfo();
}

async function loadHealth() {
  try {
    const data = await api("/api/health");
    el("modelStatusSubtitle").textContent = `Solace DL Engine: ${data.emotion_backend} · 7 Affective States`;
  } catch {
    el("modelStatusSubtitle").textContent = "Backend unreachable — start FastAPI server.";
  }
}

async function loadHomeSanctuary() {
  const hour = new Date().getHours();
  const part = hour < 12 ? "morning" : hour < 17 ? "afternoon" : "evening";
  const name = state.profile?.display_name || state.user?.display_name || "Friend";
  el("homeGreeting").textContent = `Good ${part}, ${name}.`;
  el("homeGoalQuote").textContent =
    state.profile?.wellness_goal || "Take one calm breath and check in with how you feel today.";

  const [overview, habitsData] = await Promise.all([
    api("/api/analytics/overview"),
    api("/api/habits"),
  ]);
  const s = overview.summary || {};
  el("homeStreakValue").textContent = String(s.streak_days || 0);
  el("homeCheckins").textContent = String(s.total_checkins || 0);
  el("homeDominant").textContent = s.dominant_emotion || "Neutral";
  el("homeJournals").textContent = String(s.journal_count || 0);
  el("homeConvs").textContent = String(s.total_conversations || 0);

  renderHabits(habitsData.habits || []);
}

function renderHabits(habits) {
  const doneCount = habits.filter((h) => h.completed).length;
  el("habitProgressBadge").textContent = `${doneCount} / ${habits.length}`;
  const fill = el("habitProgressFill");
  if (fill) {
    const pct = habits.length ? Math.round((doneCount / habits.length) * 100) : 0;
    fill.style.width = `${pct}%`;
  }
  el("habitsChecklist").innerHTML = habits
    .map(
      (h) => `
      <label class="habit-item ${h.completed ? "done" : ""}">
        <input type="checkbox" data-habit-key="${escapeHtml(h.key)}" ${h.completed ? "checked" : ""} />
        <span>${escapeHtml(h.label)}</span>
      </label>`
    )
    .join("");

  el("habitsChecklist")
    .querySelectorAll("input[type='checkbox']")
    .forEach((box) => {
      box.addEventListener("change", async () => {
        const res = await api("/api/habits", {
          method: "POST",
          body: JSON.stringify({
            habit_key: box.dataset.habitKey,
            completed: box.checked,
          }),
        });
        renderHabits(res.habits || []);
      });
    });
}

async function loadConversations() {
  const data = await api("/api/conversations");
  const list = data.conversations || [];
  el("historyCount").textContent = String(list.length);
  const container = el("conversationList");
  container.innerHTML = "";

  if (!list.length) {
    container.innerHTML = '<p class="muted">No saved chats yet.</p>';
    return;
  }

  list.forEach((conv) => {
    const item = document.createElement("div");
    item.className = `conv-item ${conv.id === state.activeConversationId ? "active" : ""}`;
    const dotColor = EMOTION_COLORS[conv.last_emotion] || "#64748b";
    item.innerHTML = `
      <span style="width:9px;height:9px;border-radius:50%;background:${dotColor};flex-shrink:0;"></span>
      <span class="conv-title">${escapeHtml(conv.title)}</span>
      <button class="conv-del" title="Delete chat" aria-label="Delete chat">✕</button>
    `;
    item.querySelector(".conv-title").addEventListener("click", () => openConversation(conv.id));
    item.querySelector(".conv-del").addEventListener("click", async (e) => {
      e.stopPropagation();
      await api(`/api/conversations/${conv.id}`, { method: "DELETE" });
      if (state.activeConversationId === conv.id) {
        state.activeConversationId = null;
        renderWelcomeMessage();
      }
      await loadConversations();
    });
    container.appendChild(item);
  });
}

async function openConversation(conversationId) {
  state.activeConversationId = conversationId;
  const data = await api(`/api/conversations/${conversationId}`);
  const messagesEl = el("chatMessages");
  messagesEl.innerHTML = "";
  (data.messages || []).forEach((m) => appendMessageNode(m));
  messagesEl.scrollTop = messagesEl.scrollHeight;
  switchView("chatView");
  await loadConversations();
}

function renderWelcomeMessage() {
  el("crisisBanner").classList.add("hidden");
  const name = state.profile?.display_name || "Friend";
  el("chatMessages").innerHTML = `
    <div class="msg-row assistant">
      <div class="msg-bubble assistant-welcome">Hello ${escapeHtml(name)}. I am Solace, your emotional intelligence sanctuary companion. Take a slow breath and share whatever is on your mind — I will listen carefully, adapt to your emotional tone, and suggest calm grounding tools when helpful.</div>
    </div>
  `;
}

function appendMessageNode(msg, extras = {}) {
  const row = document.createElement("div");
  row.className = `msg-row ${msg.role}`;

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.textContent = msg.text;
  row.appendChild(bubble);

  if (msg.role === "assistant" && msg.emotion) {
    const showTelemetry = state.profile?.show_nlp_telemetry !== false;
    const emoColor = EMOTION_COLORS[msg.emotion] || "#1A3C34";
    const confPct = Math.round((msg.emotion_confidence || 0) * 100);
    const sent = msg.sentiment || "Neutral";
    const polarity = Number(msg.polarity_score ?? 0);
    const markerPct = Math.max(4, Math.min(96, ((polarity + 1) / 2) * 100));

    if (showTelemetry) {
      const strip = document.createElement("div");
      strip.className = "telemetry-strip";
      strip.innerHTML = `
        <span class="badge" style="border-color:${emoColor};color:${emoColor};">Emotion: ${escapeHtml(msg.emotion)} (${confPct}%)</span>
        <span class="badge">Sentiment: ${escapeHtml(sent)}</span>
        ${msg.intent ? `<span class="badge">Intent: ${escapeHtml(msg.intent.replace(/_/g, " "))}</span>` : ""}
      `;
      row.appendChild(strip);

      const meter = document.createElement("div");
      meter.className = "sentiment-meter";
      meter.innerHTML = `
        <div class="sentiment-labels"><span>Negative</span><span>Neutral (${polarity.toFixed(2)})</span><span>Positive</span></div>
        <div class="sentiment-track"><span class="sentiment-dot" style="left:${markerPct.toFixed(1)}%;"></span></div>
      `;
      row.appendChild(meter);

      const emotionScores = msg.emotion_scores || extras.emotion?.scores;
      const nlpInfo = extras.nlp;
      const embInfo = extras.embedding;
      if (emotionScores || nlpInfo || embInfo) {
        const drawer = document.createElement("details");
        drawer.className = "pipeline-drawer";
        const scoreBars = emotionScores
          ? Object.entries(emotionScores)
              .sort((a, b) => b[1] - a[1])
              .map(([lbl, val]) => {
                const p = Math.round(val * 100);
                const c = EMOTION_COLORS[lbl] || "#1A3C34";
                return `<div class="bar-row"><span>${escapeHtml(lbl)}</span><div class="bar-track"><div class="bar-fill" style="width:${p}%;background:${c};"></div></div><span>${p}%</span></div>`;
              })
              .join("")
          : "";
        drawer.innerHTML = `
          <summary>Inspect NLP, Embeddings &amp; 7-Class Deep Learning Scores</summary>
          <div class="pipeline-grid">
            ${msg.model_used ? `<div><strong>Model Pipeline:</strong> ${escapeHtml(msg.model_used)}</div>` : ""}
            ${nlpInfo ? `<div><strong>Cleaned Text:</strong> ${escapeHtml(nlpInfo.cleaned_text)} · <strong>Tokens:</strong> ${nlpInfo.tokens.length} (${nlpInfo.negation_count} negations)</div>` : ""}
            ${embInfo ? `<div><strong>Sentence Embedding:</strong> ${embInfo.dimension}-D (${escapeHtml(embInfo.backend)})${embInfo.context_similarity !== null ? ` · <strong>Context Cosine Sim:</strong> ${embInfo.context_similarity}` : ""}</div>` : ""}
            ${scoreBars}
          </div>
        `;
        row.appendChild(drawer);
      }
    }

    if (msg.wellness) {
      const wCard = document.createElement("div");
      wCard.className = "wellness-inline";
      const firstTip = (msg.wellness.tips || [])[0];
      const ex = msg.wellness.breathing_exercise;
      wCard.innerHTML = `
        <div><strong>Affirmation:</strong> "${escapeHtml(msg.wellness.affirmation)}"</div>
        ${firstTip ? `<div style="margin-top:4px;"><strong>${escapeHtml(firstTip.title)}:</strong> ${escapeHtml(firstTip.detail)}</div>` : ""}
        ${ex ? `<div style="margin-top:8px;"><button class="btn-secondary btn-sm launch-breathing-btn">Launch ${escapeHtml(ex.name)}</button></div>` : ""}
      `;
      const btn = wCard.querySelector(".launch-breathing-btn");
      if (btn && ex) {
        btn.addEventListener("click", () => {
          switchView("wellnessView");
          el("breathingSelect").value = ex.id;
          updateBreathingDetails();
        });
      }
      row.appendChild(wCard);
    }

    const fbBar = document.createElement("div");
    fbBar.className = "feedback-bar";
    fbBar.innerHTML = `
      <span>Feedback:</span>
      <button class="fb-btn" data-rating="1">👍 Helpful</button>
      <button class="fb-btn" data-rating="-1">👎 Needs work</button>
      <select class="fb-correct hidden" aria-label="Correct emotion label">
        <option value="">Correct emotion...</option>
        ${Object.keys(EMOTION_COLORS).map((e) => `<option value="${e}">${e}</option>`).join("")}
      </select>
      <span class="fb-status"></span>
    `;

    const selectEl = fbBar.querySelector(".fb-correct");
    const statusEl = fbBar.querySelector(".fb-status");
    fbBar.querySelectorAll(".fb-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const rating = Number(btn.dataset.rating);
        fbBar.querySelectorAll(".fb-btn").forEach((b) => b.classList.remove("selected"));
        btn.classList.add("selected");
        if (rating === -1) selectEl.classList.remove("hidden");
        await api("/api/feedback", {
          method: "POST",
          body: JSON.stringify({
            message_id: msg.id,
            conversation_id: msg.conversation_id,
            rating,
            corrected_emotion: selectEl.value || null,
          }),
        });
        statusEl.textContent = "Saved to feedback loop";
      });
    });
    selectEl.addEventListener("change", async () => {
      if (!selectEl.value) return;
      await api("/api/feedback", {
        method: "POST",
        body: JSON.stringify({
          message_id: msg.id,
          conversation_id: msg.conversation_id,
          rating: -1,
          corrected_emotion: selectEl.value,
        }),
      });
      statusEl.textContent = `Corrected to ${selectEl.value}`;
    });
    row.appendChild(fbBar);
  }

  el("chatMessages").appendChild(row);
}

function updateCrisisBanner(risk) {
  const banner = el("crisisBanner");
  if (!risk || !risk.triggered) {
    banner.classList.add("hidden");
    return;
  }
  el("crisisAdvisoryText").textContent = risk.advisory;
  const helplinesHtml = (risk.helplines || [])
    .map((h) => `<span class="helpline-chip">${escapeHtml(h.region)}: ${escapeHtml(h.contact)}</span>`)
    .join("");
  const personalContact =
    state.profile?.emergency_contact_name || state.profile?.emergency_contact_phone
      ? `<span class="helpline-chip">Personal Contact (${escapeHtml(state.profile.emergency_contact_name || "Trusted")}): ${escapeHtml(state.profile.emergency_contact_phone || "")}</span>`
      : "";
  el("crisisHelplineList").innerHTML = personalContact + helplinesHtml;
  banner.classList.remove("hidden");
}

async function sendMessage(text) {
  const trimmed = String(text ?? "").trim();
  if (!trimmed || state.isSending) return;

  state.isSending = true;
  const sendBtn = el("sendBtn");
  const input = el("messageInput");
  const prevBtnText = sendBtn.textContent;
  sendBtn.disabled = true;
  sendBtn.textContent = "Sending...";
  input.value = "";
  input.style.height = "auto";

  try {
    const res = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify({
        message: trimmed,
        conversation_id: state.activeConversationId,
        input_mode: state.inputMode,
      }),
    });
    state.inputMode = "text";

    if (!state.activeConversationId) {
      state.activeConversationId = res.conversation.id;
      el("chatMessages").innerHTML = "";
    }

    appendMessageNode(res.user_message);
    appendMessageNode(res.assistant_message, {
      nlp: res.nlp,
      embedding: res.embedding,
      emotion: res.emotion,
    });
    updateCrisisBanner(res.risk);
    el("chatMessages").scrollTop = el("chatMessages").scrollHeight;
    speakTextIfEnabled(res.assistant_message.text);
    await loadConversations();
  } catch (err) {
    if (!input.value.trim()) input.value = trimmed;
    setVoiceStatus(`Could not send message: ${err.message}`, {
      isError: true,
      hideAfterMs: 6000,
    });
  } finally {
    state.isSending = false;
    sendBtn.disabled = false;
    sendBtn.textContent = prevBtnText;
    if (el("chatView").classList.contains("active")) {
      input.focus();
    }
  }
}

async function submitChatFromUi() {
  if (state.isSending) return;
  if (state.voiceSession) {
    await stopVoiceCapture({ autoSend: true });
    return;
  }
  await sendMessage(el("messageInput").value);
}

/* ---- Guided CBT Journal ---- */
async function loadJournalEntries() {
  const data = await api("/api/journal");
  const entries = data.entries || [];
  el("journalCountBadge").textContent = `${entries.length} ${entries.length === 1 ? "entry" : "entries"}`;
  const listEl = el("journalEntriesList");
  if (!entries.length) {
    listEl.innerHTML = '<p class="muted">No reflections saved yet. Complete your first CBT reframe on the left.</p>';
    return;
  }
  listEl.innerHTML = "";
  entries.forEach((entry) => {
    const card = document.createElement("div");
    card.className = "journal-card";
    const color = EMOTION_COLORS[entry.emotion] || "#1A3C34";
    card.innerHTML = `
      <div class="journal-card-head">
        <span class="badge" style="border-color:${color};color:${color};">${escapeHtml(entry.emotion)} · ${escapeHtml(entry.sentiment)}</span>
        <button type="button" class="btn-ghost btn-sm del-journal-btn">Delete</button>
      </div>
      <div><strong>Situation:</strong> ${escapeHtml(entry.situation)}</div>
      <div class="muted"><strong>Thought:</strong> ${escapeHtml(entry.automatic_thought)}</div>
      <div><strong>Balanced Reframe:</strong> ${escapeHtml(entry.reframed_thought)}</div>
    `;
    card.querySelector(".del-journal-btn").addEventListener("click", async () => {
      await api(`/api/journal/${entry.id}`, { method: "DELETE" });
      await loadJournalEntries();
    });
    listEl.appendChild(card);
  });
}

/* ---- Analytics & Charts ---- */
function renderMoodTrendSvg(trends) {
  const container = el("moodTrendChart");
  if (!trends.length) {
    container.innerHTML = '<p class="muted">No mood logs recorded yet. Log your mood or send a message to view trends.</p>';
    return;
  }

  const width = 760;
  const height = 210;
  const padX = 36;
  const padY = 24;
  const plotW = width - padX * 2;
  const plotH = height - padY * 2;

  const toX = (idx) => (trends.length === 1 ? padX + plotW / 2 : padX + (idx / (trends.length - 1)) * plotW);
  const toY = (pol) => padY + ((1 - pol) / 2) * plotH;
  const zeroY = toY(0);

  const points = trends.map((t, idx) => `${toX(idx).toFixed(1)},${toY(t.polarity_score).toFixed(1)}`).join(" ");
  const dots = trends
    .map((t, idx) => {
      const cx = toX(idx).toFixed(1);
      const cy = toY(t.polarity_score).toFixed(1);
      const color = EMOTION_COLORS[t.emotion] || "#1A3C34";
      return `<circle cx="${cx}" cy="${cy}" r="5" fill="${color}" stroke="#fff" stroke-width="1.5">
        <title>${escapeHtml(t.emotion)} (${t.sentiment}, polarity ${t.polarity_score})</title>
      </circle>`;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" width="100%" height="210" role="img" aria-label="Mood Polarity Trend Chart">
      <line x1="${padX}" y1="${zeroY}" x2="${width - padX}" y2="${zeroY}" stroke="currentColor" stroke-opacity="0.22" stroke-dasharray="4 4" />
      <text x="6" y="${padY + 4}" font-size="11" fill="currentColor" opacity="0.6">+1</text>
      <text x="10" y="${zeroY + 4}" font-size="11" fill="currentColor" opacity="0.6">0</text>
      <text x="8" y="${height - padY}" font-size="11" fill="currentColor" opacity="0.6">-1</text>
      <polyline fill="none" stroke="var(--primary)" stroke-width="2.6" points="${points}" />
      ${dots}
    </svg>
  `;
}

function renderEmotionDonutSvg(distribution) {
  const wrap = el("emotionDonutWrap");
  const total = (distribution || []).reduce((acc, item) => acc + item.count, 0);
  if (!total) {
    wrap.innerHTML = '<p class="muted">No emotion samples logged yet.</p>';
    return;
  }
  const r = 48;
  const cx = 64;
  const cy = 64;
  const circ = 2 * Math.PI * r;
  let offset = 0;
  const slices = distribution
    .filter((d) => d.count > 0)
    .map((d) => {
      const frac = d.count / total;
      const len = frac * circ;
      const color = EMOTION_COLORS[d.emotion] || "#1A3C34";
      const seg = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="transparent" stroke="${color}" stroke-width="20" stroke-dasharray="${len.toFixed(2)} ${(circ - len).toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 ${cx} ${cy})"><title>${escapeHtml(d.emotion)}: ${d.count} (${Math.round(frac * 100)}%)</title></circle>`;
      offset += len;
      return seg;
    })
    .join("");
  wrap.innerHTML = `
    <svg width="136" height="136" viewBox="0 0 128 128" role="img" aria-label="Emotion Distribution Donut Chart">
      ${slices}
      <text x="${cx}" y="${cy + 4}" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">${total} logs</text>
    </svg>
  `;
}

function renderWellnessInsightsChart(distribution) {
  const wrap = el("wellnessChartWrap");
  const items = (distribution || []).slice(0, 7);
  const maxVal = Math.max(1, ...items.map((i) => i.count));
  const w = 320;
  const h = 110;
  const barW = 30;
  const gap = 14;
  const bars = items
    .map((item, idx) => {
      const bh = Math.max(4, Math.round((item.count / maxVal) * 68));
      const x = 14 + idx * (barW + gap);
      const y = 80 - bh;
      const color = EMOTION_COLORS[item.emotion] || "#1A3C34";
      return `
        <rect x="${x}" y="${y}" width="${barW}" height="${bh}" rx="4" fill="${color}">
          <title>${escapeHtml(item.emotion)}: ${item.count}</title>
        </rect>
        <text x="${x + barW / 2}" y="96" text-anchor="middle" font-size="9" fill="currentColor" opacity="0.7">${escapeHtml(item.emotion.slice(0, 4))}</text>
      `;
    })
    .join("");
  wrap.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="108" role="img" aria-label="Wellness Emotion Frequency Bar Chart">${bars}</svg>`;
}

async function loadAnalytics() {
  const data = await api("/api/analytics/overview");
  const s = data.summary;
  el("kpiCheckins").textContent = String(s.total_checkins);
  el("kpiDominant").textContent = s.dominant_emotion;
  el("kpiPolarity").textContent = Number(s.average_polarity).toFixed(2);
  el("kpiRiskCount").textContent = String(s.risk_alert_count);

  const dirLabels = { improving: "Improving ↑", needs_care: "Needs Care ↓", steady: "Steady →" };
  el("trendDirectionBadge").textContent = dirLabels[s.trend_direction] || "Steady";

  renderMoodTrendSvg(data.mood_trends || []);
  renderEmotionDonutSvg(data.emotion_distribution || []);
  renderWellnessInsightsChart(data.emotion_distribution || []);

  const totalEmo = Math.max(1, (data.emotion_distribution || []).reduce((acc, x) => acc + x.count, 0));
  el("emotionDistributionList").innerHTML = (data.emotion_distribution || [])
    .map((item) => {
      const pct = Math.round((item.count / totalEmo) * 100);
      const color = EMOTION_COLORS[item.emotion] || "#1A3C34";
      return `
        <div class="bar-row">
          <span>${escapeHtml(item.emotion)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${color};"></div></div>
          <span>${item.count}</span>
        </div>
      `;
    })
    .join("");

  const sentColors = { Positive: "#16a34a", Neutral: "#64748b", Negative: "#dc2626" };
  const totalSent = Math.max(1, (data.sentiment_distribution || []).reduce((acc, x) => acc + x.count, 0));
  el("sentimentDistributionList").innerHTML = (data.sentiment_distribution || [])
    .map((item) => {
      const pct = Math.round((item.count / totalSent) * 100);
      return `
        <div class="bar-row">
          <span>${escapeHtml(item.sentiment)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${sentColors[item.sentiment]};"></div></div>
          <span>${item.count}</span>
        </div>
      `;
    })
    .join("");

  el("wellnessInsightsList").innerHTML = (data.wellness_insights || [])
    .map((ins) => `<li>${escapeHtml(ins)}</li>`)
    .join("");

  const fb = data.feedback_summary || {};
  const clCount = (fb.continuous_learning_runs || []).length;
  el("feedbackStatsLine").textContent = `Feedback Loop: ${fb.thumbs_up || 0} Helpful 👍 · ${fb.thumbs_down || 0} Needs Work 👎 · ${clCount} model update(s)`;
  if (clCount > 0) {
    const latest = fb.continuous_learning_runs[0];
    el("retrainStatusLine").textContent = `Last update (${latest.model_backend}): ${latest.samples_used} samples, loss ${latest.initial_loss} → ${latest.final_loss}`;
  } else {
    el("retrainStatusLine").textContent = "Collect 2+ 👍/👎 feedback entries to trigger live incremental fine-tuning.";
  }

  const alerts = data.risk_alerts || [];
  el("riskAlertsList").innerHTML = alerts.length
    ? alerts
        .map(
          (a) => `<div class="tip-card"><strong>${escapeHtml(a.risk_level.toUpperCase())} Risk (${escapeHtml(a.emotion)})</strong><span>${escapeHtml(a.note)}</span></div>`
        )
        .join("")
    : '<p class="muted">No elevated distress alerts recorded.</p>';
}

/* ---- Wellness Toolkit & Web Audio Calm Drone ---- */
async function loadWellnessCatalog() {
  const data = await api("/api/wellness/exercises");
  state.wellnessCatalog = data;

  const sel = el("breathingSelect");
  sel.innerHTML = (data.breathing_exercises || [])
    .map((ex) => `<option value="${ex.id}">${escapeHtml(ex.name)}</option>`)
    .join("");
  updateBreathingDetails();
  renderAffirmations();

  const tipsContainer = el("stressTipsGrid");
  const allTips = [];
  Object.entries(data.stress_relief_tips || {}).forEach(([emo, list]) => {
    list.forEach((tip) => allTips.push({ ...tip, emo }));
  });
  tipsContainer.innerHTML = allTips
    .map(
      (t) => `<div class="tip-card"><strong>${escapeHtml(t.title)} (${escapeHtml(t.emo)})</strong><span>${escapeHtml(t.detail)}</span></div>`
    )
    .join("");

  el("toolkitHelplines").innerHTML = (data.helplines || [])
    .map(
      (h) => `<div class="tip-card"><strong>${escapeHtml(h.region)}</strong><div>${escapeHtml(h.contact)}</div><small class="muted">${escapeHtml(h.description)}</small></div>`
    )
    .join("");
}

function updateBreathingDetails() {
  if (!state.wellnessCatalog) return;
  const ex = state.wellnessCatalog.breathing_exercises.find((e) => e.id === el("breathingSelect").value);
  if (ex) el("breathingDescription").textContent = ex.description;
}

function renderAffirmations() {
  if (!state.wellnessCatalog) return;
  const emo = el("affirmationEmotionFilter").value;
  const list = state.wellnessCatalog.affirmations[emo] || [];
  el("affirmationCards").innerHTML = list
    .map((txt) => `<div class="tip-card">"${escapeHtml(txt)}"</div>`)
    .join("");
}

function stopBreathing() {
  if (state.breathingTimer) {
    clearInterval(state.breathingTimer);
    state.breathingTimer = null;
  }
  const circle = el("breathingCircle");
  circle.classList.remove("inhale", "exhale");
  el("breathingPhaseLabel").textContent = "Ready";
  el("breathingSeconds").textContent = "4s";
}

function startBreathing() {
  stopBreathing();
  const ex = state.wellnessCatalog?.breathing_exercises.find((e) => e.id === el("breathingSelect").value);
  if (!ex || !ex.phases?.length) return;

  let phaseIdx = 0;
  let remaining = ex.phases[0].seconds;
  const circle = el("breathingCircle");

  const applyPhaseVisual = (phase) => {
    el("breathingPhaseLabel").textContent = phase.label;
    el("breathingSeconds").textContent = `${remaining}s`;
    circle.classList.remove("inhale", "exhale");
    const lbl = phase.label.toLowerCase();
    if (lbl.includes("inhale")) circle.classList.add("inhale");
    else if (lbl.includes("exhale")) circle.classList.add("exhale");
  };

  applyPhaseVisual(ex.phases[0]);
  state.breathingTimer = setInterval(() => {
    remaining -= 1;
    if (remaining <= 0) {
      phaseIdx = (phaseIdx + 1) % ex.phases.length;
      remaining = ex.phases[phaseIdx].seconds;
    }
    applyPhaseVisual(ex.phases[phaseIdx]);
  }, 1000);
}

function stopSoundscape() {
  if (state.soundCtx) {
    try {
      state.soundCtx.close();
    } catch {
      // ignore
    }
    state.soundCtx = null;
  }
  state.soundPlaying = false;
  const btn = el("toggleSoundscapeBtn");
  if (btn) btn.textContent = "▶ Play Soundscape";
}

function toggleSoundscape() {
  if (state.soundPlaying) {
    stopSoundscape();
    return;
  }
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  const ctx = new AudioCtx();
  const master = ctx.createGain();
  master.gain.value = 0.04;
  master.connect(ctx.destination);

  // Warm 216Hz + 324Hz harmonic pad (432Hz fifth)
  [216, 324].forEach((freq) => {
    const osc = ctx.createOscillator();
    osc.type = "sine";
    osc.frequency.value = freq;
    osc.connect(master);
    osc.start();
  });

  state.soundCtx = ctx;
  state.soundPlaying = true;
  el("toggleSoundscapeBtn").textContent = "⏸ Pause Soundscape";
}

/* ---- DL Model Info ---- */
async function loadModelInfo() {
  const data = await api("/api/model/info");
  const report = data.benchmark_report;
  const wrap = el("benchmarkTableWrap");
  const plotsWrap = el("benchmarkPlotsWrap");
  if (!report || !report.models?.length) {
    el("bestModelBadge").textContent = `Active: ${data.active_emotion_backend}`;
    wrap.innerHTML = `<p class="muted">No benchmark report found yet. Run <code>python ml/train_and_compare.py</code> to generate comparative metrics.</p>`;
    plotsWrap.innerHTML = "";
    return;
  }
  el("bestModelBadge").textContent = `Active: ${data.active_emotion_backend} · Best Benchmark: ${report.best_model}`;
  wrap.innerHTML = `
    <p class="muted small-gap">Dataset Source: ${escapeHtml(report.dataset_audit?.source || "GoEmotions")} · Train: ${report.dataset_audit?.train_rows || 0} · Val: ${report.dataset_audit?.val_rows || 0} · Test: ${report.dataset_audit?.test_rows || 0}</p>
    <table>
      <thead>
        <tr>
          <th>Model</th>
          <th>Accuracy</th>
          <th>Balanced Accuracy</th>
          <th>Precision (Macro)</th>
          <th>Recall (Macro)</th>
          <th>Macro F1</th>
          <th>Time (s)</th>
        </tr>
      </thead>
      <tbody>
        ${report.models
          .map(
            (m) => `<tr>
              <td><strong>${escapeHtml(m.model)}</strong></td>
              <td>${(m.accuracy * 100).toFixed(2)}%</td>
              <td>${(m.balanced_accuracy * 100).toFixed(2)}%</td>
              <td>${(m.precision_macro * 100).toFixed(2)}%</td>
              <td>${(m.recall_macro * 100).toFixed(2)}%</td>
              <td>${(m.f1_macro * 100).toFixed(2)}%</td>
              <td>${m.training_seconds}s</td>
            </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
  plotsWrap.innerHTML = `
    <div class="plot-card">
      <strong>Model Comparison Chart</strong>
      <div class="plot-frame">
        <img src="/api/model/plots/model_comparison.png" alt="Model comparison chart" />
      </div>
    </div>
    <div class="plot-card">
      <strong>Test Confusion Matrix</strong>
      <div class="plot-frame">
        <img src="/api/model/plots/confusion_matrix.png" alt="Confusion matrix chart" />
      </div>
    </div>
  `;
}

function setVoiceStatus(message, { isError = false, hideAfterMs = 0 } = {}) {
  const bar = el("voiceStatusBar");
  const txt = el("voiceStatusText");
  if (!message) {
    bar.classList.add("hidden");
    bar.classList.remove("error");
    el("voiceLevelFill").style.width = "0%";
    return;
  }
  txt.textContent = message;
  bar.classList.toggle("error", isError);
  bar.classList.remove("hidden");
  if (hideAfterMs > 0) {
    setTimeout(() => {
      if (txt.textContent === message) {
        bar.classList.add("hidden");
        bar.classList.remove("error");
      }
    }, hideAfterMs);
  }
}

function speakTextIfEnabled(text) {
  if (!state.ttsEnabled || !("speechSynthesis" in window) || !text) return;
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text.replace(/\*\*/g, ""));
    utter.rate = 0.98;
    window.speechSynthesis.speak(utter);
  } catch {
    // ignore speech synthesis failures
  }
}

function resampleFloat32(samples, fromRate, toRate = 16000) {
  if (fromRate === toRate || !samples.length) return samples;
  const outLen = Math.max(1, Math.round((samples.length * toRate) / fromRate));
  const out = new Float32Array(outLen);
  const ratio = samples.length / outLen;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = samples[idx] || 0;
    const s1 = samples[Math.min(idx + 1, samples.length - 1)] || 0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

function encodePcmWavBase64(floatSamples, sampleRate = 16000) {
  const numSamples = floatSamples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const clamped = Math.max(-1, Math.min(1, floatSamples[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }

  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunkSize = 8192;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function mergeAudioChunks(chunks) {
  const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
  const merged = new Float32Array(totalLen);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }
  return merged;
}

async function transcribeWavBase64(audioBase64, { autoSend = false } = {}) {
  setVoiceStatus("Transcribing audio via Solace Whisper engine...");
  const res = await api("/api/voice/transcribe", {
    method: "POST",
    body: JSON.stringify({ audio_base64: audioBase64 }),
  });
  if (res.text) {
    const existing = el("messageInput").value.trim();
    el("messageInput").value = existing ? `${existing} ${res.text}` : res.text;
    state.inputMode = "voice";
    el("messageInput").focus();
    if (autoSend) {
      setVoiceStatus("Voice transcribed — sending...", { hideAfterMs: 1800 });
      return res;
    }
    setVoiceStatus(`Transcribed (${res.duration_seconds}s) via ${res.backend} — press Return or click Send ✓`, {
      hideAfterMs: 3500,
    });
  } else {
    setVoiceStatus("No audible speech detected — check that your microphone is unmuted.", {
      isError: true,
      hideAfterMs: 4500,
    });
  }
  return res;
}

async function stopVoiceCapture({ autoSend = false } = {}) {
  const session = state.voiceSession;
  if (!session) return;
  state.voiceSession = null;

  const btn = el("voiceBtn");
  btn.classList.remove("listening");
  el("stopVoiceBtn").classList.add("hidden");

  if (session.rafId) cancelAnimationFrame(session.rafId);
  if (session.recognition) {
    try {
      session.recognition.onend = null;
      session.recognition.stop();
    } catch {
      // ignore
    }
  }
  if (session.processor) session.processor.disconnect();
  if (session.source) session.source.disconnect();
  if (session.stream) session.stream.getTracks().forEach((t) => t.stop());
  const sampleRate = session.audioCtx ? session.audioCtx.sampleRate : 16000;
  if (session.audioCtx) {
    try {
      await session.audioCtx.close();
    } catch {
      // ignore
    }
  }

  const spokenLive = (session.finalTranscript || session.latestTranscript || "").trim();
  const baseText = (session.baseText || "").trim();
  const combinedLive = spokenLive
    ? baseText
      ? `${baseText} ${spokenLive}`
      : spokenLive
    : el("messageInput").value.trim();

  if (spokenLive && !session.speechErrored) {
    el("messageInput").value = combinedLive;
    state.inputMode = "voice";
    el("messageInput").focus();
    if (autoSend) {
      setVoiceStatus("");
      await sendMessage(combinedLive);
    } else {
      setVoiceStatus("Voice captured — press Return or click Send ✓", { hideAfterMs: 3000 });
    }
    return;
  }

  if (!session.hasSpeech && combinedLive) {
    el("messageInput").value = combinedLive;
    el("messageInput").focus();
    if (autoSend) {
      setVoiceStatus("");
      await sendMessage(combinedLive);
    } else {
      setVoiceStatus("");
    }
    return;
  }

  const merged = mergeAudioChunks(session.chunks);
  if (merged.length < sampleRate * 0.2) {
    setVoiceStatus("Recording too short — speak clearly while mic is active.", {
      isError: true,
      hideAfterMs: 4000,
    });
    el("messageInput").focus();
    return;
  }

  try {
    const downsampled = resampleFloat32(merged, sampleRate, 16000);
    const wavB64 = encodePcmWavBase64(downsampled, 16000);
    const res = await transcribeWavBase64(wavB64, { autoSend });
    if (autoSend && res?.text) {
      await sendMessage(el("messageInput").value);
    }
  } catch (err) {
    setVoiceStatus(`Voice transcription failed: ${err.message}`, {
      isError: true,
      hideAfterMs: 5500,
    });
    el("messageInput").focus();
  }
}

async function startVoiceCapture() {
  if (state.voiceSession) {
    await stopVoiceCapture({ autoSend: false });
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setVoiceStatus("Microphone API unavailable in this browser context. Try uploading audio via 📎.", {
      isError: true,
      hideAfterMs: 5500,
    });
    return;
  }

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true },
    });
  } catch (err) {
    const reason =
      err.name === "NotAllowedError"
        ? "Microphone permission denied — allow microphone access in your browser address bar."
        : err.name === "NotFoundError"
        ? "No microphone input device detected on this system."
        : `Could not access microphone (${err.message}).`;
    setVoiceStatus(reason, { isError: true, hideAfterMs: 6000 });
    return;
  }

  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const audioCtx = new AudioCtx();
  if (audioCtx.state === "suspended") await audioCtx.resume();

  const source = audioCtx.createMediaStreamSource(stream);
  const analyser = audioCtx.createAnalyser();
  analyser.fftSize = 256;
  const processor = audioCtx.createScriptProcessor(4096, 1, 1);

  const nowStart = performance.now();
  const session = {
    stream,
    audioCtx,
    source,
    analyser,
    processor,
    chunks: [],
    rafId: null,
    recognition: null,
    baseText: el("messageInput").value.trim(),
    finalTranscript: "",
    latestTranscript: "",
    speechErrored: false,
    startedAt: nowStart,
    lastSpeechAt: nowStart,
    hasSpeech: false,
    silenceStopping: false,
  };
  state.voiceSession = session;

  processor.onaudioprocess = (e) => {
    if (!state.voiceSession) return;
    session.chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
  };

  source.connect(analyser);
  source.connect(processor);
  processor.connect(audioCtx.destination);

  const meterData = new Uint8Array(analyser.frequencyBinCount);
  const updateMeter = () => {
    if (!state.voiceSession) return;
    analyser.getByteTimeDomainData(meterData);
    let peak = 0;
    for (let i = 0; i < meterData.length; i++) {
      const amp = Math.abs(meterData[i] - 128) / 128;
      if (amp > peak) peak = amp;
    }
    el("voiceLevelFill").style.width = `${Math.min(100, Math.round(peak * 220))}%`;

    const now = performance.now();
    if (peak > 0.06) {
      session.hasSpeech = true;
      session.lastSpeechAt = now;
    } else if (
      session.hasSpeech &&
      !session.silenceStopping &&
      now - session.lastSpeechAt > 1700 &&
      now - session.startedAt > 1200
    ) {
      session.silenceStopping = true;
      void stopVoiceCapture({ autoSend: true });
      return;
    }

    session.rafId = requestAnimationFrame(updateMeter);
  };
  updateMeter();

  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SpeechRec) {
    try {
      const rec = new SpeechRec();
      rec.lang = "en-US";
      rec.interimResults = true;
      rec.continuous = true;
      rec.onresult = (event) => {
        let interim = "";
        let finals = "";
        for (let i = 0; i < event.results.length; i++) {
          const piece = event.results[i][0].transcript;
          if (event.results[i].isFinal) finals += `${piece} `;
          else interim += piece;
        }
        session.finalTranscript = finals.trim();
        const combined = `${finals}${interim}`.trim();
        session.latestTranscript = combined;
        if (combined) {
          session.hasSpeech = true;
          session.lastSpeechAt = performance.now();
          el("messageInput").value = session.baseText ? `${session.baseText} ${combined}` : combined;
          state.inputMode = "voice";
        }
      };
      rec.onerror = (event) => {
        // If cloud speech service fails (common offline / Safari), rely cleanly on WAV Whisper fallback
        if (event.error !== "no-speech") {
          session.speechErrored = true;
        }
      };
      rec.start();
      session.recognition = rec;
    } catch {
      session.speechErrored = true;
    }
  }

  el("voiceBtn").classList.add("listening");
  el("stopVoiceBtn").classList.remove("hidden");
  el("messageInput").focus();
  setVoiceStatus("Listening... speak naturally (pausing auto-sends, or press Return / Send anytime).");
}

function setupVoiceInput() {
  el("voiceBtn").addEventListener("click", startVoiceCapture);
  el("stopVoiceBtn").addEventListener("click", () => stopVoiceCapture({ autoSend: false }));

  el("uploadAudioBtn").addEventListener("click", () => el("audioFileInput").click());
  el("audioFileInput").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;

    setVoiceStatus(`Decoding ${file.name}...`);
    try {
      const arrBuf = await file.arrayBuffer();
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      const audioBuf = await ctx.decodeAudioData(arrBuf);
      const numCh = audioBuf.numberOfChannels;
      const mono = new Float32Array(audioBuf.length);
      for (let ch = 0; ch < numCh; ch++) {
        const data = audioBuf.getChannelData(ch);
        for (let i = 0; i < audioBuf.length; i++) mono[i] += data[i] / numCh;
      }
      await ctx.close();

      const resampled = resampleFloat32(mono, audioBuf.sampleRate, 16000);
      const wavB64 = encodePcmWavBase64(resampled, 16000);
      await transcribeWavBase64(wavB64);
    } catch (err) {
      setVoiceStatus(`Could not transcribe audio file: ${err.message}`, {
        isError: true,
        hideAfterMs: 5500,
      });
    }
  });

  el("ttsToggleBtn").addEventListener("click", () => {
    state.ttsEnabled = !state.ttsEnabled;
    const btn = el("ttsToggleBtn");
    btn.classList.toggle("active", state.ttsEnabled);
    btn.textContent = state.ttsEnabled ? "🔊" : "🔇";
    if (!state.ttsEnabled && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  });
}

function bindAuthEvents() {
  document.querySelectorAll(".auth-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      showAuthError("");
      document.querySelectorAll(".auth-tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      const mode = tab.dataset.authTab;
      el("loginForm").classList.toggle("hidden", mode !== "login");
      el("registerForm").classList.toggle("hidden", mode !== "register");
    });
  });

  el("loginForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    showAuthError("");
    try {
      const payload = await api("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({
          identifier: el("loginIdentifier").value,
          password: el("loginPassword").value,
        }),
      });
      await enterAuthenticatedApp(payload);
    } catch (err) {
      showAuthError(err.message);
    }
  });

  el("registerForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    showAuthError("");
    try {
      const payload = await api("/api/auth/register", {
        method: "POST",
        body: JSON.stringify({
          display_name: el("regDisplayName").value,
          username: el("regUsername").value,
          email: el("regEmail").value,
          password: el("regPassword").value,
        }),
      });
      await enterAuthenticatedApp(payload);
    } catch (err) {
      showAuthError(err.message);
    }
  });

  el("demoLoginBtn").addEventListener("click", async () => {
    showAuthError("");
    try {
      const payload = await api("/api/auth/demo", { method: "POST" });
      await enterAuthenticatedApp(payload);
    } catch (err) {
      showAuthError(err.message);
    }
  });
}

function bindAppEvents() {
  el("mobileMenuBtn").addEventListener("click", () => {
    document.querySelector(".sidebar").classList.toggle("mobile-open");
  });

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelector(".sidebar").classList.remove("mobile-open");
      switchView(btn.dataset.view);
    });
  });

  document.querySelectorAll("[data-jump]").forEach((card) => {
    card.addEventListener("click", () => switchView(card.dataset.jump));
  });

  el("profileShortcut").addEventListener("click", () => switchView("settingsView"));
  el("logoutBtn").addEventListener("click", clearSession);

  el("newChatBtn").addEventListener("click", async () => {
    const conv = await api("/api/conversations", {
      method: "POST",
      body: JSON.stringify({ title: "New Wellness Check-in" }),
    });
    state.activeConversationId = conv.id;
    renderWelcomeMessage();
    switchView("chatView");
    await loadConversations();
  });

  el("chatForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await submitChatFromUi();
  });

  const handleChatEnterKey = async (e) => {
    const isEnter = e.key === "Enter" || e.code === "Enter" || e.code === "NumpadEnter" || e.keyCode === 13;
    if (!isEnter || e.shiftKey || e.isComposing) return;
    if (!el("chatView").classList.contains("active")) return;
    if (!el("moodModal").classList.contains("hidden")) return;

    const activeEl = document.activeElement;
    const inInput = activeEl === el("messageInput");
    const inComposerCtrl = Boolean(activeEl && activeEl.closest && activeEl.closest("#chatForm"));
    const hasPendingChat = Boolean(el("messageInput").value.trim() || state.voiceSession);

    if (inInput || (hasPendingChat && (inComposerCtrl || activeEl === document.body))) {
      e.preventDefault();
      await submitChatFromUi();
    }
  };

  el("messageInput").addEventListener("keydown", handleChatEnterKey);
  el("messageInput").addEventListener("input", () => {
    const box = el("messageInput");
    box.style.height = "auto";
    box.style.height = `${Math.min(120, box.scrollHeight)}px`;
  });
  document.addEventListener("keydown", (e) => {
    if (e.target === el("messageInput")) return;
    void handleChatEnterKey(e);
  });

  document.querySelectorAll(".chip-prompt").forEach((chip) => {
    chip.addEventListener("click", () => sendMessage(chip.dataset.text));
  });

  // Home Quick Mood Pulse
  document.querySelectorAll("#moodPulseGrid .pulse-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const emotion = btn.dataset.emotion;
      document.querySelectorAll("#moodPulseGrid .pulse-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      await api("/api/mood", {
        method: "POST",
        body: JSON.stringify({ emotion, note: `Quick Sanctuary Pulse: ${emotion}` }),
      });
      el("pulseFeedbackBadge").textContent = `Logged ${emotion}`;
      const box = el("pulseAffirmationBox");
      box.innerHTML = `<strong>${escapeHtml(emotion)} logged:</strong> ${escapeHtml(PULSE_AFFIRMATIONS[emotion] || "")}`;
      box.classList.remove("hidden");
      await loadHomeSanctuary();
    });
  });

  // CBT Journal
  el("suggestReframeBtn").addEventListener("click", async () => {
    const thought = el("journalThought").value.trim();
    if (!thought) return;
    const btn = el("suggestReframeBtn");
    btn.disabled = true;
    try {
      const res = await api("/api/journal/suggest-reframe", {
        method: "POST",
        body: JSON.stringify({
          situation: el("journalSituation").value,
          automatic_thought: thought,
        }),
      });
      el("journalEmotionPreview").textContent = `${res.emotion} · ${res.sentiment}`;
      el("journalReframe").value = res.suggested_reframe;
    } finally {
      btn.disabled = false;
    }
  });

  el("journalForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await api("/api/journal", {
      method: "POST",
      body: JSON.stringify({
        situation: el("journalSituation").value,
        automatic_thought: el("journalThought").value,
        reframed_thought: el("journalReframe").value,
      }),
    });
    el("journalSituation").value = "";
    el("journalThought").value = "";
    el("journalReframe").value = "";
    await loadJournalEntries();
  });

  // Quick Mood Modal
  el("quickCheckinBtn").addEventListener("click", () => el("moodModal").classList.remove("hidden"));
  el("closeMoodModal").addEventListener("click", () => el("moodModal").classList.add("hidden"));
  el("moodForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await api("/api/mood", {
      method: "POST",
      body: JSON.stringify({
        emotion: el("moodEmotionInput").value,
        note: el("moodNoteInput").value,
      }),
    });
    el("moodNoteInput").value = "";
    el("moodModal").classList.add("hidden");
    if (el("analyticsView").classList.contains("active")) await loadAnalytics();
    if (el("homeView").classList.contains("active")) await loadHomeSanctuary();
  });

  // Wellness Toolkit
  el("crisisHelpBtn").addEventListener("click", () => switchView("wellnessView"));
  el("breathingSelect").addEventListener("change", updateBreathingDetails);
  el("affirmationEmotionFilter").addEventListener("change", renderAffirmations);
  el("startBreathingBtn").addEventListener("click", startBreathing);
  el("stopBreathingBtn").addEventListener("click", stopBreathing);
  el("toggleSoundscapeBtn").addEventListener("click", toggleSoundscape);

  // Analytics & Continuous Learning
  el("loadDemoDataBtn").addEventListener("click", async () => {
    const btn = el("loadDemoDataBtn");
    btn.disabled = true;
    try {
      await api("/api/seed?force=false", { method: "POST" });
      await Promise.all([loadConversations(), loadAnalytics(), loadHomeSanctuary()]);
    } finally {
      btn.disabled = false;
    }
  });

  el("retrainFeedbackBtn").addEventListener("click", async () => {
    const btn = el("retrainFeedbackBtn");
    btn.disabled = true;
    btn.textContent = "Updating model...";
    try {
      const res = await api("/api/feedback/retrain", { method: "POST" });
      if (res.updated) {
        el("retrainStatusLine").textContent = `Model updated (${res.arch}) with ${res.samples_used} samples · loss ${res.initial_loss} → ${res.final_loss}`;
        await loadHealth();
      } else {
        el("retrainStatusLine").textContent = res.reason || "Not enough labeled feedback yet.";
      }
    } finally {
      btn.disabled = false;
      btn.textContent = "Apply Feedback";
    }
  });

  el("exportFeedbackBtn").addEventListener("click", async () => {
    const data = await api("/api/feedback/export");
    downloadJson(data, "solace_feedback_dataset.json");
  });

  // Profile & Settings
  document.querySelectorAll("#avatarColorPicker .swatch").forEach((sw) => {
    sw.addEventListener("click", () => {
      state.selectedAvatarColor = sw.dataset.color;
      el("settingsAvatarPreview").style.background = sw.dataset.color;
      document.querySelectorAll("#avatarColorPicker .swatch").forEach((b) => b.classList.remove("active"));
      sw.classList.add("active");
    });
  });

  document.querySelectorAll("#themePickerGrid .theme-card, #topbarThemePills .mini-theme-btn").forEach((card) => {
    card.addEventListener("click", async () => {
      const chosen = card.dataset.themeChoice;
      applyTheme(chosen);
      if (state.profile) {
        state.profile.theme = chosen;
        await saveSettingsProfile("Theme updated");
      }
    });
  });

  el("settingsProfileForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await saveSettingsProfile("Saved ✓");
  });

  el("changePasswordForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const note = el("passwordStatusNote");
    note.textContent = "";
    try {
      await api("/api/auth/change-password", {
        method: "POST",
        body: JSON.stringify({
          current_password: el("currentPasswordInput").value,
          new_password: el("newPasswordInput").value,
        }),
      });
      el("currentPasswordInput").value = "";
      el("newPasswordInput").value = "";
      note.textContent = "Password updated ✓";
    } catch (err) {
      note.textContent = err.message;
    }
  });

  el("exportMyDataBtn").addEventListener("click", async () => {
    const data = await api("/api/export/my-data");
    downloadJson(data, `solace_export_${state.user?.username || "user"}.json`);
  });

  el("seedAccountBtn").addEventListener("click", async () => {
    await api("/api/seed?force=false", { method: "POST" });
    await Promise.all([loadConversations(), loadHomeSanctuary()]);
    el("settingsSavedNote").textContent = "Sample records loaded ✓";
  });

  el("deleteAccountBtn").addEventListener("click", async () => {
    if (!confirm("Permanently delete your account and all saved conversations, mood logs, and journal entries?")) {
      return;
    }
    try {
      await api("/api/auth/account", { method: "DELETE" });
      clearSession();
    } catch (err) {
      el("settingsSavedNote").textContent = err.message;
    }
  });

  setupVoiceInput();
}

async function saveSettingsProfile(statusMessage) {
  const activeTheme = document.documentElement.getAttribute("data-theme") || "sanctuary";
  const updated = await api("/api/profile", {
    method: "PUT",
    body: JSON.stringify({
      display_name: el("setDisplayName").value,
      bio: el("setBio").value,
      wellness_goal: el("setGoal").value,
      preferred_tone: el("setTone").value,
      theme: activeTheme,
      show_nlp_telemetry: el("setShowTelemetry").checked,
      avatar_color: state.selectedAvatarColor,
      emergency_contact_name: el("setEmergName").value,
      emergency_contact_phone: el("setEmergPhone").value,
    }),
  });
  state.profile = updated;
  if (state.user) state.user.display_name = updated.display_name;
  syncProfileUi();
  el("settingsSavedNote").textContent = statusMessage;
  setTimeout(() => {
    if (el("settingsSavedNote").textContent === statusMessage) {
      el("settingsSavedNote").textContent = "";
    }
  }, 3000);
}

function downloadJson(data, filename) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

async function init() {
  try {
    applyTheme(localStorage.getItem(THEME_STORAGE_KEY) || "sanctuary");
    bindAuthEvents();
    bindAppEvents();

    if (state.token) {
      try {
        const me = await api("/api/auth/me");
        await enterAuthenticatedApp({ token: state.token, user: me.user, profile: me.profile });
        return;
      } catch {
        clearSession();
      }
    } else {
      el("appShell").classList.add("hidden");
      el("authGate").classList.remove("hidden");
    }
  } catch (err) {
    console.error("Solace init error:", err);
    el("appShell").classList.add("hidden");
    el("authGate").classList.remove("hidden");
    showAuthError("UI initialization recovered. Please refresh or sign in.");
  }
}

init();
