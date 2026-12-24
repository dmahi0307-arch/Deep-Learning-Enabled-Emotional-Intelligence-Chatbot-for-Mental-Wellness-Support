const EMOTION_COLORS = {
  Happy: "#16a34a",
  Sad: "#2563eb",
  Angry: "#dc2626",
  Anxiety: "#d97706",
  Fear: "#7c3aed",
  Stress: "#ea580c",
  Neutral: "#64748b",
};

const state = {
  activeConversationId: null,
  profile: null,
  wellnessCatalog: null,
  breathingTimer: null,
  inputMode: "text",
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

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return res.json();
}

function switchView(viewId) {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewId);
  });
  document.querySelectorAll(".view").forEach((sec) => {
    sec.classList.toggle("active", sec.id === viewId);
  });

  const titles = {
    chatView: "Emotional Wellness Companion",
    analyticsView: "Mood Trends & Wellness Analytics",
    wellnessView: "Mental Wellness Support Toolkit",
    modelView: "Deep Learning Pipeline & Benchmark Metrics",
  };
  el("activeViewTitle").textContent = titles[viewId] || "MindCare AI";

  if (viewId === "analyticsView") loadAnalytics();
  if (viewId === "modelView") loadModelInfo();
}

async function loadHealth() {
  try {
    const data = await api("/api/health");
    el("modelStatusSubtitle").textContent = `Active Engine: ${data.emotion_backend} · 7 Emotions · 3 Sentiments`;
  } catch {
    el("modelStatusSubtitle").textContent = "Backend unreachable — start FastAPI server.";
  }
}

async function loadProfile() {
  const profile = await api("/api/profile");
  state.profile = profile;
  el("profileNameDisplay").textContent = profile.display_name || "Friend";
  el("profileAvatar").textContent = (profile.display_name || "F").charAt(0).toUpperCase();
  const toneMap = { empathetic: "Empathetic", actionable: "Actionable", mindful: "Mindful" };
  el("profileToneDisplay").textContent = `Tone: ${toneMap[profile.preferred_tone] || "Empathetic"}`;
  el("profileNameInput").value = profile.display_name || "Friend";
  el("profileToneInput").value = profile.preferred_tone || "empathetic";
  el("profileGoalInput").value = profile.wellness_goal || "";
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
  (data.messages || []).forEach(appendMessageNode);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  switchView("chatView");
  await loadConversations();
}

function renderWelcomeMessage() {
  el("crisisBanner").classList.add("hidden");
  el("chatMessages").innerHTML = `
    <div class="msg-row assistant">
      <div class="msg-bubble">Hello! I am MindCare AI, your Emotional Intelligence Mental Wellness companion. Share what is on your mind in your own words — I will analyze the emotional tone, offer empathetic context-aware support, suggest practical wellness tools, and track your mood trends over time.</div>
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
    const emoColor = EMOTION_COLORS[msg.emotion] || "#0f766e";
    const confPct = Math.round((msg.emotion_confidence || 0) * 100);
    const sent = msg.sentiment || "Neutral";
    const polarity = Number(msg.polarity_score ?? 0);
    const markerPct = Math.max(4, Math.min(96, ((polarity + 1) / 2) * 100));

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
              const c = EMOTION_COLORS[lbl] || "#0f766e";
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
  el("crisisHelplineList").innerHTML = (risk.helplines || [])
    .map((h) => `<span class="helpline-chip">${escapeHtml(h.region)}: ${escapeHtml(h.contact)}</span>`)
    .join("");
  banner.classList.remove("hidden");
}

async function sendMessage(text) {
  const trimmed = text.trim();
  if (!trimmed) return;

  el("sendBtn").disabled = true;
  el("messageInput").value = "";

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
  el("sendBtn").disabled = false;
  await loadConversations();
}

function renderMoodTrendSvg(trends) {
  const container = el("moodTrendChart");
  if (!trends.length) {
    container.innerHTML = '<p class="muted">No mood logs recorded yet. Send a message or log your mood to view trends.</p>';
    return;
  }

  const width = 760;
  const height = 210;
  const padX = 36;
  const padY = 24;
  const plotW = width - padX * 2;
  const plotH = height - padY * 2;

  const toX = (idx) => (trends.length === 1 ? padX + plotW / 2 : padX + (idx / (trends.length - 1)) * plotW);
  const toY = (pol) => padY + ((1 - pol) / 2) * plotH; // +1 at top, -1 at bottom
  const zeroY = toY(0);

  const points = trends.map((t, idx) => `${toX(idx).toFixed(1)},${toY(t.polarity_score).toFixed(1)}`).join(" ");
  const dots = trends
    .map((t, idx) => {
      const cx = toX(idx).toFixed(1);
      const cy = toY(t.polarity_score).toFixed(1);
      const color = EMOTION_COLORS[t.emotion] || "#0f766e";
      return `<circle cx="${cx}" cy="${cy}" r="5" fill="${color}" stroke="#fff" stroke-width="1.5">
        <title>${escapeHtml(t.emotion)} (${t.sentiment}, polarity ${t.polarity_score})</title>
      </circle>`;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" width="100%" height="210" role="img" aria-label="Mood Polarity Trend Chart">
      <line x1="${padX}" y1="${zeroY}" x2="${width - padX}" y2="${zeroY}" stroke="#cbd5e1" stroke-dasharray="4 4" />
      <text x="6" y="${padY + 4}" font-size="11" fill="#64748b">+1</text>
      <text x="10" y="${zeroY + 4}" font-size="11" fill="#64748b">0</text>
      <text x="8" y="${height - padY}" font-size="11" fill="#64748b">-1</text>
      <polyline fill="none" stroke="#0f766e" stroke-width="2.5" points="${points}" />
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
      const color = EMOTION_COLORS[d.emotion] || "#0f766e";
      const seg = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="transparent" stroke="${color}" stroke-width="20" stroke-dasharray="${len.toFixed(2)} ${(circ - len).toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 ${cx} ${cy})"><title>${escapeHtml(d.emotion)}: ${d.count} (${Math.round(frac * 100)}%)</title></circle>`;
      offset += len;
      return seg;
    })
    .join("");
  wrap.innerHTML = `
    <svg width="136" height="136" viewBox="0 0 128 128" role="img" aria-label="Emotion Distribution Donut Chart">
      ${slices}
      <text x="${cx}" y="${cy + 4}" text-anchor="middle" font-size="13" font-weight="700" fill="#162a2c">${total} logs</text>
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
      const color = EMOTION_COLORS[item.emotion] || "#0f766e";
      return `
        <rect x="${x}" y="${y}" width="${barW}" height="${bh}" rx="4" fill="${color}">
          <title>${escapeHtml(item.emotion)}: ${item.count}</title>
        </rect>
        <text x="${x + barW / 2}" y="96" text-anchor="middle" font-size="9" fill="#587073">${escapeHtml(item.emotion.slice(0, 4))}</text>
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
      const color = EMOTION_COLORS[item.emotion] || "#0f766e";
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

async function loadModelInfo() {
  const data = await api("/api/model/info");
  const report = data.benchmark_report;
  const wrap = el("benchmarkTableWrap");
  const plotsWrap = el("benchmarkPlotsWrap");
  if (!report || !report.models?.length) {
    el("bestModelBadge").textContent = `Active: ${data.active_emotion_backend}`;
    wrap.innerHTML = `<p class="muted">No benchmark report found yet. Run <code>python ml/train_and_compare.py</code> to generate comparative LSTM, Bi-LSTM, and Transformer metrics.</p>`;
    plotsWrap.innerHTML = "";
    return;
  }
  el("bestModelBadge").textContent = `Active: ${data.active_emotion_backend} · Best: ${report.best_model}`;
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
    <div class="tip-card">
      <strong>Model Comparison Chart</strong>
      <img src="/api/model/plots/model_comparison.png" alt="Model comparison chart" style="width:100%;border-radius:8px;margin-top:8px;" />
    </div>
    <div class="tip-card">
      <strong>Test Confusion Matrix</strong>
      <img src="/api/model/plots/confusion_matrix.png" alt="Confusion matrix chart" style="width:100%;border-radius:8px;margin-top:8px;" />
    </div>
  `;
}

function setupVoiceInput() {
  const btn = el("voiceBtn");
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    btn.title = "Voice input not supported in this browser";
    btn.addEventListener("click", () => {
      alert("Browser SpeechRecognition API is not available here. Please type your message.");
    });
    return;
  }

  const recognition = new SpeechRec();
  recognition.lang = "en-US";
  recognition.interimResults = false;

  btn.addEventListener("click", () => {
    btn.classList.add("listening");
    recognition.start();
  });

  recognition.onresult = (event) => {
    const transcript = event.results[0][0].transcript;
    el("messageInput").value = transcript;
    state.inputMode = "voice";
    btn.classList.remove("listening");
  };

  recognition.onerror = () => btn.classList.remove("listening");
  recognition.onend = () => btn.classList.remove("listening");
}

function bindEvents() {
  el("mobileMenuBtn").addEventListener("click", () => {
    document.querySelector(".sidebar").classList.toggle("mobile-open");
  });

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelector(".sidebar").classList.remove("mobile-open");
      switchView(btn.dataset.view);
    });
  });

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
    await sendMessage(el("messageInput").value);
  });

  el("messageInput").addEventListener("keydown", async (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      await sendMessage(el("messageInput").value);
    }
  });

  document.querySelectorAll(".chip-prompt").forEach((chip) => {
    chip.addEventListener("click", () => sendMessage(chip.dataset.text));
  });

  el("openProfileBtn").addEventListener("click", () => el("profileModal").classList.remove("hidden"));
  el("closeProfileModal").addEventListener("click", () => el("profileModal").classList.add("hidden"));
  el("profileForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await api("/api/profile", {
      method: "PUT",
      body: JSON.stringify({
        display_name: el("profileNameInput").value,
        preferred_tone: el("profileToneInput").value,
        wellness_goal: el("profileGoalInput").value,
      }),
    });
    el("profileModal").classList.add("hidden");
    await loadProfile();
  });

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
  });

  el("crisisHelpBtn").addEventListener("click", () => switchView("wellnessView"));
  el("breathingSelect").addEventListener("change", updateBreathingDetails);
  el("affirmationEmotionFilter").addEventListener("change", renderAffirmations);
  el("startBreathingBtn").addEventListener("click", startBreathing);
  el("stopBreathingBtn").addEventListener("click", stopBreathing);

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
      btn.textContent = "Apply Feedback (Continuous Learning)";
    }
  });

  el("loadDemoDataBtn").addEventListener("click", async () => {
    const btn = el("loadDemoDataBtn");
    btn.disabled = true;
    try {
      await api("/api/seed?force=false", { method: "POST" });
      await Promise.all([loadConversations(), loadAnalytics()]);
    } finally {
      btn.disabled = false;
    }
  });

  el("exportFeedbackBtn").addEventListener("click", async () => {
    const data = await api("/api/feedback/export");
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "wellness_feedback_dataset.json";
    a.click();
    URL.revokeObjectURL(url);
  });

  setupVoiceInput();
}

async function init() {
  bindEvents();
  renderWelcomeMessage();
  await Promise.all([loadHealth(), loadProfile(), loadConversations(), loadWellnessCatalog()]);
}

init();
