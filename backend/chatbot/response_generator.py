"""Layer 4: Context-Aware Empathetic Response Generation Module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.chatbot.wellness import WellnessRecommendation
from backend.config import settings
from backend.ml.emotion_classifier import EmotionPrediction
from backend.ml.safety import RiskAssessment
from backend.ml.sentiment_analyzer import SentimentPrediction

_EMPATHY_OPENERS: dict[str, list[str]] = {
    "Happy": [
        "It is wonderful to hear that positive energy in your message!",
        "I am really glad things are feeling bright and uplifting right now.",
    ],
    "Sad": [
        "I am sorry you are carrying such heavy feelings right now.",
        "Thank you for sharing honestly — feeling low or drained can be really exhausting.",
    ],
    "Angry": [
        "It makes complete sense that you feel frustrated and upset about that.",
        "I hear how infuriating this situation feels, and your feelings are valid.",
    ],
    "Anxiety": [
        "It sounds like your mind is working overtime right now, and that unsettled feeling is tough to sit with.",
        "I hear how anxious and on-edge things feel at the moment.",
    ],
    "Fear": [
        "Feeling scared or unsafe can make everything feel intense — let us slow down together for a moment.",
        "I hear how frightening and uncertain this feels right now.",
    ],
    "Stress": [
        "It sounds like you are carrying a lot of pressure all at once — feeling overwhelmed is completely understandable.",
        "When demands stack up without a break, anyone would feel stretched thin.",
    ],
    "Neutral": [
        "Thank you for checking in today — I am here whenever you want to reflect or talk things through.",
        "I am listening closely. Feel free to share whatever is on your mind today.",
    ],
}

_GUIDANCE_BODIES: dict[str, list[str]] = {
    "Happy": [
        "Taking a moment to notice what worked well today helps reinforce emotional resilience. Would you like to capture what brought on this good mood in your log?",
        "Celebrating small wins matters just as much as managing hard days. Let me know if you want a daily affirmation or reflection prompt to keep the momentum going.",
    ],
    "Sad": [
        "You do not have to force yourself to feel cheerful immediately. If it feels manageable, try a small gentle comfort — some water, fresh air, or writing out one thought that feels heaviest.",
        "Sometimes sadness just needs a quiet space to be heard without judgment. Would you like to talk more about what is weighing on you, or try a gentle grounding exercise?",
    ],
    "Angry": [
        "Before responding or deciding anything major, giving your nervous system a 90-second pause can help keep you in control. Try releasing tension in your shoulders and taking a slow exhale.",
        "Anger often protects something we care deeply about. Once the immediate wave cools a little, what boundary or need feels most crossed right now?",
    ],
    "Anxiety": [
        "When thoughts race into worst-case scenarios, grounding your body first can calm the mental loop. Try Box Breathing (4-4-4-4) or naming 5 things you can physically see around you.",
        "Consider taking a short break from screens and focusing on just the next single step within your control. Want to walk through a 2-minute breathing exercise together?",
    ],
    "Fear": [
        "Anchor yourself in your immediate physical surroundings — plant both feet on the floor and take two slow nasal inhales followed by a long sigh out.",
        "You do not have to face the whole situation at once. Let us break down what feels scariest right now versus what support you have around you.",
    ],
    "Stress": [
        "Consider taking a brief pause, practicing the 4-7-8 breathing technique, and choosing just one small task instead of trying to carry everything simultaneously.",
        "Let us lighten the mental load: if you want, tell me the top thing pressuring you right now and we can break it into calmer, manageable pieces.",
    ],
    "Neutral": [
        "We can check in on your emotional patterns, run a quick mindfulness or breathing exercise, or chat about anything on your schedule today.",
        "Consistent mood check-ins make it easier to spot stress early. How is your energy level feeling right now?",
    ],
}


@dataclass(frozen=True)
class GeneratedResponse:
    """Complete chatbot response with provenance."""

    reply_text: str
    generator_mode: str


class ContextAwareResponseGenerator:
    """Synthesizes empathetic, context-aware wellness responses using history & profile."""

    def __init__(self) -> None:
        self._decoder_tokenizer: Any = None
        self._decoder_model: Any = None
        self._decoder_attempted = False

    def _build_context_note(
        self,
        history: list[dict[str, object]],
        current_emotion: str,
        user_name: str,
    ) -> str:
        prefix = f"{user_name}, " if user_name and user_name != "Friend" else ""
        prior_emotions = [
            str(m["emotion"])
            for m in history[-6:]
            if m.get("role") == "user" and m.get("emotion")
        ]
        if len(prior_emotions) >= 2:
            last_emo = prior_emotions[-1]
            if last_emo in ("Sad", "Anxiety", "Stress", "Fear", "Angry") and current_emotion == "Happy":
                return f"{prefix}it is encouraging to notice your mood lifting compared to earlier in our chat. "
            if last_emo == current_emotion and current_emotion in ("Anxiety", "Stress", "Sad"):
                return (
                    f"{prefix}I notice {current_emotion.lower()} has stayed with you across our conversation — "
                    "let us take extra gentle care right now. "
                )
        if prefix:
            return f"{prefix}"
        return ""

    def _try_llm_generation(
        self,
        user_message: str,
        emotion_pred: EmotionPrediction,
        sentiment_pred: SentimentPrediction,
        intent: str,
        history: list[dict[str, object]],
        profile: dict[str, object],
        risk: RiskAssessment,
    ) -> str | None:
        """Optional generative enhancement if user sets GEMINI_API_KEY in .env."""
        if not settings.gemini_api_key:
            return None
        try:
            import requests

            recent = "\n".join(
                f"{m.get('role', 'user')}: {m.get('text', '')}" for m in history[-6:]
            )
            prompt = (
                "You are a supportive, non-clinical mental wellness companion. "
                "Respond warmly, empathetically, and concisely (3-4 sentences). Never diagnose or prescribe. "
                f"User name: {profile.get('display_name', 'Friend')}. Preferred style: {profile.get('preferred_tone', 'empathetic')}. "
                f"Detected emotion: {emotion_pred.emotion} ({emotion_pred.confidence:.0%}), "
                f"Sentiment: {sentiment_pred.sentiment}, Intent: {intent}, Risk: {risk.level}.\n"
                f"Recent conversation:\n{recent}\nCurrent message: {user_message}"
            )
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.5-flash:generateContent?key={settings.gemini_api_key}"
            )
            resp = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=8,
            )
            if resp.ok:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts and parts[0].get("text"):
                        return str(parts[0]["text"]).strip()
        except Exception:
            return None
        return None

    def _try_transformer_decoder(
        self,
        user_message: str,
        emotion_pred: EmotionPrediction,
        sentiment_pred: SentimentPrediction,
        intent: str,
        history: list[dict[str, object]],
        profile: dict[str, object],
    ) -> str | None:
        """Optional local HuggingFace Seq2Seq Transformer Decoder (e.g. Flan-T5)."""
        if not settings.enable_hf_decoder:
            return None
        try:
            if not self._decoder_attempted:
                self._decoder_attempted = True
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                self._decoder_tokenizer = AutoTokenizer.from_pretrained(settings.hf_decoder_model)
                self._decoder_model = AutoModelForSeq2SeqLM.from_pretrained(settings.hf_decoder_model)
                self._decoder_model.eval()
            if self._decoder_model is None or self._decoder_tokenizer is None:
                return None

            import torch

            recent = " | ".join(
                f"{m.get('role', 'user')}: {m.get('text', '')}" for m in history[-4:]
            )
            prompt = (
                "Respond warmly and empathetically as a non-clinical mental wellness companion. "
                f"Detected emotion: {emotion_pred.emotion}. Sentiment: {sentiment_pred.sentiment}. "
                f"Intent: {intent}. Tone: {profile.get('preferred_tone', 'empathetic')}. "
                f"Context: {recent}. User says: {user_message}"
            )
            inputs = self._decoder_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            with torch.no_grad():
                out_ids = self._decoder_model.generate(
                    **inputs, max_new_tokens=96, do_sample=True, temperature=0.7, top_p=0.9
                )
            text = self._decoder_tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
            return text if len(text) >= 12 else None
        except Exception:
            return None

    def generate(
        self,
        user_message: str,
        emotion_pred: EmotionPrediction,
        sentiment_pred: SentimentPrediction,
        intent: str,
        risk: RiskAssessment,
        wellness: WellnessRecommendation,
        history: list[dict[str, object]],
        profile: dict[str, object],
    ) -> GeneratedResponse:
        """Generate a supportive response adapted to emotion, sentiment, intent, and history."""
        if risk.level == "high":
            helpline_lines = "\n".join(
                f"- {h['region']}: {h['contact']}" for h in risk.helplines[:3]
            )
            reply = (
                f"{risk.advisory}\n\n"
                f"Immediate, free, and confidential support is available right now:\n{helpline_lines}\n\n"
                "If you are in immediate physical danger, please call your local emergency number or reach out "
                "to someone close to you right now. I am right here if you want to stay grounded with me while you reach out."
            )
            return GeneratedResponse(reply_text=reply, generator_mode="safety-crisis-protocol")

        llm_reply = self._try_llm_generation(
            user_message=user_message,
            emotion_pred=emotion_pred,
            sentiment_pred=sentiment_pred,
            intent=intent,
            history=history,
            profile=profile,
            risk=risk,
        )
        if llm_reply:
            return GeneratedResponse(reply_text=llm_reply, generator_mode="gemini-context-decoder")

        decoder_reply = self._try_transformer_decoder(
            user_message=user_message,
            emotion_pred=emotion_pred,
            sentiment_pred=sentiment_pred,
            intent=intent,
            history=history,
            profile=profile,
        )
        if decoder_reply:
            return GeneratedResponse(reply_text=decoder_reply, generator_mode="hf-transformer-decoder")

        turn_idx = len(history) // 2
        user_name = str(profile.get("display_name") or "Friend")
        preferred_tone = str(profile.get("preferred_tone") or "empathetic")

        if intent == "greeting":
            greeting_name = f", {user_name}" if user_name != "Friend" else ""
            return GeneratedResponse(
                reply_text=(
                    f"Hello{greeting_name}! Welcome to your Mental Wellness space. "
                    "How are you feeling emotionally right now? You can share anything on your mind, "
                    "try a guided breathing exercise, or check your mood trends."
                ),
                generator_mode="context-aware-empathetic",
            )

        if intent == "goodbye":
            return GeneratedResponse(
                reply_text=(
                    "Thank you for taking time for your emotional well-being today. "
                    "Remember to be gentle with yourself, and come back anytime you want to talk or check in."
                ),
                generator_mode="context-aware-empathetic",
            )

        if intent == "seek_breathing":
            ex = wellness.breathing_exercise
            return GeneratedResponse(
                reply_text=(
                    f"Let us slow down together with **{ex['name']}** ({ex['duration_minutes']} min). "
                    f"{ex['description']} You can start the interactive breathing guide in the card below "
                    "and focus purely on your next slow exhale."
                ),
                generator_mode="context-aware-empathetic",
            )

        if intent == "seek_affirmation":
            return GeneratedResponse(
                reply_text=(
                    f"Here is a grounding affirmation tailored for how things feel right now:\n\n"
                    f"\"{wellness.affirmation}\"\n\n"
                    "Take one slow breath as you read it again — which part feels most supportive today?"
                ),
                generator_mode="context-aware-empathetic",
            )

        if intent == "gratitude_or_progress":
            return GeneratedResponse(
                reply_text=(
                    "You are very welcome, and I am genuinely glad that helped even a little. "
                    "Recognizing small shifts toward calm is real progress — feel free to keep sharing whenever you like."
                ),
                generator_mode="context-aware-empathetic",
            )

        openers = _EMPATHY_OPENERS.get(emotion_pred.emotion, _EMPATHY_OPENERS["Neutral"])
        bodies = _GUIDANCE_BODIES.get(emotion_pred.emotion, _GUIDANCE_BODIES["Neutral"])
        opener = openers[turn_idx % len(openers)]
        body = bodies[turn_idx % len(bodies)]
        context_note = self._build_context_note(history, emotion_pred.emotion, user_name)

        if preferred_tone == "actionable" and wellness.tips:
            first_tip = wellness.tips[0]
            action_note = f" Practical step you can try now — **{first_tip['title']}**: {first_tip['detail']}"
        elif preferred_tone == "mindful":
            action_note = f" Gentle reflection: \"{wellness.affirmation}\""
        elif preferred_tone == "cbt_coach":
            action_note = (
                " CBT reflection prompt: What is the evidence for that stressful thought, "
                "and what is one kinder, more balanced way to look at it?"
            )
        else:
            action_note = ""

        risk_note = f"\n\n{risk.advisory}" if risk.level == "moderate" else ""
        reply = f"{context_note}{opener} {body}{action_note}{risk_note}".strip()
        return GeneratedResponse(reply_text=reply, generator_mode="context-aware-empathetic")

    def suggest_cbt_reframe(
        self,
        *,
        situation: str,
        automatic_thought: str,
        emotion: str,
    ) -> str:
        """Suggest a grounded cognitive reframe tailored to the detected emotional state."""
        reframe_by_emotion = {
            "Anxiety": "Uncertainty feels uncomfortable right now, not impossible to handle. I only need to take the next single step within my control.",
            "Stress": "Having many demands does not mean I must solve all of them tonight. Progress in small blocks is still meaningful progress.",
            "Sad": "Feeling low today is a temporary emotional wave, not permanent proof about my worth or my future.",
            "Angry": "My frustration points to a boundary or expectation that matters to me; pausing lets me respond with clarity instead of reacting.",
            "Fear": "Fear is my mind trying to protect me by forecasting danger. Right now in this moment, I can separate facts from worst-case assumptions.",
            "Happy": "Recognizing what supported this calm or joyful moment helps me build repeatable habits for tougher days.",
            "Neutral": "Observing my thoughts calmly without judgment gives me steadiness and room to choose my next step.",
        }
        core = reframe_by_emotion.get(emotion, reframe_by_emotion["Neutral"])
        if situation.strip():
            return f"Even in the middle of \"{situation.strip()[:80]}\", {core[0].lower()}{core[1:]}"
        return core
