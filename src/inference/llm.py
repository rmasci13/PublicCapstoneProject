"""The plain-language summary. Django-free. Sends ONLY a few numbers and the entered age/sex/location to the model
(never the image). If there is no API key / model name set, or the call fails or is blocked, a fixed template is used
instead, so the page always has a summary.

The pictures (Grad-CAM/LIME) paragraph and the ABCDE paragraph are FIXED, vetted text, not written by the LLM; they are
inserted automatically. The LLM writes only the result paragraph and a closing disclaimer (if its disclaimer is
missing, the standard one below is added)."""

import json
import logging
import re
import time

log = logging.getLogger(__name__)

MAX_OUTPUT_TOKENS = 4096   # generous: some models spend part of this on hidden 'thinking' before the visible answer

DISCLAIMER = (
    "This application is a research prototype meant to support early awareness and better health decisions. It is "
    "not a medical diagnostic tool, it is not perfect, and it can be wrong in either direction. It is not a "
    "substitute for evaluation by a dermatologist. If you have any concern about a skin lesion, please follow up "
    "with a dermatologist, especially if it is changing, growing, bleeding, itching or painful.")

ABCDE_NOTE = (
    "Doctors often use the ABCDE checklist to look for warning signs in a mole or spot. Asymmetry: if you drew a "
    "line through the spot, the two halves would not match (harmless moles tend to be more symmetrical). Border: "
    "the edges are uneven, ragged, notched or blurry instead of smooth and even. Color: more than one color or "
    "uneven shading, such as mixes of brown, black, tan, red, white or blue. Diameter: larger than about 6 "
    "millimeters, roughly the size of a pencil eraser, although some melanomas are smaller. Evolving: any change in "
    "size, shape or color, or new symptoms such as itching, bleeding or crusting. The model does not measure these "
    "directly, so you can use the list yourself alongside the result. These are warning signs, not a diagnosis, and "
    "a spot matching any of them is worth showing to a dermatologist. A spot can also be concerning even if it "
    "matches none of them, for example a pearly or shiny bump, or a sore that does not heal, so any spot that worries "
    "you deserves a professional look.")


def explain_images(target, tier=None):
    """target: 'malignant' or 'benign' - the class the model predicted, which Grad-CAM explains.
    tier: the risk tier; for 'moderate' a sentence is added because the predicted class can differ from how the
    result is labelled (e.g. a score of 0.55 is 'moderate / unsure' but the model's predicted class is malignant)."""
    text = ("The two pictures are there to help you see why the model scored the image the way it did, but they are "
            "not perfect and can highlight areas that are not meaningful. In the Grad-CAM picture, warmer-coloured "
            f"areas are the parts of the image that most supported the model's {target} prediction. In the LIME "
            "picture, green areas pushed the score toward malignant and red areas pushed it toward benign.")
    if tier == "moderate":
        text += (f" Because this score is in the unsure range, the Grad-CAM picture shows the way the model leaned "
                 f"({target}), not a firm conclusion.")
    return text


SYSTEM_PROMPT = """You write a short, plain-language explanation of the output of a skin-lesion screening model \
for a member of the public. Use only the facts supplied.

Must follow:
- Never state or imply a diagnosis, never say the person does or does not have cancer, and never recommend \
treatments or medications.
- Write the model score in digits exactly as given in model_score_text (for example 0.47). Never spell numbers or \
decimals out in words.
- The score runs from 0 to 1 and is the model's estimate that the image is malignant, based on the images it was \
trained on. It is not a true real-world percentage chance of cancer, and the model can be wrong even when it seems \
decisive. Say this briefly, once.
- Explain what the risk tier means in everyday words. Only if the tier is moderate, say the model is unsure. If it is \
lower, say this does not rule out a problem. If it is higher, say this is a reason to have the spot checked, not a \
diagnosis.
- Do NOT mention Grad-CAM, LIME, the pictures, or the ABCDE checklist. Separate paragraphs about those are added \
automatically.
- End with a short disclaimer paragraph: this is not a medical diagnostic tool, it can be wrong, it is not a \
substitute for a dermatologist, and the person should see a dermatologist about any concern.

Style: calm, kind, plain language at about an 8th grade reading level. Exactly 2 short paragraphs: the result, then \
the disclaimer. No markdown, lists, or headings. Talk about "the model" and "the result"; do not call anything a \
"prototype generated" item. Write fresh wording each time; vary your sentence structure and openings. You may \
lightly acknowledge the age, sex, or lesion location if it is relevant (say the age as digits, e.g. 80-year-old), but \
never use them to suggest a diagnosis."""


def prompt_facts(facts):
    """What the LLM sees. The score is pre-formatted so the model copies the digits instead of rewriting them."""
    return {"model_score_text": f"{facts['model_score']:.2f}", "risk_tier": facts["risk_tier"],
            "risk_label": facts["risk_label"],
            "gradcam_shows_support_for": facts.get("gradcam_shows_support_for", "malignant"),
            "age": facts.get("age"), "sex": facts.get("sex"), "lesion_location": facts.get("site")}


def build_prompt(facts):
    return ("Facts about this one result (JSON):\n" + json.dumps(prompt_facts(facts), indent=2) +
            "\n\nWrite the explanation now, following the rules.")


_SPELLED_NUMBER = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine)\s+point\b|\bpoint\s+(zero|one|two|three|four|five|six|"
    r"seven|eight|nine)\b", re.IGNORECASE)


def acceptable(text, facts):
    """Minimal check on the AI text; if it fails, the template summary is used instead."""
    if f"{facts['model_score']:.2f}" not in text:
        return False, "score not written in digits"
    if _SPELLED_NUMBER.search(text):
        return False, "decimal spelled out in words"
    return True, ""


def template_summary(facts):
    score, tier = facts["model_score"], facts["risk_tier"]
    if tier == "higher":
        meaning = ("falls in the higher-risk range. The image has features the model associates with malignant or "
                   "pre-malignant lesions. This does not mean the lesion is cancer.")
    elif tier == "moderate":
        meaning = ("falls in the middle range, which means the model is unsure. It could go either way, so this "
                   "result is not very informative on its own.")
    else:
        meaning = ("falls in the lower-risk range. The image has features the model more often associates with "
                   "benign lesions. This does not rule out a problem.")
    first = (f"The model's score for this image is {score:.2f} on a scale from 0 to 1. This is the model's estimate "
             f"based on the images it was trained on, not a true real-world chance of cancer, and it can be wrong "
             f"even when it seems decisive. The score {meaning} The model also considers the age, sex and lesion "
             f"location you entered, although the image matters most.")
    return "\n\n".join([first, explain_images(facts.get("gradcam_shows_support_for", "malignant"), tier), ABCDE_NOTE,
                      DISCLAIMER])


def ensure_disclaimer(text):
    lowered = text.lower()
    if "dermatologist" in lowered and "diagnos" in lowered:
        return text
    return text.rstrip() + "\n\n" + DISCLAIMER


def assemble(text, facts):
    """Final page text: the AI's result paragraph(s), then the fixed pictures paragraph, the fixed ABCDE paragraph,
    and the disclaimer last. The pictures and ABCDE paragraphs are fixed (vetted) text, not written by the AI, so a
    weaker model can never garble them. If the AI wrote one anyway, its own version is kept and not duplicated."""
    parts = ensure_disclaimer(text).rstrip().split("\n\n")
    disclaimer, body = parts[-1], parts[:-1]
    lowered = "\n\n".join(body).lower()
    if "grad-cam" not in lowered:
        body.append(explain_images(facts.get("gradcam_shows_support_for", "malignant"), facts.get("risk_tier")))
    if "asymmetry" not in lowered:
        body.append(ABCDE_NOTE)
    return "\n\n".join(body + [disclaimer])


def _why_empty(response):
    """Pulls out why Gemini returned no text (blocked? ran out of tokens while thinking? ...) for the log."""
    parts = []
    feedback = getattr(response, "prompt_feedback", None)
    if feedback is not None and getattr(feedback, "block_reason", None):
        parts.append(f"prompt blocked: {feedback.block_reason}")
    for candidate in getattr(response, "candidates", None) or []:
        parts.append(f"finish_reason={getattr(candidate, 'finish_reason', None)}")
    usage = getattr(response, "usage_metadata", None)
    if usage is not None:
        parts.append(f"thinking_tokens={getattr(usage, 'thoughts_token_count', None)}, "
                     f"answer_tokens={getattr(usage, 'candidates_token_count', None)}")
    return "; ".join(parts) or "no details returned"


# Tried in order if the main model keeps failing with a temporary error. Edit this list to change the backups.
FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash")
# Backup models are only used if the main model is overloaded or otherwise failing; each gets 2 attempts.
_RETRY_AFTER_SECONDS = (1,)                 # one retry per model (2 attempts), so a busy model fails over quickly
TOTAL_BUDGET_S = 20                         # stop starting new attempts after this many seconds and use the template
_TEMPORARY = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "500", "INTERNAL", "504", "DEADLINE", "overloaded",
              "timed out", "timeout")


def _is_temporary(exc):
    """True for 'try again' errors (overloaded model, rate limit, timeout) as opposed to a bad key or model name."""
    message = str(exc)
    return any(marker.lower() in message.lower() for marker in _TEMPORARY)


def _call_model(client, types, model, facts):
    response = client.models.generate_content(
        model=model, contents=build_prompt(facts),
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.7,
                                           max_output_tokens=MAX_OUTPUT_TOKENS))
    text = (response.text or "").strip()
    if not text:
        raise ValueError(f"empty response ({_why_empty(response)})")
    ok, why = acceptable(text, facts)
    if not ok:
        log.warning("Rejected AI text (first 400 characters): %s", text[:400].replace("\n", " "))
        raise ValueError(f"AI text rejected by the quality check: {why}")
    return text


def generate_summary(facts, api_key="", model="", timeout_s=30, fallback_models=FALLBACK_MODELS):
    """Returns {"text": str, "source": "ai" | "template"}. Temporary errors (503 overloaded, rate limits, timeouts)
    are retried a couple of times, then the fallback model(s) are tried, before the template is used."""
    if not api_key or not model:
        log.warning("Gemini API key or model name not set (GEMINI_API_KEY / GEMINI_MODEL); using the template summary.")
        return {"text": template_summary(facts), "source": "template"}
    try:
        from google import genai
        from google.genai import types

        # The SDK's timeout is in milliseconds.
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
    except Exception as exc:
        log.warning("Could not start the Gemini client (%s); using the template summary.", exc)
        return {"text": template_summary(facts), "source": "template"}

    models = [model] + [m for m in fallback_models if m and m != model]
    started = time.monotonic()
    for name in models:
        for attempt in range(len(_RETRY_AFTER_SECONDS) + 1):
            if time.monotonic() - started > TOTAL_BUDGET_S:
                log.warning("Gemini summary took longer than %ss in total; using the template summary.", TOTAL_BUDGET_S)
                return {"text": template_summary(facts), "source": "template"}
            try:
                text = _call_model(client, types, name, facts)
                if name != model:
                    log.warning("Summary written by fallback model %s.", name)
                return {"text": assemble(text, facts), "source": "ai"}
            except Exception as exc:     # network, quota, bad model name, blocked content ... never break the page
                if _is_temporary(exc) and attempt < len(_RETRY_AFTER_SECONDS):
                    log.warning("Gemini (%s) temporary error (%s); retrying in %ss.", name, exc,
                                _RETRY_AFTER_SECONDS[attempt])
                    time.sleep(_RETRY_AFTER_SECONDS[attempt])
                    continue
                log.warning("Gemini (%s) failed (%s); %s.", name, exc,
                            "trying the next model" if name != models[-1] else "using the template summary")
                break                     # give up on this model (permanent error, or out of retries)
    return {"text": template_summary(facts), "source": "template"}