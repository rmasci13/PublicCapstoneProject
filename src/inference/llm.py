"""The plain-language summary. Django-free. Sends ONLY a few numbers and the entered age/sex/location to the model
(never the image). If there is no API key / model name set, or the call fails or is blocked, a fixed template is used
instead, so the page always has a summary. A disclaimer and a short ABCDE-checklist paragraph are always present: the LLM is told to write them, and if its
text lacks either, the standard versions below are added."""

import json
import logging
import re

log = logging.getLogger(__name__)

MAX_OUTPUT_TOKENS = 4096   # generous: some models spend part of this on hidden 'thinking' before the visible answer

DISCLAIMER = (
    "This application is a research prototype meant to support early awareness and better health decisions. It is "
    "not a medical diagnostic tool, it is not perfect, and it can be wrong in either direction. It is not a "
    "substitute for evaluation by a dermatologist. If you have any concern about a skin lesion, please follow up "
    "with a dermatologist, especially if it is changing, growing, bleeding, itching or painful.")

ABCDE_NOTE = (
    "Doctors often use the ABCDE checklist when looking at a mole or spot: Asymmetry (one half does not match the "
    "other), Border (edges that are uneven, ragged or blurry), Color (more than one color or uneven shades), "
    "Diameter (larger than about 6 millimeters, roughly the size of a pencil eraser), and Evolving (any change in "
    "size, shape, color or symptoms over time). The model does not measure these directly, so you can use the list "
    "yourself alongside the result. If a spot matches any of them, it is worth having a dermatologist look at it.")


def explain_images(target):
    """target: 'malignant' or 'benign' - the class the model predicted, which Grad-CAM explains."""
    return ("The two pictures are there to help you see why the model scored the image the way it did, but they are "
            "not perfect and can highlight areas that are not meaningful. In the Grad-CAM picture, warmer-coloured "
            f"areas are the parts of the image that most supported the model's {target} prediction. In the LIME "
            "picture, green areas pushed the score toward malignant and red areas pushed it toward benign.")


SYSTEM_PROMPT = """You write a short plain-language explanation of the output of a skin-lesion screening prototype \
for a member of the public. Use only the facts supplied.

Rules:
- Never state or imply a diagnosis, never say the person does or does not have cancer, and never recommend \
treatments or medications.
- Write the model score in digits exactly as given in model_score_text (for example 0.47). NEVER spell numbers or \
decimals out in words (no "zero point four seven").
- The score is a number from 0 to 1 that is NOT a percentage chance of cancer and is NOT a measure of how confident the \
model is. Higher means the image has more features the model links to malignant lesions. Say this once, briefly.
- Explain the risk tier in everyday words. For moderate, say the model is unsure. For lower, say this does not rule \
out a problem.
- Explain the two pictures: in the Grad-CAM picture the warmer-coloured areas most supported the class the model \
predicted (gradcam_shows_support_for says whether that is malignant or benign); in the LIME picture green areas pushed \
the score toward malignant and red areas pushed it toward benign. Say they aim to clarify why the model decided what \
it did, but they are not perfect and can highlight areas that are not meaningful.
- After the pictures, add a short paragraph about the ABCDE checklist doctors use for moles and spots: Asymmetry, \
Border, Color, Diameter (about 6 millimeters or larger) and Evolving (any change over time), each with a few words \
of explanation. Say the model does not measure these directly, that the person can use the list alongside the \
result, and that a spot matching any of them is worth showing to a dermatologist.
- Finish with a disclaimer: this application is not a medical diagnostic tool and is not perfect; it is meant for \
early detection and to promote better health decisions; it is not a substitute for evaluation by a dermatologist; \
encourage following up with a dermatologist about any concern.
- Calm, kind, plain language at about an 8th grade reading level. Four short paragraphs separated by a blank line \
(the result, the pictures, the ABCDE checklist, the disclaimer). No markdown, no lists, no headings. Do not begin with "Your". Do not \
call this a "prototype generated" anything; just talk about the model and the result.

Follow the structure and tone of this example, changing only what the facts require:

The model gave this image a score of 0.47 on a scale from 0 to 1. This is not a percentage chance of cancer; it is a \
score where higher numbers mean the image has more features the model links to malignant lesions. A score of 0.47 \
falls in the middle range, which means the model is unsure and could go either way, so this result is not very \
informative on its own.

The two pictures are there to help show why the model scored the image this way. In the Grad-CAM picture, the \
warmer-coloured areas are the parts of the image that most supported the model's benign prediction. In the LIME \
picture, green areas pushed the score toward malignant and red areas pushed it toward benign. These pictures aim to \
clarify the model's decision, but they are not perfect and can highlight areas that are not meaningful.

Doctors often use the ABCDE checklist when looking at a mole or spot: Asymmetry (one half does not match the \
other), Border (edges that are uneven, ragged or blurry), Color (more than one color or uneven shades), Diameter \
(larger than about 6 millimeters), and Evolving (any change in size, shape, color or symptoms over time). The model \
does not measure these directly, so you can use the list yourself alongside the result. If a spot matches any of \
them, it is worth having a dermatologist look at it.

This application is not a medical diagnostic tool and it is not perfect. It is meant to support early detection and \
better health decisions, and it is not a substitute for evaluation by a dermatologist. If you have any concern about \
a skin lesion, please follow up with a dermatologist."""


def prompt_facts(facts):
    """What the LLM sees. The score is pre-formatted so the model copies the digits instead of rewriting them."""
    return {"model_score_text": f"{facts['model_score']:.2f}", "risk_tier": facts["risk_tier"],
            "risk_label": facts["risk_label"],
            "gradcam_shows_support_for": facts.get("gradcam_shows_support_for", "malignant"),
            "age": facts.get("age"), "sex": facts.get("sex"), "lesion_location": facts.get("site")}


def build_prompt(facts):
    return ("Facts about this one result (JSON):\n" + json.dumps(prompt_facts(facts), indent=2) +
            "\n\nWrite the explanation now, following the rules and the example.")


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
    first = (f"The model's score for this image is {score:.2f} on a scale from 0 to 1. This is not a percentage "
             f"chance of cancer. The score {meaning} The model also considers the age, sex and lesion location "
             f"you entered, although the image matters most.")
    return "\n\n".join([first, explain_images(facts.get("gradcam_shows_support_for", "malignant")), ABCDE_NOTE,
                      DISCLAIMER])


def ensure_disclaimer(text):
    lowered = text.lower()
    if "dermatologist" in lowered and "diagnos" in lowered:
        return text
    return text.rstrip() + "\n\n" + DISCLAIMER


def ensure_abcde(text):
    """If the AI text did not cover the ABCDE checklist, insert the standard paragraph just before the last
    paragraph (the disclaimer)."""
    if "asymmetry" in text.lower():
        return text
    parts = text.rstrip().split("\n\n")
    return "\n\n".join(parts[:-1] + [ABCDE_NOTE, parts[-1]])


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


def generate_summary(facts, api_key="", model="", timeout_s=20):
    """Returns {"text": str, "source": "ai" | "template"}."""
    if not api_key or not model:
        log.warning("Gemini API key or model name not set (GEMINI_API_KEY / GEMINI_MODEL); using the template summary.")
        return {"text": template_summary(facts), "source": "template"}
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        response = client.models.generate_content(
            model=model, contents=build_prompt(facts),
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.3,
                                               max_output_tokens=MAX_OUTPUT_TOKENS))
        text = (response.text or "").strip()
        if not text:
            raise ValueError(f"empty response ({_why_empty(response)})")
        ok, why = acceptable(text, facts)
        if not ok:
            log.warning("Rejected AI text (first 400 characters): %s", text[:400].replace("\n", " "))
            raise ValueError(f"AI text rejected by the quality check: {why}")
        return {"text": ensure_abcde(ensure_disclaimer(text)), "source": "ai"}
    except Exception as exc:     # network, quota, bad model name, blocked content ... never break the page
        log.warning("Gemini summary failed (%s); using the template summary.", exc)
        return {"text": template_summary(facts), "source": "template"}