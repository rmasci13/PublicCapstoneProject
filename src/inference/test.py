import os, logging
logging.basicConfig(level=logging.INFO)
from llm import generate_summary


facts = {"model_score": 0.47, "risk_tier": "moderate", "risk_label": "Moderate risk / uncertain",
         "gradcam_shows_support_for": "benign", "age": 55, "sex": "male", "site": "back"}

out = generate_summary(facts, api_key=os.environ.get("GEMINI_API_KEY", ""), model=os.environ.get("GEMINI_MODEL", ""))
print(out["source"])
print(out["text"])