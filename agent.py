"""
agent.py
Standalone OpenAI-based agent for app-review analysis.

Given a review text, the agent predicts:
    1. stars                 (1-5)
    2. developer_will_reply  (true/false)

It uses OpenAI's API with few-shot in-context learning: a small set of
labeled examples (exported from the training notebook to a JSON file) is
placed in the prompt. The model's weights are NOT updated — it infers the
pattern from the examples at inference time.

Requirements:
    pip install openai
    export OPENAI_API_KEY="sk-..."      # the agent reads the key from the env

Usage:
    # Built-in demo:
    python agent.py

    # Predict a single review:
    python agent.py "The app crashes on startup, please fix"
"""

import os
import sys
import json
import argparse

from dotenv import load_dotenv
from openai import OpenAI

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
OPENAI_MODEL  = "gpt-4o-mini"                                  # swap for "gpt-4o" if desired
FEWSHOT_PATH  = os.path.expanduser("~/review_model/fewshot_examples.json")

SYSTEM_PROMPT = """You are an expert at analyzing app-store reviews.
For the given review, predict two things:
1. "stars": the star rating the reviewer most likely gave, an integer from 1 to 5.
2. "developer_will_reply": whether the developer is likely to reply to this review (true or false).
Use the provided examples to learn the pattern of when developers reply.
Respond with ONLY a JSON object with exactly these two keys."""


# ----------------------------------------------------------------------
# Load few-shot examples (the agent's "memory") and build the prompt turns
# ----------------------------------------------------------------------
def _load_fewshot(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Few-shot examples not found at {path}. "
            f"Run the export cell in the training notebook to create it."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_fewshot_messages(examples):
    """Turn the labeled examples into alternating user/assistant turns."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in examples:
        msgs.append({"role": "user", "content": f"Review: {ex['text']}"})
        msgs.append({"role": "assistant",
                     "content": json.dumps({"stars": ex["stars"],
                                            "developer_will_reply": ex["reply"]})})
    return msgs



load_dotenv()
if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError(
        "OPENAI_API_KEY is not set. Create a .env file next to this script with:\n"
        "    OPENAI_API_KEY=sk-...your-key...\n"
        "and make sure .env is listed in .gitignore."
    )

# Build everything once at import time
_client       = OpenAI()                       # reads OPENAI_API_KEY from the environment
_FEWSHOT      = _load_fewshot(FEWSHOT_PATH)
_FEWSHOT_MSGS = _build_fewshot_messages(_FEWSHOT)


# ----------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------
def predict_with_openai(text: str) -> dict:
    """Few-shot prediction of stars + developer reply for one review."""
    messages = _FEWSHOT_MSGS + [{"role": "user", "content": f"Review: {text}"}]
    resp = _client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        response_format={"type": "json_object"},   # force valid JSON
        temperature=0,                              # deterministic
    )
    data = json.loads(resp.choices[0].message.content)
    return {
        "stars": int(data["stars"]),
        "developer_will_reply": bool(data["developer_will_reply"]),
    }


# ----------------------------------------------------------------------
# Command-line entry point
# ----------------------------------------------------------------------
def _run_demo():
    samples = [
        "This app keeps crashing every time I open it. Total waste of time.",
        "Amazing update! Works perfectly now, thanks for the quick fix.",
        "It's okay but the premium version is way too expensive.",
    ]
    print(f"Agent ready: model={OPENAI_MODEL}, {len(_FEWSHOT)} few-shot examples\n")
    for s in samples:
        print(f"Review: {s}")
        print("Prediction:", predict_with_openai(s), "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OpenAI agent: predict star rating and developer reply.")
    parser.add_argument("text", nargs="*", help="Review text. If omitted, a demo runs.")
    args = parser.parse_args()

    if args.text:
        review = " ".join(args.text)
        print(f"Review: {review}")
        print("Prediction:", predict_with_openai(review))
    else:
        _run_demo()