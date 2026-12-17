import os
import sys
import argparse

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

# ----------------------------------------------------------------------
# Config (must match the training notebook)
# ----------------------------------------------------------------------
MODEL_NAME      = "distilbert-base-uncased"
MAX_LENGTH      = 128
MODEL_DIR       = os.path.expanduser("~/review_model")   # folder with best_model.pt + tokenizer
WEIGHTS         = os.path.join(MODEL_DIR, "best_model.pt")
REPLY_THRESHOLD = 0.5                                     # balanced operating point


# ----------------------------------------------------------------------
# Model definition (identical to the training notebook)
# ----------------------------------------------------------------------
class MultiTaskReviewModel(nn.Module):
    """Shared DistilBERT encoder with two heads: stars (5-class) and reply (binary)."""

    def __init__(self, model_name=MODEL_NAME, num_stars=5, dropout=0.3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.star_head  = nn.Linear(hidden, num_stars)
        self.reply_head = nn.Linear(hidden, 1)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = self.dropout(out.last_hidden_state[:, 0])   # [CLS] representation
        return self.star_head(cls), self.reply_head(cls).squeeze(-1)


# ----------------------------------------------------------------------
# Load tokenizer, model, and weights from disk (once, at import time)
# ----------------------------------------------------------------------
def _select_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


device = _select_device()

if not os.path.exists(WEIGHTS):
    raise FileNotFoundError(
        f"Could not find trained weights at {WEIGHTS}. "
        f"Make sure the training notebook saved best_model.pt to {MODEL_DIR}."
    )

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)   # standard DistilBERT tokenizer (unchanged by training)
model = MultiTaskReviewModel().to(device)
model.load_state_dict(torch.load(WEIGHTS, map_location=device))
model.eval()


# ----------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------
@torch.no_grad()
def predict(text: str) -> dict:
    """Predict star rating and developer-reply likelihood for one review."""
    enc = tokenizer(
        text, truncation=True, padding="max_length",
        max_length=MAX_LENGTH, return_tensors="pt",
    ).to(device)

    star_logits, reply_logit = model(enc["input_ids"], enc["attention_mask"])

    star = int(star_logits.argmax(1).item()) + 1          # map class 0..4 back to 1..5
    reply_prob = torch.sigmoid(reply_logit).item()

    return {
        "stars": star,
        "reply_probability": round(reply_prob, 3),
        "developer_will_reply": bool(reply_prob >= REPLY_THRESHOLD),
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
    print(f"Model loaded from {WEIGHTS} (device: {device})\n")
    for s in samples:
        print(f"Review: {s}")
        print("Prediction:", predict(s), "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict star rating and developer reply from a review.")
    parser.add_argument("text", nargs="*", help="Review text to classify. If omitted, a demo runs.")
    args = parser.parse_args()

    if args.text:
        review = " ".join(args.text)
        print(f"Review: {review}")
        print("Prediction:", predict(review))
    else:
        _run_demo()