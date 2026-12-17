# App Review Classifier — Star Rating & Developer Reply Prediction

This project predicts two things from the text of an app-store review:

1. **Star rating** (1–5) — a multi-class classification task.
2. **Developer reply** (yes/no) — whether the developer is likely to reply.

It implements **two approaches** and compares them:

- **Part A — a fine-tuned DistilBERT model** (trained in PyTorch, multi-task with two heads).
- **Part B — an OpenAI agent** that performs the same task via the OpenAI API using few-shot in-context learning (no training).

---

## Project structure

```
.
├── notebook.ipynb        # Full report: training, evaluation, baseline, comparison, plots
├── inference.py          # CLI predictor using the trained DistilBERT model
├── agent.py              # CLI predictor using the OpenAI agent (few-shot)
├── api.py                # REST API (one route) serving the trained model
├── requirements.txt      # Python dependencies
├── .gitignore            # Excludes .env and other local files
└── .env                  # (not committed) holds OPENAI_API_KEY for the agent
```

The trained model artifacts are saved separately (created by the notebook):

```
~/review_model/
├── best_model.pt             # trained DistilBERT weights
└── fewshot_examples.json     # few-shot examples used by the agent
```

---

## Setup

Requires Python 3.9+.

```bash
pip install -r requirements.txt
```

For Part B (the OpenAI agent), create a `.env` file in the project folder:

```
OPENAI_API_KEY=sk-...your-key...
```

`.env` is listed in `.gitignore` and must never be committed.

---

## Usage

### 1. Train and evaluate (the report)
Open `notebook.ipynb` and run all cells top to bottom. It loads the data, trains
the DistilBERT model, evaluates it, compares against a classical baseline and the
OpenAI agent, and saves all plots. The notebook itself is the report.

### 2. Predict with the trained model (CLI)
```bash
python3 inference.py "This app keeps crashing, please fix"
# or run the built-in demo:
python3 inference.py
```

### 3. Predict with the OpenAI agent (CLI)
```bash
python3 agent.py "This app keeps crashing, please fix"
```
Reads the API key from `.env`.

### 4. REST API
```bash
python3 api.py
```
Starts a server at `http://127.0.0.1:8000`. Predict with:
```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     --data '{"text": "This app keeps crashing, please fix"}'
```
Response:
```json
{"stars": 1, "reply_probability": 0.76, "developer_will_reply": true}
```

---

## Results (test set)

| Metric | DistilBERT (trained) | OpenAI agent (few-shot) |
|---|---|---|
| Star accuracy | 0.55 | 0.54 |
| Star off-by-one | 0.86 | 0.92 |
| Reply accuracy | 0.61 | 0.61 |
| Reply F1 | 0.67 | 0.64 |

**Key takeaway:** the trained specialist model and the general-purpose LLM are
closely matched on star rating, while the trained model holds a small edge on the
data-specific reply task. The reply signal is inherently weak in the text, which
limits both approaches.

---

## Notes
- Both tasks are modeled jointly: a shared DistilBERT encoder with two task-specific heads.
- Stars are ordinal, so we report off-by-one accuracy and MAE in addition to exact accuracy.
- The validation set (named `val` in the code) is also called the **dev set**.
- The implementation uses PyTorch only for the trained model, as required.
