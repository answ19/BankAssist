# BankAssist

A local banking customer-support prototype developed by Team TriNova
for CECS 551 — Advanced Artificial Intelligence.

## Project Overview

BankAssist identifies the intent of a banking question and retrieves
an approved FAQ answer. Questions that do not meet the confidence
threshold, or lack an approved FAQ, are sent for human review.

Workflow:
Customer query → preprocessing → intent classification →
confidence and FAQ checks → automatic response or human review.

The prototype does not access bank accounts or perform transactions.

## Team

| Member | Main Responsibility |
|---|---|
| Anuja Sawant | Preprocessing, shared splits, baseline comparison and integration |
| Suraj Papanna | Dataset exploration and DistilBERT experiments |
| Sakshi Tejwani | Architecture, FAQ content and Ollama workflow |
| Kashish Jethmalani | SQLite, routing, human-review tools and evaluation |

All members contribute to code, documentation and peer review.

## Current Status

Phase 4 — Final Implementation and Evaluation.

Completed:
- Dataset inspection, preprocessing and shared data splits.
- EDA notebook, figures and summary.
- TF-IDF + Logistic Regression baseline.
- DistilBERT pilot and full training experiment.
- SQLite storage and confidence-based routing.
- Human-review interfaces in Streamlit and the terminal.
- Customer screen with request lookup.
- Local Ollama trials and evaluation scripts.
- Confidence and coverage analysis with figures.
- One-time evaluation of the frozen baseline on the official test set.

The current application uses the TF-IDF baseline.
DistilBERT is evaluated separately as a candidate replacement.

## Dataset

BANKING77:
https://github.com/PolyAI-LDN/task-specific-datasets

- Original training records: 10,003.
- Records after removing four duplicate copies: 9,999.
- Shared training split: 7,999.
- Shared validation split: 2,000.
- Intent classes: 77.

- Official test set: 3,080 questions (40 per intent).

The official test set was used once, for the final evaluation of the
frozen baseline. All models use the same saved splits and label mapping.

## Validation Results

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Selected TF-IDF + Logistic Regression | 88.25% | 88.30% |
| DistilBERT | 90.95% | 91.25% |

These are validation results, not official test-set results.

Details:
- `docs/baseline_results.md`
- `docs/distilbert_results.md`

## Official Test Results

The selected TF-IDF + Logistic Regression model was frozen, checked against
its saved validation predictions, and run once on the official test set.

| Measure | Result |
|---|---:|
| Accuracy | 88.77% |
| Macro-F1 | 88.76% |
| Expected calibration error (10 bins) | 0.1225 |

At the 0.90 threshold with 72 approved FAQs, 1,236 of 3,080 test questions
(40.13%) are answered automatically, and 1,230 of those (99.51%) have the
correct intent. The other 1,844 questions go to human review.

Details:
- `docs/test_results.md` — metrics, routing, errors and run details
- `docs/coverage_test.md` and `docs/coverage_validation.md` — coverage and
  accuracy at each threshold
- `figures/` — coverage and reliability plots

## Response and Review Policy

An automatic response requires:
1. Intent confidence of at least 0.90.
2. An approved FAQ for the predicted intent.

Otherwise, the request goes to human review.

Seventy-two FAQs are currently approved for the demonstration: six approved by
Kashish Jethmalani on 2026-11-09 and sixty-six more approved at Sakshi Tejwani's
request on 2026-12-06 after a checklist review. Their text was drafted with Claude
for the course demo and is not real bank policy. Five drafts are held back.
The decisions and reasons are in `docs/faq_review.md`.

Ollama (`qwen2.5:3b`) can optionally phrase an approved FAQ answer.
It is disabled by default. Intent confidence does not measure
the factual correctness of an answer.

## Local Setup

Use Python 3.12 (the version this README was tested with). Activate your
Python environment, then install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Train the baseline if its local model file is unavailable:

```powershell
python classifier.py
```

Create or update the FAQ database:

```powershell
python setup_database.py
```

## Run the Application

Classify and route a question:

```powershell
python pipeline.py "My card has not arrived"
```

Optionally enable Ollama, with Ollama running locally
and `qwen2.5:3b` already downloaded:

```powershell
python pipeline.py --ollama "My card has not arrived"
```

Questions to try in a demonstration (TF-IDF baseline, 72 approved FAQs):

| Question | Expected result |
|---|---|
| `I want to activate the card.` | answered (`activate_my_card`, confidence 0.98) |
| `Is there a way to track the new card you sent me?` | answered (`card_arrival`, confidence 1.00) |
| `Why was I charged twice for the same thing?` | answered (`transaction_charged_twice`, 0.99) |
| `Is it possible to change my PIN?` | answered (`change_pin`, 0.99) |
| `My card has not arrived` | pending_review (confidence 0.58 is below 0.90) |
| `How do I top up my account with a cheque?` | pending_review (confident, but this FAQ is deliberately held back) |
| `What is the best pizza in town?` | pending_review (confidence 0.13) |

Requests in `pending_review` appear in the review screen, where a reviewer
approves, edits or rejects the answer. The database file `bankassist.db`
is created locally and is not committed.

Run the customer screen and the staff review screen side by side (two terminals,
same database). Customers whose question goes to staff get a request number and
can check it later in the "Check my request" tab:

```powershell
python -m streamlit run customer_app.py --server.port 8501
python -m streamlit run review_app.py --server.port 8502
```

The design is in `docs/architecture.md`.

Review pending requests using either interface:

```powershell
python -m streamlit run review_app.py
```

```powershell
python review_cli.py
```

## Ollama Answer Step and Test

Prerequisites: install Ollama (https://ollama.com), start it, then download the model:

```powershell
ollama pull qwen2.5:3b
```

The prompt and safety checks are in `ollama_answer.py`.
To run the 20-question test (roughly 2 minutes with the recorded timings; it needs Ollama running):

```powershell
python run_ollama_test.py
```

It writes `results/ollama_answer_test.csv` and `docs/ollama_answer_test.md`.
Use `--model` to try another model. The recorded run (`qwen2.5:3b`, 2026-11-04)
behaved as expected on 18 of 20 questions, with a mean of 4.5 seconds per
question and no unsafe replies. Ollama answers are checked by hand; the script
only records whether the model answered or asked for review.
If Ollama is not running, `pipeline.py --ollama` uses the approved FAQ text
unchanged and prints a note.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Some deep-model tests require the additional dependencies
in `requirements-deep.txt`.

## Evaluation

Reproduce the reported coverage and calibration tables and plots from
the saved predictions. These commands do not retrain or rerun the models:

```powershell
python coverage_analysis.py
python coverage_analysis.py --split test --predictions "Selected TF-IDF + LR=results/baseline_test_predictions.csv"
```

### Optional: Rerun official test inference

The official test predictions are already included in the repository.
`python final_test_evaluation.py --download` uses the saved baseline model
and stops if the test predictions already exist. You do not need to rerun
inference to reproduce the coverage and calibration results above.

## DistilBERT Experiment

Use a separate environment or Colab GPU runtime:

```powershell
python -m pip install -r requirements.txt -r requirements-deep.txt
python train_distilbert.py --epochs 8
```

Eight epochs match the recorded full-run configuration.
New runs may differ across hardware and software environments.

Model binaries are excluded from Git and must be retained
locally or rebuilt.

## Project Structure

- `data/` — raw data, shared splits, labels and FAQ content.
- `notebooks/` — EDA and Colab experiment notebooks.
- `results/` — predictions, figures and experiment summaries.
- `docs/` — architecture, implementation notes, evaluation and demonstrations.
- `tests/` — automated tests.
- Root Python files — preprocessing, models, routing and review tools.

## Working Guidelines

- Use the shared splits and original intent labels.
- Fit learned preprocessing only on training data.
- Keep the official test set reserved for final evaluation.
- Distinguish experiments from the deployed application workflow.
- Report measured results with their limitations.
