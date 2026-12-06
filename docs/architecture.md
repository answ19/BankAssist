# BankAssist architecture

BankAssist runs entirely on one local machine. A customer's question is classified, then either answered from an approved FAQ or sent to a human reviewer, who decides what the customer is told. This page describes the design that the code in this repository implements and the evidence behind each design choice.

## 1. System overview

```mermaid
flowchart TD
    C["Customer<br/>customer_app.py or pipeline.py"] --> Q["Customer question"]
    Q --> P["Normalize text and classify<br/>classifier.py: TF-IDF + Logistic Regression"]
    P --> R{"routing.py<br/>confidence at least 0.90<br/>AND approved FAQ exists?"}
    R -->|yes| A["Approved FAQ answer"]
    A --> O{"Ollama step enabled?<br/>ollama_answer.py"}
    O -->|no| S["Answer sent to customer<br/>status: answered"]
    O -->|yes, checks pass| S
    O -->|asks for review or fails a check| H
    O -->|Ollama not reachable| S
    R -->|no| H["Saved as pending_review<br/>with the reason"]
    H --> V["Staff review<br/>review_app.py or review_cli.py"]
    V --> D{"Reviewer decision"}
    D -->|approve| F["Approved FAQ answer becomes final"]
    D -->|edit| F2["Reviewer's own answer becomes final"]
    D -->|reject| F3["Referral message, no answer"]
    F --> L["Customer checks request number<br/>customer_app.py: Check my request"]
    F2 --> L
    F3 --> L
    S --> DB[("SQLite: bankassist.db<br/>faqs, requests, reviews")]
    H --> DB
    D --> DB
```

Two rules decide whether a question is answered automatically. Both must hold:

1. The classifier's confidence in its predicted intent is at least **0.90** (default; override with `BANKASSIST_CONFIDENCE_THRESHOLD`).
2. An **approved** FAQ exists for the predicted intent.

Anything else goes to a human. No answer is ever produced by a language model alone: the optional Ollama step only rewords an approved FAQ answer.

## 2. Components

| Component | Files | Responsibility |
|---|---|---|
| Data preparation | `preprocess_data.py`, `data/processed/` | Remove duplicates, create the shared 7,999 / 2,000 train and validation split and the label mapping for 77 intents |
| Classifier | `classifier.py`, `train_baseline.py` | TF-IDF + Logistic Regression; returns predicted intent, confidence score, top guesses, model name and runtime. The model file `models/baseline.joblib` is not committed; `python classifier.py` rebuilds it |
| Deep model (evaluated, not deployed) | `train_distilbert.py`, `distilbert_classifier.py`, `notebooks/` | DistilBERT comparison on the same split |
| Routing | `routing.py` | Applies the two rules, saves every request with the reason it was escalated |
| FAQ store and request log | `database.py`, `setup_database.py`, `data/faq/faq_drafts.csv` | SQLite tables `faqs`, `requests`, `reviews`; only approved FAQs are ever retrieved |
| Wording step (optional) | `ollama_answer.py`, `docs/prompt_templates.md` | Local Ollama model (`qwen2.5:3b`) rewords an approved answer; code checks reject replies that add numbers or promises |
| Customer interface | `customer_app.py`, `pipeline.py` | Ask a question, see the answer or a request number, and later check the reviewer's answer |
| Staff interface | `review_app.py`, `review_cli.py` | Show pending requests with the held-back FAQ and the reason; approve, edit or reject |
| Evaluation | `evaluation.py`, `coverage_analysis.py`, `baseline_evaluation.py`, `run_ollama_test.py` | Metrics, confidence and coverage curves, Ollama wording test |

## 3. Request life cycle

```mermaid
stateDiagram-v2
    [*] --> answered: confidence ok and approved FAQ
    [*] --> pending_review: low confidence, no approved FAQ, or failed Ollama check
    pending_review --> approved: reviewer approves
    pending_review --> edited: reviewer writes the answer
    pending_review --> rejected: reviewer rejects
    answered --> [*]
    approved --> [*]
    edited --> [*]
    rejected --> [*]
```

Each reviewer decision is stored in the `reviews` table with the final response, optional corrected intent, notes and a timestamp. A correction is a record only. **It does not retrain the classifier.**

## 4. Design decisions and evidence

| Decision | Reason | Evidence |
|---|---|---|
| The classifier, not the language model, supplies the 0.90 score | A small model's self-reported confidence is not a validated probability | Ollama as an intent classifier scored 54.55% on a 77-question sample against 89.61% for the baseline on the same sample (`docs/ollama_trial.md`) |
| Deploy TF-IDF + Logistic Regression, evaluate DistilBERT separately | Light to install and run, and very precise at the threshold | Validation accuracy 88.25% vs 90.95%. At 0.90 the baseline's confident predictions are 99.40% accurate (831 of 2,000 questions) against 96.22% for DistilBERT (1,798 questions) (`docs/coverage_validation.md`) |
| Require an approved FAQ as well as confidence | A confident intent with no reviewed answer must not be answered | With 72 of 77 FAQs approved, the baseline answers 773 of 2,000 validation questions automatically (38.65%), 768 of them with the correct intent. With 6 approved it was 71 (3.55%) |
| Ollama is optional and off by default | In the recorded test it added little to the approved text | 18 of 20 questions behaved as expected, no unsafe replies, about 4.5 s per answer (`docs/ollama_answer_test.md`) |
| Human review before a doubtful answer | Wrong banking answers are costly | Every escalated request keeps the held-back FAQ and the reason for the reviewer |
| Local SQLite | One machine, no accounts or network services needed | Three tables, `bankassist.db` is not committed |

## 5. Limits and assumptions

- FAQ answers are demonstration text drafted for the course, not real bank policy. Approvals record who agreed to use each one in the demo, and `docs/faq_review.md` lists the checklist and the five held-back entries.
- Intent confidence measures confidence in the intent, not the correctness of a written answer.
- Single questions only: no conversation memory, English only, no account access, no transactions.
- The request lookup uses a request number with no login. Anyone who guesses a number can see that reply. A real deployment needs customer authentication.
- Reviewer identity is not stored.
- The official BANKING77 test set has not been used; all results are validation results.
- The Ollama test uses six intents with the intent fixed, so it tests the prompt and checks, not the classifier.
