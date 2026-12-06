# Phase 4 live demonstration script

About 8 to 10 minutes. Expected results below were checked on the TF-IDF baseline with the 72 approved FAQs (`docs/faq_review.md`). Confidence values can differ by a point or two if the model is retrained with a different library version. The Ollama steps depend on the demo laptop and must be rehearsed there.

## Before the demo (10 minutes earlier)

1. `git pull`, activate the Python environment, `python -m pip install -r requirements.txt`.
2. `python classifier.py` (only if `models/baseline.joblib` is missing).
3. Start with an empty request log so the numbers are clean: delete `bankassist.db`, then run `python setup_database.py`. It should report 72 of 77 intents approved.
4. Optional Ollama: start Ollama and run `ollama pull qwen2.5:3b`. Run `python pipeline.py --ollama "I want to activate the card."` once so the model is loaded into memory.
5. Open two terminals in the repository folder:
   - `python -m streamlit run customer_app.py --server.port 8501`
   - `python -m streamlit run review_app.py --server.port 8502`
6. Open `http://localhost:8501` (customer) and `http://localhost:8502` (staff) in two browser windows.
7. Open `docs/architecture.md` and `figures/coverage_validation.png` in tabs.

## Script

Request numbers below assume an empty request log (preparation step 3). If the log is not empty, use the numbers the customer screen shows.

| Step | Do | Say | Expected |
|---|---|---|---|
| 1 | Show the diagram in `docs/architecture.md` | A question is classified, then answered from an approved FAQ or sent to a person. Two rules must both hold: confidence at least 0.90, and an approved FAQ exists. | |
| 2 | Customer screen: ask `I want to activate the card.` | Confident and an approved FAQ exists, so it answers automatically. | Green answer about activating the card in the app. Open "How BankAssist decided": `activate_my_card`, about 0.98 |
| 3 | Ask `Is it possible to change my PIN?` | Another approved topic. | Answered, `change_pin`, about 0.99 |
| 4 | Ask `My card has not arrived` | The classifier is not sure enough, so BankAssist does not guess. | Yellow message with a **request number**. Intent `card_arrival`, confidence about 0.58 |
| 5 | Ask `How do I top up my account with a cheque?` | Very confident, but this topic's FAQ is deliberately held back, so a person must answer. | Request number. "Why it went to staff: no approved FAQ for top_up_by_cash_or_cheque" (held back on purpose, see `docs/faq_review.md`) |
| 6 | Ask `What is the best pizza in town?` | Out-of-scope questions are never answered by the system. | Request number. Confidence about 0.13, far below 0.90, so it goes to staff |
| 7 | Staff screen (port 8502): open the requests one by one | The reviewer sees the question, the prediction, the reason, and the approved FAQ that was held back. | Pending list with 3 requests. Reasons shown for each |
| 8 | Request 3 (card not arrived): choose **Approve**, submit | Approving sends the approved FAQ answer. | "Request #3 saved as approved." |
| 9 | Request 4 (cheque top-up): choose **Edit**, type a short answer such as "You can top up by cheque in the app. Support can help if you get stuck.", submit | The reviewer writes the answer when no approved FAQ exists. | Saved as edited |
| 10 | Request 5 (pizza): choose **Reject**, type "Sorry, we can only help with banking questions.", submit | Rejecting records that no answer should be given. | Saved as rejected |
| 11 | Customer screen, tab "Check my request": check numbers 3, 4 and 5 | The loop is closed: the customer sees the staff decision. | Approved FAQ text, the edited text, the rejection message |
| 12 | Optional: tick the Ollama checkbox and ask `I want to activate the card.` again | The local model rewords the approved answer. Code checks block any reply that adds numbers or promises, and the model can ask for review. | Similar answer, noticeably slower. Recorded mean was 4.5 s per answer. If Ollama is down, the approved text is used and nothing breaks |
| 13 | Terminal: `python evaluation.py` | Metrics are computed from what was just logged. | Escalation rate, approval, edit and rejection rates, timings |
| 14 | Show `figures/coverage_validation.png` and the table in `docs/coverage_validation.md` | At 0.90 the baseline is 99.40% accurate on its confident predictions. With 72 approved FAQs it answers 773 of 2,000 validation questions automatically, 768 with the right intent. The other 5 get a neighbouring topic's answer, which is why uncertain questions still go to staff. | |
| 15 | Terminal: `python -m unittest discover -s tests` | The workflow is covered by automated tests. | `OK` |

## If something goes wrong

- **Streamlit port already in use:** change the number after `--server.port`.
- **"No trained model" message:** run `python classifier.py`.
- **Ollama does not respond:** untick the checkbox, or say that the fallback is designed for this and continue.
- **Customer app will not start:** use `python pipeline.py "your question"` and `python review_cli.py` instead.
- **A question gives a different result than the table:** explain that the model is statistical, and show the reason text in "How BankAssist decided".

## Points to say if asked

- Confidence measures the intent, not whether an answer is correct.
- Corrections are recorded, not used to retrain the model.
- FAQ answers are demonstration text, not real bank policy.
- The request-number lookup has no login, which a real system would need.
- DistilBERT is more accurate overall (90.95% against 88.25%) but less precise at the 0.90 threshold (96.22% against 99.40%), so the baseline is deployed and DistilBERT is evaluated separately.
