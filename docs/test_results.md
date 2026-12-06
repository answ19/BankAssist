# Official test results: selected TF-IDF + Logistic Regression

Run 2026-11-30 with `python final_test_evaluation.py`. Official BANKING77 test file (`data/raw/test.csv`, 3,080 questions, sha256 `d12d6e3bc4c3`, from https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv). The test set was not used for training, model selection or threshold choice.

Frozen model: `models/baseline.joblib` (sha256 `badef7d86e24`), ngram_range=(1, 1), C=10.0, sublinear_tf=True. Before testing, it reproduced all 2,000 saved validation predictions exactly. Environment: Python 3.14.2, scikit-learn 1.9.1, Intel64 Family 6 Model 189 Stepping 1, GenuineIntel.

Test questions whose normalized text also appears in the development train or validation split: 7. They are kept, so the official test set is used unchanged.

## Classification

| Measure | Result |
|---|---:|
| Accuracy | 88.77% |
| Macro-F1 | 88.76% |
| Weighted-F1 | 88.76% |
| Expected calibration error (10 bins) | 0.1225 |

## Routing at threshold 0.90

Ollama wording checks not run. The FAQ rows are replays of the saved test predictions, so they change only when the FAQ approvals change; the model is not run again.

| Rule | FAQ snapshot | Eligible | Coverage | Correct | Errors | Accuracy |
|---|---|---:|---:|---:|---:|---:|
| Confidence only | not applied | 1,318 | 42.79% | 1,312 | 6 | 99.54% |
| Confidence and approved FAQ | 6 of 77 approved (2026-11-09) | 105 | 3.41% | 105 | 0 | 100.00% |
| Confidence and approved FAQ | 72 of 77 approved (2026-12-06, final) | 1,236 | 40.13% | 1,230 | 6 | 99.51% |

The final-snapshot replay, with its six errors, is in `docs/coverage_test.md`.

## Lowest per-class F1

| Intent | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| pending_transfer | 71.79% | 70.00% | 70.89% | 40 |
| balance_not_updated_after_bank_transfer | 70.73% | 72.50% | 71.60% | 40 |
| top_up_failed | 72.50% | 72.50% | 72.50% | 40 |
| card_not_working | 66.67% | 85.00% | 74.73% | 40 |
| why_verify_identity | 83.33% | 75.00% | 78.95% | 40 |
| top_up_reverted | 78.05% | 80.00% | 79.01% | 40 |
| verify_my_identity | 78.05% | 80.00% | 79.01% | 40 |
| virtual_card_not_working | 96.43% | 67.50% | 79.41% | 40 |
| topping_up_by_card | 86.11% | 77.50% | 81.58% | 40 |
| declined_card_payment | 75.00% | 90.00% | 81.82% | 40 |

## Most frequent confusions

| True intent | Predicted intent | Count |
|---|---|---:|
| top_up_failed | top_up_reverted | 6 |
| balance_not_updated_after_bank_transfer | transfer_not_received_by_recipient | 5 |
| fiat_currency_support | exchange_via_app | 5 |
| virtual_card_not_working | get_disposable_virtual_card | 5 |
| why_verify_identity | unable_to_verify_identity | 5 |
| why_verify_identity | verify_my_identity | 5 |
| balance_not_updated_after_bank_transfer | pending_transfer | 4 |
| pending_transfer | balance_not_updated_after_bank_transfer | 4 |
| pending_transfer | transfer_timing | 4 |
| request_refund | Refund_not_showing_up | 4 |

## Runtime

Single-query classification time (n=3,080): mean 1.12 ms, median 0.79 ms, max 19.83 ms.

Predictions: `results/baseline_test_predictions.csv`.
