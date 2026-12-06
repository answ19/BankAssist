# Confidence and coverage: test split

Generated 2026-12-06 by `python coverage_analysis.py`. Split: test (Selected TF-IDF + LR n=3,080). Threshold 0.90. FAQ snapshot: 72 of 77 intents approved (faq_drafts.csv sha256 7b3ae755cb61). Ollama wording checks: not run (eligibility replay only).

Approved intents: Refund_not_showing_up, activate_my_card, age_limit, apple_pay_or_google_pay, atm_support, automatic_top_up, balance_not_updated_after_bank_transfer, balance_not_updated_after_cheque_or_cash_deposit, beneficiary_not_allowed, cancel_transfer, card_about_to_expire, card_acceptance, card_arrival, card_delivery_estimate, card_linking, card_not_working, card_payment_fee_charged, card_payment_not_recognised, card_payment_wrong_exchange_rate, card_swallowed, cash_withdrawal_charge, cash_withdrawal_not_recognised, change_pin, compromised_card, contactless_not_working, country_support, declined_card_payment, declined_cash_withdrawal, declined_transfer, direct_debit_payment_not_recognised, disposable_card_limits, edit_personal_details, exchange_charge, exchange_rate, exchange_via_app, fiat_currency_support, get_disposable_virtual_card, get_physical_card, getting_spare_card, getting_virtual_card, lost_or_stolen_card, lost_or_stolen_phone, order_physical_card, passcode_forgotten, pending_top_up, pending_transfer, pin_blocked, receiving_money, request_refund, reverted_card_payment?, supported_cards_and_currencies, terminate_account, top_up_by_bank_transfer_charge, top_up_by_card_charge, top_up_failed, top_up_limits, top_up_reverted, topping_up_by_card, transaction_charged_twice, transfer_fee_charged, transfer_into_account, transfer_not_received_by_recipient, transfer_timing, unable_to_verify_identity, verify_my_identity, verify_source_of_funds, verify_top_up, virtual_card_not_working, visa_or_mastercard, why_verify_identity, wrong_amount_of_cash_received, wrong_exchange_rate_for_cash_withdrawal.

Confidence-only = confidence at or above the threshold. FAQ-gated = also has an approved FAQ for the predicted intent, which is the application's rule for an automatic reply. Accuracy is intent accuracy within the eligible subset.

## At the configured threshold (0.90)

| Model | Accuracy (all) | ECE | Confidence-only eligible | Coverage | Accuracy | Errors | FAQ-gated eligible | Coverage | Correct | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Selected TF-IDF + LR | 88.77% | 0.1225 | 1,318 | 42.79% | 99.54% | 6 | 1,236 | 40.13% | 1230 | 6 |

## Selected TF-IDF + LR: threshold sweep

| Threshold | Confidence-only eligible | Coverage | Accuracy | Errors | FAQ-gated eligible | Coverage | Correct | Errors |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 2,563 | 83.21% | 95.79% | 108 | 2,398 | 77.86% | 2300 | 98 |
| 0.70 | 2,113 | 68.60% | 98.25% | 37 | 1,979 | 64.25% | 1945 | 34 |
| 0.80 | 1,800 | 58.44% | 98.89% | 20 | 1,689 | 54.84% | 1670 | 19 |
| 0.85 | 1,598 | 51.88% | 99.00% | 16 | 1,498 | 48.64% | 1483 | 15 |
| 0.90 | 1,318 | 42.79% | 99.54% | 6 | 1,236 | 40.13% | 1230 | 6 |
| 0.95 | 858 | 27.86% | 99.53% | 4 | 809 | 26.27% | 805 | 4 |

Incorrect FAQ-gated predictions at 0.90 (6):

| Query | True intent | Predicted intent |
|---|---|---|
| What can I use a virtual disposable card for? | disposable_card_limits | get_disposable_virtual_card |
| how long dies it take for transfers to reflect on my balance | transfer_timing | balance_not_updated_after_bank_transfer |
| I would like a temporary virtual card | get_disposable_virtual_card | getting_virtual_card |
| how many transactions can i make with a disposable card | get_disposable_virtual_card | disposable_card_limits |
| When will my transfer be available in my account. | balance_not_updated_after_bank_transfer | transfer_timing |
| My transfer is pending. | balance_not_updated_after_bank_transfer | pending_transfer |

Reliability bins (10 equal-width bins):

| Bin | Queries | Mean confidence | Accuracy |
|---|---:|---:|---:|
| 0.0-0.1 | 12 | 7.92% | 25.00% |
| 0.1-0.2 | 71 | 15.93% | 39.44% |
| 0.2-0.3 | 103 | 25.01% | 46.60% |
| 0.3-0.4 | 168 | 35.19% | 55.36% |
| 0.4-0.5 | 163 | 44.86% | 65.64% |
| 0.5-0.6 | 195 | 54.78% | 80.00% |
| 0.6-0.7 | 255 | 65.57% | 87.45% |
| 0.7-0.8 | 313 | 75.06% | 94.57% |
| 0.8-0.9 | 482 | 85.50% | 97.10% |
| 0.9-1.0 | 1318 | 96.01% | 99.54% |

## Figures

- `figures/coverage_test.pdf`
- `figures/coverage_test.png`
- `figures/reliability_test.pdf`
- `figures/reliability_test.png`

Prediction files:

- Selected TF-IDF + LR: `results/baseline_test_predictions.csv`
