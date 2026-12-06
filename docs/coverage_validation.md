# Confidence and coverage: validation split

Generated 2026-12-06 by `python coverage_analysis.py`. Split: validation (Selected TF-IDF + LR n=2,000, DistilBERT n=2,000). Threshold 0.90. FAQ snapshot: 72 of 77 intents approved (faq_drafts.csv sha256 7b3ae755cb61). Ollama wording checks: not run (eligibility replay only).

Approved intents: Refund_not_showing_up, activate_my_card, age_limit, apple_pay_or_google_pay, atm_support, automatic_top_up, balance_not_updated_after_bank_transfer, balance_not_updated_after_cheque_or_cash_deposit, beneficiary_not_allowed, cancel_transfer, card_about_to_expire, card_acceptance, card_arrival, card_delivery_estimate, card_linking, card_not_working, card_payment_fee_charged, card_payment_not_recognised, card_payment_wrong_exchange_rate, card_swallowed, cash_withdrawal_charge, cash_withdrawal_not_recognised, change_pin, compromised_card, contactless_not_working, country_support, declined_card_payment, declined_cash_withdrawal, declined_transfer, direct_debit_payment_not_recognised, disposable_card_limits, edit_personal_details, exchange_charge, exchange_rate, exchange_via_app, fiat_currency_support, get_disposable_virtual_card, get_physical_card, getting_spare_card, getting_virtual_card, lost_or_stolen_card, lost_or_stolen_phone, order_physical_card, passcode_forgotten, pending_top_up, pending_transfer, pin_blocked, receiving_money, request_refund, reverted_card_payment?, supported_cards_and_currencies, terminate_account, top_up_by_bank_transfer_charge, top_up_by_card_charge, top_up_failed, top_up_limits, top_up_reverted, topping_up_by_card, transaction_charged_twice, transfer_fee_charged, transfer_into_account, transfer_not_received_by_recipient, transfer_timing, unable_to_verify_identity, verify_my_identity, verify_source_of_funds, verify_top_up, virtual_card_not_working, visa_or_mastercard, why_verify_identity, wrong_amount_of_cash_received, wrong_exchange_rate_for_cash_withdrawal.

Confidence-only = confidence at or above the threshold. FAQ-gated = also has an approved FAQ for the predicted intent, which is the application's rule for an automatic reply. Accuracy is intent accuracy within the eligible subset.

## At the configured threshold (0.90)

| Model | Accuracy (all) | ECE | Confidence-only eligible | Coverage | Accuracy | Errors | FAQ-gated eligible | Coverage | Correct | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Selected TF-IDF + LR | 88.25% | 0.1186 | 831 | 41.55% | 99.40% | 5 | 773 | 38.65% | 768 | 5 |
| DistilBERT | 90.95% | 0.0478 | 1,798 | 89.90% | 96.22% | 68 | 1,672 | 83.60% | 1606 | 66 |

## Selected TF-IDF + LR: threshold sweep

| Threshold | Confidence-only eligible | Coverage | Accuracy | Errors | FAQ-gated eligible | Coverage | Correct | Errors |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 1,656 | 82.80% | 94.69% | 88 | 1,540 | 77.00% | 1457 | 83 |
| 0.70 | 1,383 | 69.15% | 97.54% | 34 | 1,290 | 64.50% | 1258 | 32 |
| 0.80 | 1,187 | 59.35% | 98.74% | 15 | 1,109 | 55.45% | 1094 | 15 |
| 0.85 | 1,048 | 52.40% | 99.05% | 10 | 975 | 48.75% | 965 | 10 |
| 0.90 | 831 | 41.55% | 99.40% | 5 | 773 | 38.65% | 768 | 5 |
| 0.95 | 547 | 27.35% | 100.00% | 0 | 508 | 25.40% | 508 | 0 |

Incorrect FAQ-gated predictions at 0.90 (5):

| Query | True intent | Predicted intent |
|---|---|---|
| Do I need to convert my currency from GBP before transferring? | receiving_money | exchange_via_app |
| what currencies do you accept? | fiat_currency_support | supported_cards_and_currencies |
| My credit card transaction was declined for a loan payment. Can you tell me why? | top_up_failed | declined_card_payment |
| I tried to make a payment with my card and it was declined. Why is it pending? | pending_card_payment | declined_card_payment |
| Why did my payment get declined? | declined_transfer | declined_card_payment |

Reliability bins (10 equal-width bins):

| Bin | Queries | Mean confidence | Accuracy |
|---|---:|---:|---:|
| 0.0-0.1 | 11 | 8.15% | 18.18% |
| 0.1-0.2 | 56 | 15.72% | 28.57% |
| 0.2-0.3 | 73 | 24.95% | 41.10% |
| 0.3-0.4 | 89 | 35.74% | 67.42% |
| 0.4-0.5 | 115 | 45.32% | 77.39% |
| 0.5-0.6 | 131 | 55.21% | 76.34% |
| 0.6-0.7 | 142 | 65.52% | 83.80% |
| 0.7-0.8 | 196 | 75.35% | 90.31% |
| 0.8-0.9 | 356 | 85.72% | 97.19% |
| 0.9-1.0 | 831 | 95.99% | 99.40% |

## DistilBERT: threshold sweep

| Threshold | Confidence-only eligible | Coverage | Accuracy | Errors | FAQ-gated eligible | Coverage | Correct | Errors |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 1,959 | 97.95% | 92.24% | 152 | 1,817 | 90.85% | 1677 | 140 |
| 0.70 | 1,896 | 94.80% | 94.25% | 109 | 1,757 | 87.85% | 1657 | 100 |
| 0.80 | 1,863 | 93.15% | 95.12% | 91 | 1,732 | 86.60% | 1645 | 87 |
| 0.85 | 1,839 | 91.95% | 95.60% | 81 | 1,709 | 85.45% | 1632 | 77 |
| 0.90 | 1,798 | 89.90% | 96.22% | 68 | 1,672 | 83.60% | 1606 | 66 |
| 0.95 | 1,735 | 86.75% | 97.52% | 43 | 1,610 | 80.50% | 1569 | 41 |

Incorrect FAQ-gated predictions at 0.90 (66):

| Query | True intent | Predicted intent |
|---|---|---|
| I have yet to receive the cash I added to my account this morning. | balance_not_updated_after_cheque_or_cash_deposit | pending_top_up |
| I sent a payment but now it's not showing up. | reverted_card_payment? | transfer_not_received_by_recipient |
| My payment has not been accepted. | reverted_card_payment? | declined_card_payment |
| Why does it still charge me even though I was unable to withdraw money from the ATM? | pending_cash_withdrawal | cash_withdrawal_charge |
| If I were to do a transfer, what is the rate for that? | top_up_by_bank_transfer_charge | exchange_rate |
| My last ATM request did not go through due to a declined card. Please cancel the request on my account. | pending_cash_withdrawal | declined_cash_withdrawal |
| what currencies do you accept? | fiat_currency_support | supported_cards_and_currencies |
| Why am I being declined? | declined_card_payment | declined_transfer |
| Why did the funds not transfer to another recipient? | transfer_not_received_by_recipient | beneficiary_not_allowed |
| I would like to dispute a payment I didnt make | direct_debit_payment_not_recognised | card_payment_not_recognised |
| What other currencies can I hang onto? | fiat_currency_support | supported_cards_and_currencies |
| maximum how many days get the courier? | card_arrival | card_delivery_estimate |
| Can you tell me what i steps i should take since my card was stolen? | lost_or_stolen_phone | lost_or_stolen_card |
| My credit card transaction was declined for a loan payment. Can you tell me why? | top_up_failed | declined_card_payment |
| Is my top up not working? | pending_top_up | top_up_failed |
| My accounts been charged a payment for something I didn't make. | direct_debit_payment_not_recognised | card_payment_not_recognised |
| Whats types of currency can I exchange? | exchange_via_app | fiat_currency_support |
| I topped up but the app declined it | top_up_reverted | top_up_failed |
| Problem with my top up going through | pending_top_up | top_up_failed |
| How do I re-order a damaged card? | card_not_working | lost_or_stolen_card |
| Must I verify my identity? | why_verify_identity | verify_my_identity |
| Please help me figure out the reason for the odd withdrawal amount from my account? | cash_withdrawal_not_recognised | wrong_amount_of_cash_received |
| My app is showing a payment that I know I did not do. Can you please cancel that transaction and credit my account please? | direct_debit_payment_not_recognised | card_payment_not_recognised |
| My cards were stolen | lost_or_stolen_phone | lost_or_stolen_card |
| Do I have to pick a creditcard brand? | visa_or_mastercard | supported_cards_and_currencies |
| What options do I have when topping up a US card? | top_up_by_card_charge | supported_cards_and_currencies |
| What happened to the transfer I did? | balance_not_updated_after_bank_transfer | transfer_not_received_by_recipient |
| where is my money from this morning | balance_not_updated_after_cheque_or_cash_deposit | verify_source_of_funds |
| I have not seen any changes in my account balance(s) after making a transfer. | pending_transfer | balance_not_updated_after_bank_transfer |
| I just got my card and cannot get it to work. | activate_my_card | card_not_working |
| Why is the transaction not posting? | pending_transfer | transfer_not_received_by_recipient |
| Can I use this app for any currency? | supported_cards_and_currencies | exchange_via_app |
| What's up with the extra fee I got? | cash_withdrawal_charge | card_payment_fee_charged |
| Is there a reason a payment is showing complete on my side but the person who is receiving it has not gotten it? | transfer_not_received_by_recipient | reverted_card_payment? |
| I did all that was asked of me and I am rather frustrated. I don't understand why you just won't credit me my money back. I have contacted the seller and nothing has been done. It's been a week! | Refund_not_showing_up | reverted_card_payment? |
| Can I have a tangible form of my virtual card. | order_physical_card | getting_virtual_card |
| I tried to charge my card but it was declined. A couple days ago I was able to charge it and it was accepted. Is something wrong? Will you double check for me please? | top_up_failed | declined_card_payment |
| I cannot tell what my top up currently is. | topping_up_by_card | pending_top_up |
| I didn't withdraw the amount of cash that is showing up in the app. | cash_withdrawal_not_recognised | wrong_amount_of_cash_received |
| Can I schedule future top ups? | automatic_top_up | pending_top_up |
| Do you support top ups? | top_up_reverted | supported_cards_and_currencies |
| I want this fee reversed from my account. | request_refund | card_payment_fee_charged |
| Even though I added money ey to the card, I couldn't use it | pending_top_up | top_up_failed |
| I need to change a transfer. | cancel_transfer | edit_personal_details |
| What is the purpose for verifying my identity? | why_verify_identity | verify_my_identity |
| Why is the exchange rate different from what I expected? | card_payment_wrong_exchange_rate | wrong_exchange_rate_for_cash_withdrawal |
| I tried to pay through my account but the payment is not going through. What's going on? | pending_card_payment | declined_card_payment |
| i needed money for a night out with the girls but i was declined, why? | declined_cash_withdrawal | top_up_failed |
| I thought I left my card at a restaurant, but they claim not to have it and now I don't have any idea where it is. I'm so worried that someone might be using it fraudulently. Is there any way to look into this? | lost_or_stolen_card | compromised_card |
| The exchange rate for case abroad is applied wrong. | wrong_exchange_rate_for_cash_withdrawal | card_payment_wrong_exchange_rate |
| I returned an item but don't see it on my account? | Refund_not_showing_up | request_refund |
| My top-up hasn't gone through, what happened? | top_up_failed | pending_top_up |
| How do I set up my card PIN? | get_physical_card | change_pin |
| When will the money from my bank transfer be available? | balance_not_updated_after_bank_transfer | transfer_timing |
| Why does my transaction have an added fee? | extra_charge_on_statement | card_payment_fee_charged |
| where has my transferred money gone? | transfer_not_received_by_recipient | balance_not_updated_after_bank_transfer |
| i tried using a virtual card for a hotel but it didn't work, why not | disposable_card_limits | virtual_card_not_working |
| I'm not sure if my pop-up went through. | top_up_failed | pending_top_up |
| Will I be charged for transfers? | transfer_fee_charged | top_up_by_bank_transfer_charge |
| I added money to the card but the transaction didn't go through | pending_top_up | top_up_failed |
| I think my pin has been compromised, what do I do? | change_pin | pin_blocked |
| i need to trace a deposit | verify_source_of_funds | balance_not_updated_after_cheque_or_cash_deposit |
| Why did my payment get declined? | declined_transfer | declined_card_payment |
| im worried about fraud how do you protect my account | verify_my_identity | compromised_card |
| I'm having issues with my card. You guys keep declining it for some reason. I haven't had any issues up until this point. What is going on? I've tried a handful of times with the same, unfortunate, result! | declined_transfer | declined_card_payment |
| Purchases I did not make are appearing in my bank statement? | direct_debit_payment_not_recognised | card_payment_not_recognised |

Reliability bins (10 equal-width bins):

| Bin | Queries | Mean confidence | Accuracy |
|---|---:|---:|---:|
| 0.1-0.2 | 4 | 17.78% | 25.00% |
| 0.2-0.3 | 4 | 24.75% | 25.00% |
| 0.3-0.4 | 11 | 34.89% | 18.18% |
| 0.4-0.5 | 22 | 45.62% | 36.36% |
| 0.5-0.6 | 35 | 55.46% | 34.29% |
| 0.6-0.7 | 28 | 65.73% | 28.57% |
| 0.7-0.8 | 33 | 75.93% | 45.45% |
| 0.8-0.9 | 65 | 85.83% | 64.62% |
| 0.9-1.0 | 1798 | 98.98% | 96.22% |

## Figures

- `figures/coverage_validation.pdf`
- `figures/coverage_validation.png`
- `figures/reliability_validation.pdf`
- `figures/reliability_validation.png`

Prediction files:

- Selected TF-IDF + LR: `results/baseline_validation_predictions.csv`
- DistilBERT: `results/distilbert/validation_predictions.csv`
