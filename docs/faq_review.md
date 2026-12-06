# FAQ review for the demonstration

`data/faq/faq_drafts.csv` holds 77 FAQ entries, one per BANKING77 intent. Only entries with `approved = 1` can ever be shown to a customer automatically. This page records who approved what, the checklist used, and the five entries that are held back.

## Status on 2026-12-06

| Group | Count | Basis |
|---|---:|---|
| Approved by Kashish Jethmalani on 2026-11-09 | 6 | Phase 3 demo (`activate_my_card`, `card_arrival`, `compromised_card`, `declined_card_payment`, `lost_or_stolen_card`, `lost_or_stolen_phone`) |
| Approved at Sakshi Tejwani's request on 2026-12-06 | 66 | Checked against the checklist below by Claude, which also drafted the text |
| Held back | 5 | Listed below |

The answers are demonstration content. They are **not real bank policy**, and nobody at a bank has reviewed them. A real deployment would need each answer confirmed by the bank before approval.

## Checklist used

An entry was approved only if all of these were true:

1. It states no fee amount, limit, time frame or other number as fact.
2. It makes no claim that money is returned, refunded or reversed, because that is a policy the bank must confirm.
3. It does not promise an outcome. Passing mentions of a process, such as support reviewing a report, were accepted for the demo but should be confirmed by a real bank.
4. For anything specific to the customer's account, it sends the customer to the app or to support.
5. It never asks for a PIN, passcode or full card number, and for suspected fraud it tells the customer to freeze the card and contact support.
6. It answers the question that the entry asks.

## Held back (5)

| Intent | Reason | To approve it |
|---|---|---|
| `extra_charge_on_statement` | Says the temporary charge "usually disappears or is returned" | Bank confirms the policy, or the sentence is removed |
| `failed_transfer` | Says money from a failed transfer "is usually returned" | Same |
| `pending_card_payment` | Says a payment that is never completed is "usually returned" | Same |
| `pending_cash_withdrawal` | Says a pending amount "is usually returned" | Same |
| `top_up_by_cash_or_cheque` | Held back on purpose, not for its content | Set `approved` to 1 once the demo no longer needs a confident topic with no approved FAQ |

Because `top_up_by_cash_or_cheque` is held back, the question "How do I top up my account with a cheque?" is classified with high confidence but still goes to staff. The demonstration script uses this to show the "no approved FAQ" rule.

## What approval does and does not mean

- With 72 of 77 intents approved, the baseline model answers 773 of 2,000 validation questions automatically at threshold 0.90 (38.65%). In 768 of those the intent is correct. In the other 5 (0.65%) the intent is wrong, so the customer would get the answer for a neighbouring topic, for example a declined transfer treated as a declined card payment. The list is in `docs/coverage_validation.md`.
- Approving a FAQ does not make its answer correct for a real bank. It only allows the system to use it.
- Mild process statements remain in some answers, such as "support will review the transaction". They were accepted for the demo only.

## Changing a decision

Edit the `approved` and `source` columns in `data/faq/faq_drafts.csv`, run `python setup_database.py`, and rerun `python coverage_analysis.py` so the coverage figures match.
