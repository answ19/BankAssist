"""Final evaluation of the frozen baseline on the official BANKING77 test set.

Run once, after the team has frozen the model. Nothing here trains or tunes
anything: the saved models/baseline.joblib is first checked against its saved
validation predictions (so the evaluated model is the one reported in the
development results), then every official test question is classified one at a
time with classifier.predict.

Writes:
    results/baseline_test_predictions.csv   same columns as the DistilBERT prediction files
    docs/test_results.md                    metrics, routing at 0.90, errors, provenance

    python final_test_evaluation.py --download   # first run: fetch the official test file
    python final_test_evaluation.py              # if data/raw/test.csv is already present
Then, for the coverage figures on the test split:
    python coverage_analysis.py --split test --predictions "Selected TF-IDF + LR=results/baseline_test_predictions.csv"
Existing results are not overwritten unless --force is given.
"""

import argparse
import csv
import hashlib
import json
import platform
import sys
import urllib.request
from datetime import date
from pathlib import Path

import sklearn

import classifier
import coverage_analysis
import evaluation
import routing
from inspect_data import is_blank, normalize_question, read_training_csv


ROOT = Path(__file__).resolve().parent
TEST_URL = ("https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
            "master/banking_data/test.csv")
TEST_PATH = ROOT / "data" / "raw" / "test.csv"
EXPECTED_TEST_COUNT = 3080
VALIDATION_PREDICTIONS = ROOT / "results" / "baseline_validation_predictions.csv"
PREDICTIONS_PATH = ROOT / "results" / "baseline_test_predictions.csv"
REPORT_PATH = ROOT / "docs" / "test_results.md"
PROCESSED = [ROOT / "data" / "processed" / "train.csv",
             ROOT / "data" / "processed" / "validation.csv"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download_test_file(path=TEST_PATH, url=TEST_URL):
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    path.write_bytes(data)
    return path


def read_test_set(path, labels):
    """Return (record_id, text, category) rows after checking the official file."""
    _, rows = read_training_csv(Path(path))
    if len(rows) != EXPECTED_TEST_COUNT:
        raise ValueError("Expected {} official test questions, found {}.".format(
            EXPECTED_TEST_COUNT, len(rows)))
    blank = [i for i, row in enumerate(rows, start=1)
             if is_blank(row["text"]) or is_blank(row["category"])]
    if blank:
        raise ValueError("Blank text/category at test records: {}".format(blank[:10]))
    unknown = sorted({row["category"] for row in rows} - set(labels))
    if unknown:
        raise ValueError("Test intents missing from the label mapping: {}".format(unknown))
    return [(i, row["text"], row["category"]) for i, row in enumerate(rows, start=1)]


def check_frozen_model(model):
    """Fail unless the model reproduces its saved validation predictions exactly."""
    with VALIDATION_PREDICTIONS.open(encoding="utf-8", newline="") as handle:
        saved = list(csv.DictReader(handle))
    for row in saved:
        live = classifier.predict(row["query"], model)
        if (live["predicted_intent"] != row["predicted_intent"]
                or abs(live["confidence_score"] - float(row["confidence_score"])) > 1e-5):
            raise ValueError("models/baseline.joblib does not reproduce {} for {!r}; it is "
                             "not the model behind the reported validation results."
                             .format(VALIDATION_PREDICTIONS.name, row["query"]))
    return len(saved)


def overlap_with_development(test_rows):
    """Count test questions whose normalized text also appears in the development data."""
    seen = set()
    for path in PROCESSED:
        texts, _ = classifier.read_split(path)
        seen.update(texts)
    return sum(normalize_question(text) in seen for _, text, _ in test_rows)


def write_predictions(predictions, test_rows, path=PREDICTIONS_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["record_id", "query", "true_intent", "predicted_intent",
                         "confidence_score", "top_intents", "model_name"])
        for p, (record_id, _, true) in zip(predictions, test_rows):
            top = [{"intent": intent, "probability": score} for intent, score in p["top_intents"]]
            writer.writerow([record_id, p["query"], true, p["predicted_intent"],
                             repr(p["confidence_score"]), json.dumps(top), p["model_name"]])


def pct(value):
    return "n/a" if value is None else "{:.2f}%".format(100 * value)


def build_report(info, metrics, calibration, at_threshold, runtime, confusions):
    c, g = at_threshold["confidence_only"], at_threshold["faq_gated"]
    lowest = sorted(metrics["per_class"].items(), key=lambda item: (item[1]["f1"], item[0]))
    lines = [
        "# Official test results: selected TF-IDF + Logistic Regression", "",
        "Run {date} with `python final_test_evaluation.py`. Official BANKING77 test file "
        "(`data/raw/test.csv`, {count:,} questions, sha256 `{test_sha}`, from {url}). "
        "The test set was not used for training, model selection or threshold choice."
        .format(**info), "",
        "Frozen model: `models/baseline.joblib` (sha256 `{model_sha}`), ngram_range={ngram}, "
        "C={C}, sublinear_tf=True. Before testing, it reproduced all {checked:,} saved "
        "validation predictions exactly. Environment: Python {python}, scikit-learn "
        "{sklearn}, {cpu}.".format(**info), "",
        "Test questions whose normalized text also appears in the development train or "
        "validation split: {overlap}. They are kept, so the official test set is used "
        "unchanged.".format(**info), "",
        "## Classification", "",
        "| Measure | Result |", "|---|---:|",
        "| Accuracy | {} |".format(pct(metrics["accuracy"])),
        "| Macro-F1 | {} |".format(pct(metrics["macro_f1"])),
        "| Weighted-F1 | {} |".format(pct(metrics["weighted_f1"])),
        "| Expected calibration error (10 bins) | {:.4f} |".format(calibration["ece"]), "",
        "## Routing at threshold {:.2f}".format(info["threshold"]), "",
        "FAQ snapshot: {} of {} intents approved (faq_drafts.csv sha256 {}). Ollama "
        "wording checks not run.".format(info["faq_approved"], info["faq_total"],
                                         info["faq_sha"]), "",
        "| Rule | Eligible | Coverage | Correct | Errors | Accuracy |",
        "|---|---:|---:|---:|---:|---:|",
        "| Confidence only | {:,} | {} | {:,} | {} | {} |".format(
            c["eligible"], pct(c["coverage"]), c["correct"], c["errors"], pct(c["accuracy"])),
        "| Confidence and approved FAQ | {:,} | {} | {:,} | {} | {} |".format(
            g["eligible"], pct(g["coverage"]), g["correct"], g["errors"], pct(g["accuracy"])),
        "", "## Lowest per-class F1", "",
        "| Intent | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|",
    ]
    lines += ["| {} | {} | {} | {} | {} |".format(intent, pct(s["precision"]), pct(s["recall"]),
                                                  pct(s["f1"]), s["support"])
              for intent, s in lowest[:10]]
    lines += ["", "## Most frequent confusions", "",
              "| True intent | Predicted intent | Count |", "|---|---|---:|"]
    lines += ["| {} | {} | {} |".format(true, pred, n) for n, true, pred in confusions]
    lines += ["", "## Runtime", "",
              "Single-query classification time (n={:,}): mean {:.2f} ms, median {:.2f} ms, "
              "max {:.2f} ms.".format(runtime["count"], runtime["mean_ms"],
                                       runtime["median_ms"], runtime["max_ms"]),
              "", "Predictions: `results/baseline_test_predictions.csv`.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true",
                        help="download the official test file if data/raw/test.csv is missing")
    parser.add_argument("--force", action="store_true", help="overwrite existing test results")
    args = parser.parse_args(argv)
    if PREDICTIONS_PATH.exists() and not args.force:
        print("{} already exists; the test set is evaluated once. Use --force only if the "
              "team agrees to rerun.".format(PREDICTIONS_PATH.relative_to(ROOT)), file=sys.stderr)
        return 1
    try:
        if not TEST_PATH.is_file():
            if not args.download:
                raise ValueError("{} is missing; rerun with --download.".format(TEST_PATH))
            print("Downloading the official test file from {}".format(TEST_URL))
            download_test_file()
        labels = list(classifier.read_label_mapping())
        test_rows = read_test_set(TEST_PATH, labels)
        model = classifier.load_model()
        print("Checking the saved model against its validation predictions...")
        checked = check_frozen_model(model)
        faq = coverage_analysis.read_faq_snapshot(coverage_analysis.FAQ_PATH)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print("Final evaluation stopped: {}".format(error), file=sys.stderr)
        return 1

    print("Classifying {:,} official test questions...".format(len(test_rows)))
    predictions = [classifier.predict(text, model) for _, text, _ in test_rows]
    true = [category for _, _, category in test_rows]
    predicted = [p["predicted_intent"] for p in predictions]
    confidences = [p["confidence_score"] for p in predictions]
    correct = [t == p for t, p in zip(true, predicted)]
    metrics = evaluation.classification_metrics(true, predicted, labels)
    calibration = evaluation.calibration_bins(confidences, correct)
    threshold = routing.CONFIDENCE_THRESHOLD
    at_threshold = coverage_analysis.eligibility(true, predicted, confidences,
                                                 faq["approved"], threshold)
    params = model.get_params()
    info = {
        "date": date.today(), "count": len(test_rows), "test_sha": sha256(TEST_PATH)[:12],
        "url": TEST_URL, "model_sha": sha256(classifier.MODEL_PATH)[:12],
        "ngram": params["tfidf__ngram_range"], "C": params["logreg__C"], "checked": checked,
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "cpu": platform.processor() or platform.machine(),
        "overlap": overlap_with_development(test_rows), "threshold": threshold,
        "faq_approved": len(faq["approved"]), "faq_total": faq["total"],
        "faq_sha": faq["sha256"],
    }
    write_predictions(predictions, test_rows)
    REPORT_PATH.write_text(build_report(
        info, metrics, calibration, at_threshold,
        evaluation.runtime_summary(p["model_runtime_ms"] for p in predictions),
        evaluation.top_confusions(metrics)), encoding="utf-8")
    print("Accuracy {} | Macro-F1 {} | Weighted-F1 {} | ECE {:.4f}".format(
        pct(metrics["accuracy"]), pct(metrics["macro_f1"]), pct(metrics["weighted_f1"]),
        calibration["ece"]))
    print("Saved: {}\nSaved: {}".format(PREDICTIONS_PATH.relative_to(ROOT).as_posix(),
                                        REPORT_PATH.relative_to(ROOT).as_posix()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
