"""Evaluate the fine-tuned ResNet50 classifier on the local 100-image stratified test set."""

import json
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from core.config import EVAL_DATASET_PATH, RESULTS_DIR
from core.vision import ThoracicClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("chestscan.eval.cnn")


def _plot_confusion_matrix(cm, labels, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=180)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=ax,
    )
    ax.set_title("ChestScan ResNet50 — Confusion Matrix (n=100)", fontsize=13, pad=12)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_per_class_metrics(class_report: dict, labels: list, out_path: Path) -> None:
    precisions = [class_report[lbl]["precision"] for lbl in labels]
    recalls = [class_report[lbl]["recall"] for lbl in labels]
    f1s = [class_report[lbl]["f1-score"] for lbl in labels]

    x = range(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=180)
    ax.bar([i - width for i in x], precisions, width, label="Precision", color="#0ea5e9")
    ax.bar(x, recalls, width, label="Recall", color="#14b8a6")
    ax.bar([i + width for i in x], f1s, width, label="F1-Score", color="#6366f1")

    ax.set_ylim(0.0, 1.12)
    ax.set_xticks(list(x))
    ax.set_xticklabels([lbl.title() for lbl in labels])
    ax.set_ylabel("Score")
    ax.set_title("Per-Class Precision, Recall, and F1-Score", fontsize=13, pad=12)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def evaluate_cnn() -> bool:
    """Run full CNN evaluation and export JSON metrics, Markdown report, and PNG plots."""
    if not EVAL_DATASET_PATH.exists():
        log.error("Evaluation dataset not found at %s", EVAL_DATASET_PATH)
        return False

    with open(EVAL_DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    clf = ThoracicClassifier()
    y_true, y_pred = [], []
    failed = 0
    t0 = time.time()

    for idx, item in enumerate(dataset, start=1):
        img_path = Path(item["image"])
        if not img_path.is_absolute():
            img_path = BASE_DIR / img_path

        if not img_path.exists():
            log.warning("Missing sample image: %s", img_path)
            failed += 1
            continue

        true_label = item["expected_class"].replace("_", " ").lower().strip()
        res = clf.analyze(str(img_path), generate_heatmap=False)
        pred_label = res["diagnosis"].replace("_", " ").lower().strip()

        y_true.append(true_label)
        y_pred.append(pred_label)

        if idx % 25 == 0:
            log.info("Evaluated %d / %d radiographs...", idx, len(dataset))

    elapsed = time.time() - t0
    if not y_true:
        log.error("No valid radiographs evaluated.")
        return False

    labels = sorted(list(set(y_true)))
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    class_report = classification_report(
        y_true, y_pred, target_names=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    metrics = {
        "overall": {
            "accuracy": accuracy,
            "precision_weighted": precision,
            "recall_weighted": recall,
            "f1_score_weighted": f1,
        },
        "per_class": class_report,
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "meta": {
            "samples_evaluated": len(y_true),
            "failed_samples": failed,
            "total_time_seconds": round(elapsed, 2),
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "cnn_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    _plot_confusion_matrix(cm, labels, RESULTS_DIR / "confusion_matrix.png")
    _plot_per_class_metrics(class_report, labels, RESULTS_DIR / "per_class_metrics.png")

    md_lines = [
        "# ChestScan CNN Evaluation Report",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d')}",
        "**Dataset:** `data/evaluation_dataset.json`",
        f"**Samples Evaluated:** {len(y_true)}",
        f"**Failed Samples:** {failed}",
        f"**Evaluation Time:** {elapsed:.2f}s",
        "",
        "## 1. Overall Metrics",
        f"- **Accuracy:** {accuracy * 100:.2f}%",
        f"- **Weighted Precision:** {precision * 100:.2f}%",
        f"- **Weighted Recall:** {recall * 100:.2f}%",
        f"- **Weighted F1-Score:** {f1 * 100:.2f}%",
        "",
        "## 2. Per-Class Performance",
        "| Class | Precision | Recall | F1-Score | Support |",
        "|-------|-----------|--------|----------|---------|",
    ]
    for lbl in labels:
        s = class_report[lbl]
        md_lines.append(
            f"| {lbl} | {s['precision']:.2f} | {s['recall']:.2f} | {s['f1-score']:.2f} | {int(s['support'])} |"
        )

    md_lines.extend(["", "## 3. Confusion Matrix", "| True \\ Predicted | " + " | ".join(labels) + " |"])
    md_lines.append("|" + "|".join(["---"] * (len(labels) + 1)) + "|")
    for i, lbl in enumerate(labels):
        row = " | ".join(str(x) for x in cm[i].tolist())
        md_lines.append(f"| **{lbl}** | {row} |")

    with open(RESULTS_DIR / "CNN_Evaluation_Report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    log.info("CNN Evaluation complete: Accuracy=%.2f%%, F1=%.2f%%", accuracy * 100, f1 * 100)
    return True


if __name__ == "__main__":
    ok = evaluate_cnn()
    sys.exit(0 if ok else 1)
