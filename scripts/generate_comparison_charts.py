"""Generate comparison charts for Before vs. After corpus cleaning and dialect benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = BASE_DIR / "outputs"


def load_json(name: str) -> dict:
    return json.loads((OUTPUTS_DIR / name).read_text(encoding="utf-8"))


def plot_dialect_before_after(cmp_data: dict) -> Path:
    dialects = [
        "Standard Marathi",
        "Varhadi",
        "Ahirani",
        "Kolhapuri",
        "Marathwada",
        "Malvani",
    ]
    before_vals = [cmp_data["dialect_distribution_before"].get(d, 0) for d in dialects]
    after_vals = [cmp_data["dialect_distribution_after"].get(d, 0) for d in dialects]

    x = np.arange(len(dialects))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    bars1 = ax.bar(x - width / 2, before_vals, width, label="Before Fix (Fake Substring Labels, N=998)", color="#E05A47")
    bars2 = ax.bar(x + width / 2, after_vals, width, label="Rebuilt DB (L3Cube + Real SDML Speakers, N=1,496)", color="#2E86AB")

    ax.set_title(
        "MahaChat Corpus: Dialect Distribution (Before Fix vs. Real SDML-Grounded DB)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Number of Records", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(dialects, fontsize=10)
    ax.set_ylim(0, 1120)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=10)

    for bar in bars1:
        h = bar.get_height()
        ax.annotate(
            f"{h}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#A83224",
        )
    for bar in bars2:
        h = bar.get_height()
        ax.annotate(
            f"{h}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#1B5E7A",
        )

    ax.text(
        0.99,
        0.82,
        "367 false-positive labels removed;\n498 real SDML speaker records added\n(~100 per regional dialect)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#E8F6F3", edgecolor="#2E86AB"),
    )

    plt.tight_layout()
    out = OUTPUTS_DIR / "comparison_dialect_before_after.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_categories_before_after(cmp_data: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    # Subplot 1: Language Category
    cats = ["standard_marathi", "code_mixed_marathi", "dialectal_marathi"]
    cat_labels = ["Standard\nMarathi", "Code-Mixed\nMarathi", "Dialectal\nMarathi"]
    b_cat = [cmp_data["language_category_before"].get(c, 0) for c in cats]
    a_cat = [cmp_data["language_category_after"].get(c, 0) for c in cats]

    x1 = np.arange(len(cats))
    w = 0.35
    r1 = ax1.bar(x1 - w / 2, b_cat, w, label="Before Fix", color="#E05A47")
    r2 = ax1.bar(x1 + w / 2, a_cat, w, label="After Fix", color="#2E86AB")
    ax1.set_title("Language Category (Before vs. After)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Number of Records", fontsize=10)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cat_labels, fontsize=9.5)
    ax1.set_ylim(0, 980)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=9)

    for bar in list(r1) + list(r2):
        h = bar.get_height()
        ax1.annotate(
            f"{h}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Subplot 2: Sentence Type
    stypes = ["declarative", "exclamatory", "interrogative"]
    s_labels = ["Declarative", "Exclamatory", "Interrogative"]
    b_st = [cmp_data["sentence_type_before"].get(s, 0) for s in stypes]
    a_st = [cmp_data["sentence_type_after"].get(s, 0) for s in stypes]

    x2 = np.arange(len(stypes))
    s1 = ax2.bar(x2 - w / 2, b_st, w, label="Before Fix", color="#8D99AE")
    s2 = ax2.bar(x2 + w / 2, a_st, w, label="After Fix", color="#3A86FF")
    ax2.set_title("Sentence Type (Before vs. After)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Number of Records", fontsize=10)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(s_labels, fontsize=9.5)
    ax2.set_ylim(0, 1400)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=9)

    for bar in list(s1) + list(s2):
        h = bar.get_height()
        ax2.annotate(
            f"{h}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle(
        "MahaChat Corpus Labeling Comparison (Before N=998 vs. Rebuilt Real DB N=1,496)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out = OUTPUTS_DIR / "comparison_categories_before_after.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_benchmark_performance(bench_data: dict) -> Path:
    classes = list(bench_data["per_class"].keys())
    precision = [bench_data["per_class"][c]["precision"] * 100 for c in classes]
    recall = [bench_data["per_class"][c]["recall"] * 100 for c in classes]
    f1 = [bench_data["per_class"][c]["f1"] * 100 for c in classes]
    supports = [bench_data["per_class"][c]["support"] for c in classes]

    x = np.arange(len(classes))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5), dpi=150)
    b1 = ax.bar(x - w, precision, w, label="Precision (%)", color="#2A9D8F")
    b2 = ax.bar(x, recall, w, label="Recall (%)", color="#264653")
    b3 = ax.bar(x + w, f1, w, label="F1-Score (%)", color="#E9C46A")

    ax.set_title(
        f"Real-Data Dialect Classifier Benchmark (N = {bench_data['total_samples']}, "
        f"Accuracy = {bench_data['accuracy']*100:.1f}%, Macro-F1 = {bench_data['macro_f1']:.2f})",
        fontsize=12.0,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={s})" for c, s in zip(classes, supports)], fontsize=9.5)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", frameon=True, fontsize=9.5, ncol=3)

    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        ax.annotate(
            f"{h:.0f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    plt.tight_layout()
    out = OUTPUTS_DIR / "dialect_benchmark_performance.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    cmp_data = load_json("dialect_cleaning_comparison.json")
    bench_name = "dialect_classifier_benchmark_fixed.json" if (OUTPUTS_DIR / "dialect_classifier_benchmark_fixed.json").exists() else "dialect_classifier_benchmark.json"
    bench_data = load_json(bench_name)
    p1 = plot_dialect_before_after(cmp_data)
    p2 = plot_categories_before_after(cmp_data)
    p3 = plot_benchmark_performance(bench_data)
    print("Generated charts:")
    for p in (p1, p2, p3):
        print(" -", p)
