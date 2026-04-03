"""
Step 3: Human Evaluation for Machine Translation (EN → HI)
============================================================
Requirements:
    pip install pandas openpyxl numpy

Criteria:
  - Fluency: How natural and grammatically correct is the Hindi output?
  - Adequacy: How much of the source meaning is preserved in the translation?
  - Terminology: Are domain-specific terms and named entities translated correctly?

Usage:
    python step3_human_evaluation.py generate   # Create annotation sheets
    python step3_human_evaluation.py process    # Process completed annotations
"""

import sys
import os
import json
import random
import pandas as pd
import numpy as np
from itertools import combinations

OUTPUT_DIR = "outputs"
NUM_EVALUATORS = 5
SEED = 42
CRITERIA = ["fluency", "adequacy", "terminology"]


def generate_annotation_sheets():
    """Create Excel annotation workbooks for each evaluator."""
    print("Loading translations and source sentences...")
    with open(os.path.join(OUTPUT_DIR, "translations.json"), encoding="utf-8") as f:
        translations = json.load(f)
    with open(os.path.join(OUTPUT_DIR, "source_sentences.json"), encoding="utf-8") as f:
        sources = json.load(f)

    src_lookup = {s["sentence_id"]: s["source_en"] for s in sources}
    ref_lookup = {s["sentence_id"]: s["reference_hi"] for s in sources}

    sentence_ids = sorted(set(t["sentence_id"] for t in translations))

    for evaluator_id in range(1, NUM_EVALUATORS + 1):
        rng = random.Random(SEED + evaluator_id)
        rows = []

        for sid in sentence_ids:
            sent_trans = [t for t in translations if t["sentence_id"] == sid]
            rng.shuffle(sent_trans)

            for rank, t in enumerate(sent_trans, 1):
                rows.append({
                    "sentence_id": sid,
                    "source_english": src_lookup[sid],
                    "reference_hindi": ref_lookup[sid],
                    "presentation_order": rank,
                    "system_id": t["model"],
                    "translation_hindi": t["translation_hi"],
                    "fluency (1-5)": "",
                    "adequacy (1-5)": "",
                    "terminology (1-5)": "",
                    "notes": "",
                })

        df = pd.DataFrame(rows)

        path = os.path.join(OUTPUT_DIR, f"annotation_evaluator_{evaluator_id}.xlsx")
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            # Instructions
            instructions = pd.DataFrame({"Instructions": [
                "HUMAN EVALUATION — ENGLISH TO HINDI MACHINE TRANSLATION",
                "",
                "Rate each translation on a 1-5 scale for each criterion.",
                "Read the source English sentence and the reference Hindi translation first.",
                "",
                "FLUENCY (1-5):",
                "  1 = Incomprehensible, broken Hindi",
                "  2 = Many grammatical errors, difficult to read",
                "  3 = Understandable but unnatural phrasing",
                "  4 = Good Hindi with minor issues",
                "  5 = Perfectly natural, fluent Hindi",
                "",
                "ADEQUACY (1-5):",
                "  1 = None of the meaning is preserved",
                "  2 = Little of the meaning is preserved",
                "  3 = Much of the meaning is preserved, some loss",
                "  4 = Most of the meaning is preserved",
                "  5 = All meaning is fully and accurately preserved",
                "",
                "TERMINOLOGY (1-5):",
                "  1 = Named entities and terms are completely wrong",
                "  2 = Most terms are mistranslated or missing",
                "  3 = Some terms are correct, others wrong/missing",
                "  4 = Most terms correctly handled, minor issues",
                "  5 = All named entities and domain terms are perfectly handled",
                "",
                "PROCEDURE:",
                "  1. Read the English source sentence",
                "  2. Optionally glance at the Hindi reference",
                "  3. Read each system translation",
                "  4. Rate on all 3 criteria",
                "  5. Use the 'notes' column for observations",
            ]})
            instructions.to_excel(writer, sheet_name="Instructions", index=False)

            # Annotation sheet (hide system_id)
            ann_df = df.drop(columns=["system_id"])
            ann_df.to_excel(writer, sheet_name="Annotations", index=False)

            # Hidden key
            key_df = df[["sentence_id", "presentation_order", "system_id"]]
            key_df.to_excel(writer, sheet_name="KEY_DO_NOT_SHARE", index=False)

        print(f"  Created: {path}")

    print(f"\nGenerated {NUM_EVALUATORS} annotation workbooks.")
    print("Distribute to evaluators. They fill in score columns (1-5).")


def krippendorff_alpha(data_matrix):
    """Compute Krippendorff's alpha for ordinal data."""
    units = ~np.isnan(data_matrix)
    n_items = data_matrix.shape[1]

    Do = 0.0
    n_pairs = 0
    for j in range(n_items):
        vals = data_matrix[:, j][units[:, j]]
        if len(vals) < 2:
            continue
        for a, b in combinations(vals, 2):
            Do += (a - b) ** 2
            n_pairs += 1
    if n_pairs == 0:
        return 0.0
    Do /= n_pairs

    all_vals = data_matrix[units]
    De = 0.0
    n_total = 0
    for a, b in combinations(all_vals, 2):
        De += (a - b) ** 2
        n_total += 1
    if n_total == 0:
        return 0.0
    De /= n_total
    if De == 0:
        return 1.0
    return 1.0 - (Do / De)


def process_annotations():
    """Read completed annotation files and compute results."""
    print("Processing completed annotations...")
    all_scores = []

    for evaluator_id in range(1, NUM_EVALUATORS + 1):
        ann_path = os.path.join(OUTPUT_DIR, f"annotation_evaluator_{evaluator_id}.xlsx")
        if not os.path.exists(ann_path):
            print(f"  WARNING: {ann_path} not found, skipping.")
            continue

        ann_df = pd.read_excel(ann_path, sheet_name="Annotations")
        key_df = pd.read_excel(ann_path, sheet_name="KEY_DO_NOT_SHARE")
        merged = ann_df.merge(key_df, on=["sentence_id", "presentation_order"], how="left")

        for _, row in merged.iterrows():
            scores = {}
            for crit in CRITERIA:
                col = f"{crit} (1-5)"
                val = row.get(col, np.nan)
                try:
                    val = float(val)
                    if val < 1 or val > 5:
                        val = np.nan
                except (ValueError, TypeError):
                    val = np.nan
                scores[crit] = val

            all_scores.append({
                "evaluator_id": evaluator_id,
                "sentence_id": row["sentence_id"],
                "model": row["system_id"],
                **scores,
            })

        print(f"  Loaded evaluator {evaluator_id}: {len(ann_df)} annotations")

    if not all_scores:
        print("No annotation files found.")
        return

    scores_df = pd.DataFrame(all_scores)
    scores_df.to_csv(os.path.join(OUTPUT_DIR, "human_scores_raw.csv"), index=False)

    # Inter-Annotator Agreement
    print("\n" + "=" * 60)
    print("INTER-ANNOTATOR AGREEMENT (Krippendorff's alpha)")
    print("=" * 60)

    items = scores_df.groupby(["sentence_id", "model"]).ngroup()
    scores_df["item_id"] = items
    n_items = scores_df["item_id"].nunique()
    evaluator_ids = sorted(scores_df["evaluator_id"].unique())

    for crit in CRITERIA:
        matrix = np.full((len(evaluator_ids), n_items), np.nan)
        for r_idx, ev_id in enumerate(evaluator_ids):
            ev_data = scores_df[scores_df["evaluator_id"] == ev_id]
            for _, row in ev_data.iterrows():
                matrix[r_idx, row["item_id"]] = row[crit]
        alpha = krippendorff_alpha(matrix)
        print(f"  {crit:20s}: alpha = {alpha:.3f}")

    # Aggregate
    print("\n" + "=" * 60)
    print("HUMAN SCORES BY MODEL")
    print("=" * 60)

    model_means = scores_df.groupby("model")[CRITERIA].mean().round(3)
    model_means["overall"] = model_means[CRITERIA].mean(axis=1).round(3)
    print(model_means.to_string())
    model_means.to_csv(os.path.join(OUTPUT_DIR, "human_scores_by_model.csv"))

    summary_means = (
        scores_df.groupby(["sentence_id", "model"])[CRITERIA]
        .mean().round(3).reset_index()
    )
    summary_means.to_csv(os.path.join(OUTPUT_DIR, "human_scores_per_summary.csv"), index=False)

    print(f"\nSaved: human_scores_raw.csv, human_scores_by_model.csv, human_scores_per_summary.csv")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python step3_human_evaluation.py generate")
        print("  python step3_human_evaluation.py process")
        sys.exit(1)

    mode = sys.argv[1].lower()
    if mode == "generate":
        generate_annotation_sheets()
    elif mode == "process":
        process_annotations()
    else:
        print(f"Unknown mode: {mode}")
