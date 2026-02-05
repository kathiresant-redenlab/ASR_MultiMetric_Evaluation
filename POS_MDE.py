"""
Author: Thayabaran Kathiresan
Date: 05-02-2026

Function Description:
---------------------
This script computes Part-of-Speech (POS) distribution comparisons between
ground truth and ASR-predicted transcripts. It uses the Stanza NLP library for
POS tagging, then estimates per-tag proportions (UPOS) for each transcript and
outputs a long-format table containing ground-truth proportion, ASR proportion,
and their difference (ASR - GT) for every POS tag observed in either text.

Inputs:
-------
- A CSV file (e.g., `ASR_trans.csv`) containing:
    * 'Filename'      - Audio/text identifier (sometimes BOM-prefixed)
    * 'ASR_Model'     - Name of the ASR system
    * 'Ground_Truth'  - Reference transcription text
    * 'Prediction'    - ASR output transcription text

Outputs:
--------
- A CSV file (e.g., `stanza_pos_analysis_comparison.csv`) with columns:
    * Filename
    * ASR_Model
    * POS_Tag
    * GT_Perc   - Proportion of POS_Tag in Ground_Truth
    * ASR_Perc  - Proportion of POS_Tag in Prediction
    * Diff      - ASR_Perc - GT_Perc

Note:
-----
This work is part of Redenlab's ASR evaluation study.
"""

# Optional: install packages if needed
# pip install stanza

import csv
from collections import Counter
import stanza

# -------------------------
# Stanza setup (run once)
# -------------------------
# Comment out the download line after the first successful run.
stanza.download("en")
nlp = stanza.Pipeline(lang="en", processors="tokenize,pos", use_gpu=False)


# -------------------------
# Helpers
# -------------------------
def compute_pos_distribution(text: str) -> dict:
    """
    Compute normalized UPOS distribution for a given text.

    Returns:
        dict: {UPOS_tag: proportion}, proportions sum to 1 (if tokens exist).
    """
    if text is None:
        return {}
    text = str(text).strip()
    if not text:
        return {}

    doc = nlp(text)
    pos_counts = Counter()

    for sent in doc.sentences:
        for word in sent.words:
            if word.upos:
                pos_counts[word.upos] += 1

    total = sum(pos_counts.values())
    if total == 0:
        return {}

    return {tag: count / total for tag, count in pos_counts.items()}


def get_filename_fieldnames(reader_fieldnames):
    """
    Handles BOM-prefixed header variations for 'Filename'.
    """
    if "Filename" in reader_fieldnames:
        return "Filename"
    # Common BOM-prefixed variant seen in some CSV exports
    if "\ufeffFilename" in reader_fieldnames:
        return "\ufeffFilename"
    raise KeyError(
        "Could not find a 'Filename' column. Available columns: "
        + ", ".join(reader_fieldnames)
    )


def process_and_save(input_csv: str, output_csv: str) -> None:
    """
    Read transcripts from input_csv, compute POS distributions for GT and ASR,
    and write long-format per-tag comparison rows to output_csv.
    """
    # Read input
    with open(input_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("Input CSV appears to have no header row.")

        filename_col = get_filename_fieldnames(reader.fieldnames)

        required = {filename_col, "ASR_Model", "Ground_Truth", "Prediction"}
        missing = [c for c in required if c not in reader.fieldnames]
        if missing:
            raise KeyError(
                f"Missing required columns: {missing}. "
                f"Available columns: {reader.fieldnames}"
            )

        data = list(reader)

    output_rows = []

    # Process rows
    for row in data:
        fname = row[filename_col]
        model = row["ASR_Model"]
        gt = row.get("Ground_Truth", "")
        pred = row.get("Prediction", "")

        gt_dist = compute_pos_distribution(gt)
        pred_dist = compute_pos_distribution(pred)
        all_tags = sorted(set(gt_dist) | set(pred_dist))

        for tag in all_tags:
            gt_val = round(gt_dist.get(tag, 0.0), 4)
            pred_val = round(pred_dist.get(tag, 0.0), 4)
            diff = round(pred_val - gt_val, 4)

            output_rows.append(
                {
                    "Filename": fname,
                    "ASR_Model": model,
                    "POS_Tag": tag,
                    "GT_Perc": gt_val,
                    "ASR_Perc": pred_val,
                    "Diff": diff,
                }
            )

    # Write output (even if empty, write header)
    fieldnames = ["Filename", "ASR_Model", "POS_Tag", "GT_Perc", "ASR_Perc", "Diff"]
    with open(output_csv, "w", newline="", encoding="utf-8") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Saved to: {output_csv}")


# -------------------------
# Usage
# -------------------------
if __name__ == "__main__":
    input_path = "/to/input/folder/path/file.csv"
    output_path = "/to/output/folder/path/file.csv"
    process_and_save(input_path, output_path)
