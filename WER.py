"""
Author: Thayabaran Kathiresan
Date: 05-02-2026

Function Description:
---------------------
This script computes Word Error Rate (WER) between ground truth and ASR-predicted
transcripts. WER is calculated as:

    WER = (S + D + I) / N

where S = substitutions, D = deletions, I = insertions, and N = number of words
in the ground truth. The script uses a dynamic-programming Levenshtein alignment
at the word level and exports per-row WER (and optionally S/D/I counts) to a CSV
file for downstream analysis.

Inputs:
-------
- A CSV file (e.g., `data_sheet.csv`) containing:
    * 'Ground_Truth'  - Reference transcription text
    * 'Prediction'    - ASR output transcription text
  Optional (recommended) columns if present:
    * 'Filename'
    * 'ASR_Model'

Outputs:
--------
- A CSV file (e.g., `wer_results.csv`) with columns:
    * Filename (if present in input)
    * ASR_Model (if present in input)
    * Ground_Truth
    * Prediction
    * WER
    * Substitutions
    * Deletions
    * Insertions
    * N_Words_GT

Note:
-----
This work is part of Redenlab's ASR evaluation study.
"""

# Optional: install packages if needed
# pip install pandas numpy

import pandas as pd
import numpy as np
import re


# -------------------------
# Helpers
# -------------------------
_WORD_RE = re.compile(r"\b\w+\b", flags=re.UNICODE)


def normalize_text(text) -> str:
    """
    Minimal, reproducible normalization:
    - Convert NaN/None to empty string
    - Lowercase
    - Extract word tokens via regex (keeps alphanumerics)
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    return str(text).lower().strip()


def tokenize(text: str) -> list[str]:
    text = normalize_text(text)
    return _WORD_RE.findall(text)


def wer_counts(ref_words: list[str], hyp_words: list[str]) -> tuple[int, int, int, int]:
    """
    Compute word-level Levenshtein alignment counts:
    Returns (S, D, I, N) where N = len(ref_words).
    """
    n = len(ref_words)
    m = len(hyp_words)

    # DP cost table
    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(1, n + 1):
        dp[i, 0] = i
    for j in range(1, m + 1):
        dp[0, j] = j

    # Backpointer table: 0=OK/diag, 1=sub, 2=del, 3=ins
    bp = np.zeros((n + 1, m + 1), dtype=np.int8)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[i, j] = dp[i - 1, j - 1]
                bp[i, j] = 0
            else:
                sub = dp[i - 1, j - 1] + 1
                delete = dp[i - 1, j] + 1
                insert = dp[i, j - 1] + 1
                best = min(sub, delete, insert)
                dp[i, j] = best
                # Tie-breaking: prefer substitution, then deletion, then insertion
                if best == sub:
                    bp[i, j] = 1
                elif best == delete:
                    bp[i, j] = 2
                else:
                    bp[i, j] = 3

    # Backtrace to count ops
    i, j = n, m
    S = D = I = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and bp[i, j] in (0, 1):
            if bp[i, j] == 1:
                S += 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or bp[i, j] == 2):
            D += 1
            i -= 1
        else:
            I += 1
            j -= 1

    return S, D, I, n


def compute_wer(ref: str, hyp: str) -> tuple[float, int, int, int, int]:
    """
    Compute WER and counts for a single pair of strings.
    Returns (WER, S, D, I, N).
    """
    ref_words = tokenize(ref)
    hyp_words = tokenize(hyp)

    S, D, I, N = wer_counts(ref_words, hyp_words)
    if N == 0:
        return (np.nan, S, D, I, N)

    wer = (S + D + I) / N
    return (round(float(wer), 6), S, D, I, N)


def compute_wer_from_csv(input_csv: str, output_csv: str) -> None:
    """
    Load transcript pairs from CSV, compute WER per row, and export to CSV.
    """
    df = pd.read_csv(input_csv)

    # Validate required columns
    required_cols = {"Ground_Truth", "Prediction"}
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}. Available columns: {list(df.columns)}")

    # Compute
    results = df.apply(
        lambda r: compute_wer(r.get("Ground_Truth", ""), r.get("Prediction", "")),
        axis=1,
        result_type="expand",
    )
    results.columns = ["WER", "Substitutions", "Deletions", "Insertions", "N_Words_GT"]

    # Build output
    out_cols = []
    for optional in ["Filename", "ASR_Model"]:
        if optional in df.columns:
            out_cols.append(optional)

    out_df = df[out_cols + ["Ground_Truth", "Prediction"]].copy()
    out_df = pd.concat([out_df, results], axis=1)

    out_df.to_csv(output_csv, index=False)
    print(f"Saved to: {output_csv}")


# -------------------------
# Usage
# -------------------------
if __name__ == "__main__":
    input_path = "/to/input/folder/path/data_sheet.csv"
    output_path = "/to/output/folder/path/wer_results.csv"
    compute_wer_from_csv(input_path, output_path)
