"""
Author: Thayabaran Kathiresan
Date: 05-02-2026

Function Description:
---------------------
This script computes sentence-embedding cosine distance between ground truth and
ASR-predicted transcripts. It uses a SentenceTransformer model to generate embeddings
for each transcript pair, then calculates cosine similarity and cosine distance
(1 - similarity). Results are exported as a CSV for downstream analysis.

Inputs:
-------
- A CSV file (e.g., `data_sheet.csv`) containing:
    * 'Filename'      - Audio/text identifier (optional but recommended)
    * 'ASR_Model'     - Name of the ASR system (optional but recommended)
    * 'Ground_Truth'  - Reference transcription text
    * 'Prediction'    - ASR output transcription text

Outputs:
--------
- A CSV file (e.g., `embedding_cosine_distance.csv`) with columns:
    * Filename (if present in input)
    * ASR_Model (if present in input)
    * Ground_Truth
    * Prediction
    * Cosine_Similarity
    * Cosine_Distance

Note:
-----
This work is part of Redenlab's ASR evaluation study.
"""

# Optional: install packages if needed
# pip install pandas sentence-transformers numpy

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer


# -------------------------
# Helpers
# -------------------------
def safe_text(x) -> str:
    """Convert possible NaN/None to a safe string for embedding."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return str(x)


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Compute row-wise cosine similarity between two embedding matrices a and b.
    a and b must have the same shape: (n_samples, embedding_dim).
    """
    a_norm = np.linalg.norm(a, axis=1) + eps
    b_norm = np.linalg.norm(b, axis=1) + eps
    sim = np.sum(a * b, axis=1) / (a_norm * b_norm)
    return sim


def compute_embedding_cosine_distance(
    input_csv: str,
    output_csv: str,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
) -> None:
    """
    Load transcript pairs from CSV, compute sentence embeddings, then export cosine
    similarity and cosine distance (1 - similarity) to CSV.
    """
    df = pd.read_csv(input_csv)

    # Validate required columns
    required_cols = {"Ground_Truth", "Prediction"}
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}. Available columns: {list(df.columns)}")

    # Load model
    model = SentenceTransformer(model_name)

    # Prepare text
    gt_texts = df["Ground_Truth"].apply(safe_text).tolist()
    asr_texts = df["Prediction"].apply(safe_text).tolist()

    # Compute embeddings (batched)
    gt_emb = model.encode(
        gt_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=True,
    )
    asr_emb = model.encode(
        asr_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=True,
    )

    # Compute cosine similarity + distance
    cosine_sim = cosine_similarity_matrix(gt_emb, asr_emb)
    cosine_dist = 1.0 - cosine_sim

    # Build output dataframe
    out_cols = []
    for optional in ["Filename", "ASR_Model"]:
        if optional in df.columns:
            out_cols.append(optional)

    out_df = df[out_cols + ["Ground_Truth", "Prediction"]].copy()
    out_df["Cosine_Similarity"] = np.round(cosine_sim.astype(float), 6)
    out_df["Cosine_Distance"] = np.round(cosine_dist.astype(float), 6)

    # Save
    out_df.to_csv(output_csv, index=False)
    print(f"Saved to: {output_csv}")


# -------------------------
# Usage
# -------------------------
if __name__ == "__main__":
    input_path = "/to/input/folder/path/data_sheet.csv"
    output_path = "/to/output/folder/path/embedding_cosine_distance.csv"
    compute_embedding_cosine_distance(input_path, output_path)
