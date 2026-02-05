"""
Author: Thayabaran Kathiresan  
Date: 03-06-2025

Function Description:
---------------------
This script performs part-of-speech (POS) tagging on ground truth and predicted transcripts,
and computes the POS-level Word Error Rate (POS_WER) using Levenshtein distance. 
It uses the Stanza NLP library for POS tagging and compares the POS sequence of predicted
text against ground truth to estimate POS-related ASR errors.

Inputs:
-------
- An Excel file (`POS_WER_Input.xlsx`) with two columns:
    * 'Ground_Truth' - Reference transcription text
    * 'Prediction' - ASR output transcription text

Outputs:
--------
- An Excel file (`POS_WER_output.xlsx`) with the following columns:
    * Ground_Truth
    * Prediction
    * POS_Ground_Truth - POS tags for the ground truth
    * POS_Prediction - POS tags for the prediction
    * POS_WER - Levenshtein-based Word Error Rate at the POS level

Note:
-----
This work is part of Redenlab's ASR evaluation study.
"""

# Optional: install packages if needed
# pip install pandas stanza openpyxl python-Levenshtein

import stanza
import pandas as pd
import numpy as np
from Levenshtein import distance as levenshtein_distance

# Download and initialize Stanza English model (run once)
stanza.download('en')  # comment if already downloaded
nlp = stanza.Pipeline('en', processors='tokenize,pos', use_gpu=False)

# Load Excel
input_file = "/to/input/folder/file/path.xlsx"  # replace with your actual path
df = pd.read_excel(input_file)

# POS tag extractor
def get_pos(text):
    if pd.isnull(text):
        return ""
    doc = nlp(text)
    return " ".join([word.upos for sent in doc.sentences for word in sent.words])

def clean_pos_sequence(pos_sequence, exclude_tags={"NUM", "X", "PUNCT", "SYM"}):
    """
    Remove unwanted POS tags from a sequence.
    
    Parameters:
    - pos_sequence: List of POS tags (e.g., ['NOUN', 'VERB', 'NUM', 'X'])
    - exclude_tags: Set of tags to be removed
    
    Returns:
    - Filtered list of POS tags
    """
    return [tag for tag in pos_sequence if tag not in exclude_tags]

# Compute WER between two POS tag sequences
def compute_wer(pos_gt, pos_pred):

    gt_list = pos_gt.split()
    gt_list = clean_pos_sequence(gt_list)
    pred_list = pos_pred.split()
    pred_list = clean_pos_sequence(pred_list)
    if not gt_list:
        return np.nan
    edit_distance = levenshtein_distance(gt_list, pred_list)
    return round(edit_distance / len(gt_list), 4)

# Apply POS tagging
df['POS_Ground_Truth'] = df['Ground_Truth'].apply(get_pos)
df['POS_Prediction'] = df['Prediction'].apply(get_pos)

# Compute POS_WER
df['POS_WER'] = df.apply(
    lambda row: compute_wer(row['POS_Ground_Truth'], row['POS_Prediction']),
    axis=1
)

# Save results
output_file = "/to/output/folder/file/path.xlsx" 
df.to_excel(output_file, index=False)
print(f"Saved to: {output_file}")
