# ASR Multi-Metric Evaluation Toolkit (Clinical Speech)

This repository provides a lightweight pipeline to evaluate automatic speech recognition (ASR) outputs using multiple complementary metrics beyond Word Error Rate (WER), including syntactic, semantic, and distributional measures.

It is designed for clinical / atypical speech settings (e.g., dementia, dysarthria), where WER alone may not capture clinically meaningful distortions.

---

## Features

- **WER**: word-level edit operations (S/D/I) and WER per transcript pair.
- **POS-sqWER**: POS-tag sequence error rate (POS-level Levenshtein WER).
- **POS-MDE**: POS distribution mismatch / per-tag distribution differences between GT and ASR.
- **Sentence embedding cosine distance**: semantic distance between GT and ASR transcripts using SentenceTransformers.

---

## Requirements

- Python 3.9+
- Recommended: a virtual environment (conda or venv)

Install dependencies:

```bash
pip install -r requirements.txt
# ASR_MultiMetric_Evaluation
