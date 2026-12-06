# ChestScan CNN Evaluation Report

**Date:** 2026-12-06
**Dataset:** `data/evaluation_dataset.json`
**Samples Evaluated:** 100
**Failed Samples:** 0
**Evaluation Time:** 11.22s

## 1. Overall Metrics
- **Accuracy:** 98.00%
- **Weighted Precision:** 98.08%
- **Weighted Recall:** 98.00%
- **Weighted F1-Score:** 97.98%

## 2. Per-Class Performance
| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| covid | 0.96 | 1.00 | 0.98 | 25 |
| lung opacity | 1.00 | 1.00 | 1.00 | 25 |
| normal | 1.00 | 0.92 | 0.96 | 25 |
| viral pneumonia | 0.96 | 1.00 | 0.98 | 25 |

## 3. Confusion Matrix
| True \ Predicted | covid | lung opacity | normal | viral pneumonia |
|---|---|---|---|---|
| **covid** | 25 | 0 | 0 | 0 |
| **lung opacity** | 0 | 25 | 0 | 0 |
| **normal** | 1 | 0 | 23 | 1 |
| **viral pneumonia** | 0 | 0 | 0 | 25 |
