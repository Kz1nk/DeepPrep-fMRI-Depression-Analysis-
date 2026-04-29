# DeepPrep fMRI Depression Analysis

This repository contains the analysis code for a depression-classification workflow built on top of DeepPrep outputs.

## Project summary

The pipeline takes DeepPrep-preprocessed MRI/fMRI outputs and:

1. extracts structural, subcortical, and functional-connectivity features
2. builds labels from dataset metadata
3. trains a classifier
4. predicts a depression-confidence score for each subject

## Dataset used

The implementation on the FABRIC node was run using:

- OpenNeuro dataset: `ds002748`
- DeepPrep output directory: `ds002748_deepprep_out_surfaceonly`

## Main files

- `deepprep_analysis_pipeline.py` — main CLI pipeline
- `requirements.txt` — Python dependencies
- `labels_template.csv` — template/example labels file
- `README.md` — project overview and usage

## Pipeline commands

### 1. Extract features

```bash
python deepprep_analysis_pipeline.py extract \
  --deepprep-root /path/to/deepprep_output \
  --out-csv /path/to/features.csv \
  --summary-json /path/to/extract_summary.json
```

### 2. Build labels

```bash
python deepprep_analysis_pipeline.py build-labels \
  --bids-root /path/to/bids_root \
  --out-csv /path/to/labels.csv
```

### 3. Train model

```bash
python deepprep_analysis_pipeline.py train \
  --features-csv /path/to/features.csv \
  --labels-csv /path/to/labels.csv \
  --label-column depression_label \
  --model-out /path/to/depression_model.joblib \
  --metrics-out /path/to/train_metrics.json
```

### 4. Predict one subject

```bash
python deepprep_analysis_pipeline.py predict \
  --deepprep-root /path/to/deepprep_output \
  --model-in /path/to/depression_model.joblib \
  --subject-id sub-01 \
  --output-json /path/to/sub-01_prediction.json
```

## Notes

- The DeepPrep run that completed successfully used the workaround:
  - `--bold_volume_space None`
- The current implementation is a working end-to-end prototype.
- Model performance can be improved with better feature engineering, tuning, and validation.
