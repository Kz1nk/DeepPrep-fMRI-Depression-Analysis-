#!/usr/bin/env python3
"""DeepPrep output analysis pipeline.

This script implements the analysis stage described by the user's major project:
- extract cortical features from FreeSurfer-style Recon stats
- extract subcortical features from aseg/brainvol stats
- extract resting-state functional connectivity features from DeepPrep fsaverage6 surface outputs
- train a depression classifier that outputs confidence scores
- predict on a single preprocessed subject

It is designed around the DeepPrep output structure documented by DeepPrep and the
project paper's stated goal of using cortical, subcortical, and functional
connectivity features to train a classifier.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# Optional third-party imports are pulled inside functions where possible so the
# script can still show helpful messages if dependencies are missing.

DEFAULT_APARC = "aparc"
DEFAULT_BOLD_SPACE = "fsaverage6"
DEFAULT_TASK = "rest"


class AnalysisError(RuntimeError):
    """Raised for predictable pipeline/data problems."""


def _require_package(package: str, import_name: Optional[str] = None) -> Any:
    name = import_name or package
    try:
        return __import__(name)
    except ImportError as exc:
        raise AnalysisError(
            f"Missing required package '{package}'. Install it before running this script."
        ) from exc


def _load_numpy_pandas():
    np = _require_package("numpy", "numpy")
    pd = _require_package("pandas", "pandas")
    return np, pd


@dataclass
class FeatureConfig:
    deepprep_root: Path
    aparc_name: str = DEFAULT_APARC
    bold_space: str = DEFAULT_BOLD_SPACE
    task: str = DEFAULT_TASK
    include_functional: bool = True
    functional_annotation_root: Optional[Path] = None
    fisher_z_clip: float = 0.999999

    @property
    def bold_root(self) -> Path:
        return self.deepprep_root / "BOLD"

    @property
    def recon_root(self) -> Path:
        return self.deepprep_root / "Recon"

    @property
    def annotation_root(self) -> Path:
        if self.functional_annotation_root is not None:
            return self.functional_annotation_root
        return self.recon_root / self.bold_space / "label"


# -------------------------
# FreeSurfer stats parsing
# -------------------------

def _parse_measure_line(line: str) -> Optional[Tuple[str, float]]:
    if not line.startswith("# Measure "):
        return None
    parts = [part.strip() for part in line[10:].split(",")]
    if len(parts) < 4:
        return None
    measure_name = parts[1]
    raw_value = parts[3]
    try:
        value = float(raw_value)
    except ValueError:
        return None
    key = f"measure__{measure_name}"
    return key, value


def parse_aseg_stats(stats_path: Path) -> Dict[str, float]:
    features: Dict[str, float] = {}
    if not stats_path.exists():
        raise AnalysisError(f"Missing aseg stats file: {stats_path}")

    col_names: List[str] = []
    with stats_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            measure = _parse_measure_line(line)
            if measure:
                key, value = measure
                features[f"subcortical__{key}"] = value
                continue

            if line.startswith("# ColHeaders"):
                col_names = line.replace("# ColHeaders", "", 1).strip().split()
                continue

            if line.startswith("#"):
                continue

            parts = line.split()
            if not col_names or len(parts) < len(col_names):
                continue

            row = dict(zip(col_names, parts))
            struct_name = row.get("StructName")
            if not struct_name:
                continue

            for key, raw_value in row.items():
                if key in {"Index", "SegId", "StructName"}:
                    continue
                try:
                    value = float(raw_value)
                except ValueError:
                    continue
                features[f"subcortical__{struct_name}__{key}"] = value

    return features


def parse_dseg_fallback(subject_id: str, deepprep_root: Path) -> Dict[str, float]:
    """Fallback subcortical/tissue features when aseg.stats is unavailable.

    Uses the BIDS-derivative anatomical segmentation outputs produced by DeepPrep
    in BOLD/sub-*/anat. This keeps the analysis runnable on the user's completed
    surface-only DeepPrep outputs, which may omit FreeSurfer aseg.stats.
    """
    np, _ = _load_numpy_pandas()
    nib = _load_nibabel()

    anat_dir = deepprep_root / 'BOLD' / subject_id / 'anat'
    dseg_path = anat_dir / f'{subject_id}_dseg.nii.gz'
    if not dseg_path.exists():
        raise AnalysisError(
            f"Missing both aseg.stats and dseg fallback file for {subject_id}: {dseg_path}"
        )

    img = nib.load(str(dseg_path))
    data = np.asarray(img.get_fdata())
    voxel_volume = float(abs(np.linalg.det(img.affine[:3, :3]))) if hasattr(img, 'affine') else 1.0

    features: Dict[str, float] = {
        'subcortical__source__dseg_fallback': 1.0,
        'subcortical__voxel_volume_mm3': voxel_volume,
    }

    unique_labels, counts = np.unique(data.astype(int), return_counts=True)
    for label, count in zip(unique_labels, counts):
        if int(label) <= 0:
            continue
        features[f'subcortical__dseg_label_{int(label)}__voxels'] = float(count)
        features[f'subcortical__dseg_label_{int(label)}__volume_mm3'] = float(count) * voxel_volume

    # Also summarize tissue probability maps when present.
    for tissue in ['CSF', 'GM', 'WM']:
        probseg_path = anat_dir / f'{subject_id}_label-{tissue}_probseg.nii.gz'
        if probseg_path.exists():
            prob_img = nib.load(str(probseg_path))
            prob_data = np.asarray(prob_img.get_fdata(), dtype=np.float64)
            features[f'subcortical__{tissue.lower()}__probseg_sum'] = float(np.nansum(prob_data))
            features[f'subcortical__{tissue.lower()}__probseg_volume_mm3'] = float(np.nansum(prob_data) * voxel_volume)

    brain_mask_path = anat_dir / f'{subject_id}_desc-brain_mask.nii.gz'
    if brain_mask_path.exists():
        brain_mask = np.asarray(nib.load(str(brain_mask_path)).get_fdata()) > 0
        features['subcortical__brain_mask_voxels'] = float(brain_mask.sum())
        features['subcortical__brain_mask_volume_mm3'] = float(brain_mask.sum() * voxel_volume)

    return features


def parse_aparc_stats(stats_path: Path, hemi: str) -> Dict[str, float]:
    features: Dict[str, float] = {}
    if not stats_path.exists():
        raise AnalysisError(f"Missing cortical stats file: {stats_path}")

    col_names: List[str] = []
    with stats_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            measure = _parse_measure_line(line)
            if measure:
                key, value = measure
                features[f"cortical__{hemi}__{key}"] = value
                continue

            if line.startswith("# ColHeaders"):
                col_names = line.replace("# ColHeaders", "", 1).strip().split()
                continue

            if line.startswith("#"):
                continue

            parts = line.split()
            if not col_names or len(parts) < len(col_names):
                continue

            row = dict(zip(col_names, parts))
            region = row.get("StructName") or row.get("name")
            if not region:
                continue

            for key, raw_value in row.items():
                if key in {"StructName", "name"}:
                    continue
                try:
                    value = float(raw_value)
                except ValueError:
                    continue
                features[f"cortical__{hemi}__{region}__{key}"] = value

    return features


# -------------------------
# Functional connectivity
# -------------------------

def _load_nibabel():
    nib = _require_package("nibabel", "nibabel")
    return nib


def _load_joblib():
    try:
        import joblib  # type: ignore
    except ImportError as exc:
        raise AnalysisError("Missing required package 'joblib'.") from exc
    return joblib


def _load_surface_timeseries(func_gii_path: Path):
    np, _ = _load_numpy_pandas()
    nib = _load_nibabel()

    img = nib.load(str(func_gii_path))
    if not hasattr(img, "darrays") or not img.darrays:
        raise AnalysisError(f"No GIFTI data arrays found in {func_gii_path}")

    data = np.vstack([np.asarray(arr.data, dtype=np.float64) for arr in img.darrays])
    return data


def _load_annotation(annot_path: Path):
    np, _ = _load_numpy_pandas()
    _load_nibabel()
    from nibabel.freesurfer.io import read_annot  # type: ignore

    labels, ctab, names = read_annot(str(annot_path))
    decoded_names = [name.decode("utf-8") if isinstance(name, bytes) else str(name) for name in names]
    return np.asarray(labels), decoded_names


def _standardize_timeseries_shape(timeseries, n_vertices: int):
    np, _ = _load_numpy_pandas()
    arr = np.asarray(timeseries, dtype=np.float64)
    if arr.ndim != 2:
        raise AnalysisError(f"Expected 2D surface timeseries, got shape {arr.shape}")

    if arr.shape[1] == n_vertices:
        return arr
    if arr.shape[0] == n_vertices:
        return arr.T
    raise AnalysisError(
        f"Surface timeseries shape {arr.shape} is incompatible with annotation length {n_vertices}"
    )


def _find_confounds_tsv(func_dir: Path, subject_id: str, task: str) -> Optional[Path]:
    patterns = [
        f"{subject_id}_task-{task}_desc-confounds_timeseries.tsv",
        f"{subject_id}_task-{task}_run-*_desc-confounds_timeseries.tsv",
    ]
    for pattern in patterns:
        matches = sorted(func_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def _load_confounds(confounds_path: Optional[Path]):
    np, pd = _load_numpy_pandas()
    if confounds_path is None or not confounds_path.exists():
        return None

    df = pd.read_csv(confounds_path, sep="\t")
    preferred = [
        "trans_x", "trans_y", "trans_z",
        "rot_x", "rot_y", "rot_z",
        "framewise_displacement", "dvars", "std_dvars",
        "csf", "white_matter", "global_signal",
    ]
    cols = [col for col in preferred if col in df.columns]
    if not cols:
        numeric_df = df.select_dtypes(include=["number"])
        cols = list(numeric_df.columns[:20])
    if not cols:
        return None

    confounds = df[cols].copy()
    confounds = confounds.fillna(0.0)
    return np.asarray(confounds, dtype=np.float64)


def _residualize(y, confounds):
    np, _ = _load_numpy_pandas()
    if confounds is None:
        return y
    if y.shape[0] != confounds.shape[0]:
        min_len = min(y.shape[0], confounds.shape[0])
        y = y[:min_len]
        confounds = confounds[:min_len]
    x = np.column_stack([np.ones(confounds.shape[0]), confounds])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    return resid


def _parcel_average(timeseries, labels, names, hemi: str):
    np, _ = _load_numpy_pandas()
    valid_labels = sorted(int(v) for v in np.unique(labels) if int(v) >= 0)
    region_ts: Dict[str, np.ndarray] = {}
    for label_id in valid_labels:
        if label_id >= len(names):
            continue
        region_name = names[label_id]
        clean_name = region_name.replace("ctx-lh-", "").replace("ctx-rh-", "")
        if clean_name.lower() in {"unknown", "corpuscallosum"}:
            continue
        mask = labels == label_id
        if mask.sum() == 0:
            continue
        mean_ts = timeseries[:, mask].mean(axis=1)
        region_ts[f"{hemi}_{clean_name}"] = mean_ts
    if not region_ts:
        raise AnalysisError(f"No parcels found for hemisphere {hemi}")
    return region_ts


def _correlation_features(region_series: Mapping[str, Any], fisher_z_clip: float) -> Dict[str, float]:
    np, _ = _load_numpy_pandas()
    names = sorted(region_series.keys())
    data = np.column_stack([np.asarray(region_series[name], dtype=np.float64) for name in names])
    corr = np.corrcoef(data, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    corr = np.clip(corr, -fisher_z_clip, fisher_z_clip)
    z = np.arctanh(corr)

    features: Dict[str, float] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            features[f"fc__{names[i]}__{names[j]}"] = float(z[i, j])
    return features


def extract_functional_connectivity(subject_id: str, config: FeatureConfig) -> Dict[str, float]:
    func_dir = config.bold_root / subject_id / "func"
    left_path = next(iter(sorted(func_dir.glob(f"{subject_id}_task-{config.task}*_hemi-L_space-{config.bold_space}_bold.func.gii"))), None)
    right_path = next(iter(sorted(func_dir.glob(f"{subject_id}_task-{config.task}*_hemi-R_space-{config.bold_space}_bold.func.gii"))), None)
    if left_path is None or right_path is None:
        raise AnalysisError(
            f"Missing surface functional outputs for {subject_id} in {func_dir}"
        )

    left_annot = config.annotation_root / f"lh.{config.aparc_name}.annot"
    right_annot = config.annotation_root / f"rh.{config.aparc_name}.annot"
    if not left_annot.exists() or not right_annot.exists():
        raise AnalysisError(
            f"Missing annotation files in {config.annotation_root}. Expected {left_annot.name} and {right_annot.name}."
        )

    left_labels, left_names = _load_annotation(left_annot)
    right_labels, right_names = _load_annotation(right_annot)
    left_ts = _standardize_timeseries_shape(_load_surface_timeseries(left_path), len(left_labels))
    right_ts = _standardize_timeseries_shape(_load_surface_timeseries(right_path), len(right_labels))

    confounds = _load_confounds(_find_confounds_tsv(func_dir, subject_id, config.task))
    left_region_ts = _parcel_average(_residualize(left_ts, confounds), left_labels, left_names, "lh")
    right_region_ts = _parcel_average(_residualize(right_ts, confounds), right_labels, right_names, "rh")

    region_ts = {**left_region_ts, **right_region_ts}
    return _correlation_features(region_ts, fisher_z_clip=config.fisher_z_clip)


# -------------------------
# Subject-level extraction
# -------------------------

def subject_ids_from_deepprep(config: FeatureConfig) -> List[str]:
    recon_subjects = [p.name for p in config.recon_root.glob("sub-*") if p.is_dir()]
    bold_subjects = [p.name for p in config.bold_root.glob("sub-*") if p.is_dir()]
    return sorted(set(recon_subjects) & set(bold_subjects))


def extract_subject_features(subject_id: str, config: FeatureConfig) -> Dict[str, Any]:
    features: Dict[str, Any] = {"subject_id": subject_id}

    stats_dir = config.recon_root / subject_id / "stats"
    aseg_path = stats_dir / "aseg.stats"
    if aseg_path.exists():
        features.update(parse_aseg_stats(aseg_path))
    else:
        features.update(parse_dseg_fallback(subject_id, config.deepprep_root))

    features.update(parse_aparc_stats(stats_dir / f"lh.{config.aparc_name}.stats", "lh"))
    features.update(parse_aparc_stats(stats_dir / f"rh.{config.aparc_name}.stats", "rh"))

    if config.include_functional:
        features.update(extract_functional_connectivity(subject_id, config))

    return features


def build_feature_table(
    config: FeatureConfig,
    subject_ids: Optional[Sequence[str]] = None,
    skip_failures: bool = True,
):
    np, pd = _load_numpy_pandas()
    subjects = list(subject_ids) if subject_ids else subject_ids_from_deepprep(config)
    if not subjects:
        raise AnalysisError(f"No matching subjects found under {config.deepprep_root}")

    rows: List[Dict[str, Any]] = []
    failures: Dict[str, str] = {}
    for subject_id in subjects:
        try:
            rows.append(extract_subject_features(subject_id, config))
        except Exception as exc:  # noqa: BLE001 - want subject-level continuation
            if not skip_failures:
                raise
            failures[subject_id] = str(exc)

    if not rows:
        raise AnalysisError(f"No subjects could be processed. Failures: {failures}")

    df = pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)
    if failures:
        df.attrs["failures"] = failures
    return df




# -------------------------
# Label building from BIDS participants.tsv
# -------------------------

def _normalize_text_label(value: Any) -> str:
    return str(value).strip().lower().replace('-', '_').replace(' ', '_')


def _candidate_label_columns(columns: Sequence[str]) -> List[str]:
    preferred = [
        'depression_label', 'diagnosis', 'diagnosis_group', 'group', 'status',
        'dx', 'label', 'depression', 'mdd', 'patient', 'group_id'
    ]
    cols_lower = {c.lower(): c for c in columns}
    ordered: List[str] = []
    for name in preferred:
        if name in cols_lower:
            ordered.append(cols_lower[name])
    for col in columns:
        low = col.lower()
        if col not in ordered and any(token in low for token in ['depress', 'diagn', 'group', 'status', 'mdd', 'control', 'patient', 'label', 'dx']):
            ordered.append(col)
    return ordered


def _infer_binary_mapping(series) -> Tuple[Dict[Any, int], str]:
    _, pd = _load_numpy_pandas()
    non_null = pd.Series(series).dropna()
    unique = list(non_null.unique())
    if len(unique) != 2:
        raise AnalysisError(f'Expected a binary label column, found values: {unique}')

    normalized = {_normalize_text_label(v): v for v in unique}
    positive_keywords = ['depression', 'depressed', 'mdd', 'patient', 'case', '1', 'true', 'yes']
    negative_keywords = ['healthy', 'control', 'hc', '0', 'false', 'no']

    pos_value = None
    neg_value = None
    for norm, original in normalized.items():
        if any(k == norm or k in norm for k in positive_keywords):
            pos_value = original
        if any(k == norm or k in norm for k in negative_keywords):
            neg_value = original

    if pos_value is not None and neg_value is not None and pos_value != neg_value:
        mapping = {neg_value: 0, pos_value: 1}
        return mapping, f'inferred keywords: {neg_value}->0, {pos_value}->1'

    # Fallback: deterministic lexical/numeric ordering
    sorted_unique = sorted(unique, key=lambda v: str(v))
    mapping = {sorted_unique[0]: 0, sorted_unique[1]: 1}
    return mapping, f'fallback order: {sorted_unique[0]}->0, {sorted_unique[1]}->1'


def build_labels_from_bids(
    bids_root: Path,
    out_csv: Path,
    label_column: Optional[str] = None,
    subject_id_column: Optional[str] = None,
    positive_values: Optional[Sequence[str]] = None,
    negative_values: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    _, pd = _load_numpy_pandas()
    participants_path = bids_root / 'participants.tsv'
    if not participants_path.exists():
        raise AnalysisError(f'Missing participants.tsv in {bids_root}')

    df = pd.read_csv(participants_path, sep='	')
    if df.empty:
        raise AnalysisError(f'participants.tsv is empty: {participants_path}')

    if subject_id_column is None:
        for candidate in ['subject_id', 'participant_id', 'participant', 'id']:
            if candidate in df.columns:
                subject_id_column = candidate
                break
    if subject_id_column is None or subject_id_column not in df.columns:
        raise AnalysisError(f'Could not find a subject identifier column in participants.tsv. Columns: {list(df.columns)}')

    if label_column is None:
        candidates = _candidate_label_columns(list(df.columns))
        if not candidates:
            raise AnalysisError(f'Could not infer a diagnosis/group column from participants.tsv. Columns: {list(df.columns)}')
        # Choose the first candidate with exactly two distinct non-null values
        chosen = None
        for candidate in candidates:
            if df[candidate].dropna().nunique() == 2:
                chosen = candidate
                break
        label_column = chosen or candidates[0]

    if label_column not in df.columns:
        raise AnalysisError(f'Label column {label_column!r} not found in participants.tsv. Columns: {list(df.columns)}')

    work = df[[subject_id_column, label_column]].copy()
    work = work.rename(columns={subject_id_column: 'subject_id'})
    work['subject_id'] = work['subject_id'].astype(str).str.strip()

    if positive_values is not None:
        pos = {_normalize_text_label(v) for v in positive_values}
        if negative_values is not None:
            neg = {_normalize_text_label(v) for v in negative_values}
            def map_fn(v: Any) -> int:
                norm = _normalize_text_label(v)
                if norm in pos:
                    return 1
                if norm in neg:
                    return 0
                raise AnalysisError(f'Unexpected label value {v!r} for column {label_column!r}')
            work['depression_label'] = work[label_column].map(map_fn)
            mapping_note = 'manual positive/negative mapping'
        else:
            work['depression_label'] = work[label_column].map(lambda v: 1 if _normalize_text_label(v) in pos else 0)
            mapping_note = 'manual positive mapping; all other values mapped to 0'
    else:
        mapping, mapping_note = _infer_binary_mapping(work[label_column])
        work['depression_label'] = work[label_column].map(mapping).astype(int)

    labels_out = work[['subject_id', 'depression_label']].copy()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    labels_out.to_csv(out_csv, index=False)

    summary = {
        'participants_tsv': str(participants_path),
        'n_subjects': int(len(labels_out)),
        'subject_id_column': subject_id_column,
        'label_column': label_column,
        'mapping': mapping_note,
        'output_csv': str(out_csv),
    }
    return summary

# -------------------------
# Model training / prediction
# -------------------------

def _make_model(random_state: int = 42):
    _require_package("scikit-learn", "sklearn")
    from sklearn.impute import SimpleImputer  # type: ignore
    from sklearn.linear_model import LogisticRegression  # type: ignore
    from sklearn.pipeline import Pipeline  # type: ignore
    from sklearn.preprocessing import StandardScaler  # type: ignore

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=random_state,
                ),
            ),
        ]
    )
    return model


def train_classifier(
    features_csv: Path,
    labels_csv: Path,
    label_column: str,
    model_out: Path,
    metrics_out: Optional[Path] = None,
    id_column: str = "subject_id",
    positive_label: Optional[str] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    np, pd = _load_numpy_pandas()
    joblib = _load_joblib()
    _require_package("scikit-learn", "sklearn")
    from sklearn.metrics import accuracy_score, roc_auc_score  # type: ignore
    from sklearn.model_selection import StratifiedKFold, cross_val_predict  # type: ignore

    features_df = pd.read_csv(features_csv)
    labels_df = pd.read_csv(labels_csv)
    merged = features_df.merge(labels_df[[id_column, label_column]], on=id_column, how="inner")
    if merged.empty:
        raise AnalysisError("No overlapping subjects between features and labels.")

    y_raw = merged[label_column]
    if positive_label is not None:
        y = (y_raw.astype(str) == str(positive_label)).astype(int)
    else:
        unique_values = sorted(pd.Series(y_raw).dropna().unique())
        if len(unique_values) != 2:
            raise AnalysisError(
                f"Expected a binary label column, got values: {unique_values}"
            )
        mapping = {unique_values[0]: 0, unique_values[1]: 1}
        y = y_raw.map(mapping).astype(int)

    feature_cols = [col for col in merged.columns if col not in {id_column, label_column}]
    x = merged[feature_cols]

    model = _make_model(random_state=random_state)
    cv = StratifiedKFold(n_splits=min(5, max(2, int(y.value_counts().min()))), shuffle=True, random_state=random_state)

    probas = cross_val_predict(model, x, y, cv=cv, method="predict_proba")[:, 1]
    preds = (probas >= 0.5).astype(int)

    metrics = {
        "n_subjects": int(len(merged)),
        "n_features": int(len(feature_cols)),
        "positive_rate": float(np.mean(y)),
        "cv_accuracy": float(accuracy_score(y, preds)),
        "cv_roc_auc": float(roc_auc_score(y, probas)),
        "id_column": id_column,
        "label_column": label_column,
    }

    model.fit(x, y)
    artifact = {
        "model": model,
        "feature_columns": feature_cols,
        "id_column": id_column,
        "label_column": label_column,
        "positive_label": positive_label,
        "metrics": metrics,
    }
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_out)

    if metrics_out is not None:
        metrics_out.parent.mkdir(parents=True, exist_ok=True)
        metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


def predict_subject(
    deepprep_root: Path,
    model_in: Path,
    subject_id: str,
    output_json: Optional[Path] = None,
    aparc_name: str = DEFAULT_APARC,
    bold_space: str = DEFAULT_BOLD_SPACE,
    task: str = DEFAULT_TASK,
    include_functional: bool = True,
) -> Dict[str, Any]:
    _, pd = _load_numpy_pandas()
    joblib = _load_joblib()

    artifact = joblib.load(model_in)
    feature_cols: List[str] = artifact["feature_columns"]
    model = artifact["model"]

    config = FeatureConfig(
        deepprep_root=deepprep_root,
        aparc_name=aparc_name,
        bold_space=bold_space,
        task=task,
        include_functional=include_functional,
    )
    row = extract_subject_features(subject_id, config)
    feature_frame = pd.DataFrame([row])
    for col in feature_cols:
        if col not in feature_frame.columns:
            feature_frame[col] = math.nan
    feature_frame = feature_frame[feature_cols]

    probability = float(model.predict_proba(feature_frame)[0, 1])
    result = {
        "subject_id": subject_id,
        "depression_confidence": probability,
        "predicted_label": int(probability >= 0.5),
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# -------------------------
# CLI
# -------------------------

def _cmd_extract(args: argparse.Namespace) -> int:
    config = FeatureConfig(
        deepprep_root=Path(args.deepprep_root),
        aparc_name=args.aparc_name,
        bold_space=args.bold_space,
        task=args.task,
        include_functional=not args.no_functional,
        functional_annotation_root=Path(args.annotation_root) if args.annotation_root else None,
    )
    _, pd = _load_numpy_pandas()
    subject_ids = args.subject_ids if args.subject_ids else None
    df = build_feature_table(config, subject_ids=subject_ids, skip_failures=not args.fail_fast)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    summary = {
        "n_subjects": int(len(df)),
        "n_features": int(len(df.columns) - 1),
        "output_csv": str(out_csv),
        "failures": df.attrs.get("failures", {}),
    }
    if args.summary_json:
        Path(args.summary_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0



def _cmd_build_labels(args: argparse.Namespace) -> int:
    summary = build_labels_from_bids(
        bids_root=Path(args.bids_root),
        out_csv=Path(args.out_csv),
        label_column=args.label_column,
        subject_id_column=args.subject_id_column,
        positive_values=args.positive_values,
        negative_values=args.negative_values,
    )
    print(json.dumps(summary, indent=2))
    return 0

def _cmd_train(args: argparse.Namespace) -> int:
    metrics = train_classifier(
        features_csv=Path(args.features_csv),
        labels_csv=Path(args.labels_csv),
        label_column=args.label_column,
        model_out=Path(args.model_out),
        metrics_out=Path(args.metrics_out) if args.metrics_out else None,
        id_column=args.id_column,
        positive_label=args.positive_label,
        random_state=args.random_state,
    )
    print(json.dumps(metrics, indent=2))
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    result = predict_subject(
        deepprep_root=Path(args.deepprep_root),
        model_in=Path(args.model_in),
        subject_id=args.subject_id,
        output_json=Path(args.output_json) if args.output_json else None,
        aparc_name=args.aparc_name,
        bold_space=args.bold_space,
        task=args.task,
        include_functional=not args.no_functional,
    )
    print(json.dumps(result, indent=2))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze DeepPrep outputs for the major project.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract", help="Extract subject-level features from DeepPrep outputs.")
    extract.add_argument("--deepprep-root", required=True, help="Path to the DeepPrep output root.")
    extract.add_argument("--out-csv", required=True, help="Output CSV for extracted features.")
    extract.add_argument("--summary-json", help="Optional JSON summary path.")
    extract.add_argument("--subject-ids", nargs="*", help="Optional subset of subject IDs, e.g. sub-01 sub-02.")
    extract.add_argument("--aparc-name", default=DEFAULT_APARC, help="Annotation/stat family name, default: aparc")
    extract.add_argument("--bold-space", default=DEFAULT_BOLD_SPACE, help="Surface space for functional outputs, default: fsaverage6")
    extract.add_argument("--task", default=DEFAULT_TASK, help="Task label, default: rest")
    extract.add_argument("--annotation-root", help="Optional override for annotation files directory.")
    extract.add_argument("--no-functional", action="store_true", help="Skip functional connectivity features.")
    extract.add_argument("--fail-fast", action="store_true", help="Stop on the first subject failure instead of skipping.")
    extract.set_defaults(func=_cmd_extract)


    build_labels = subparsers.add_parser(
        'build-labels',
        help='Build a subject_id,depression_label CSV from a raw BIDS participants.tsv (useful for ds002748).'
    )
    build_labels.add_argument('--bids-root', required=True, help='Path to the raw BIDS dataset root containing participants.tsv.')
    build_labels.add_argument('--out-csv', required=True, help='Output CSV path for subject_id and depression_label.')
    build_labels.add_argument('--label-column', help='Optional participants.tsv column to use as the diagnosis/group label.')
    build_labels.add_argument('--subject-id-column', help='Optional participants.tsv column containing subject IDs.')
    build_labels.add_argument('--positive-values', nargs='*', help='Optional label values to treat as depression/positive.')
    build_labels.add_argument('--negative-values', nargs='*', help='Optional label values to treat as control/negative.')
    build_labels.set_defaults(func=_cmd_build_labels)

    train = subparsers.add_parser("train", help="Train a depression classifier.")
    train.add_argument("--features-csv", required=True, help="CSV created by the extract command.")
    train.add_argument("--labels-csv", required=True, help="CSV with subject_id and binary label column.")
    train.add_argument("--label-column", required=True, help="Name of the diagnosis/label column.")
    train.add_argument("--id-column", default="subject_id", help="Subject ID column name in the labels CSV.")
    train.add_argument("--positive-label", help="Optional label value to treat as the positive class.")
    train.add_argument("--model-out", required=True, help="Where to save the trained model artifact (.joblib).")
    train.add_argument("--metrics-out", help="Optional metrics JSON output.")
    train.add_argument("--random-state", type=int, default=42)
    train.set_defaults(func=_cmd_train)

    predict = subparsers.add_parser("predict", help="Predict depression confidence for one DeepPrep subject.")
    predict.add_argument("--deepprep-root", required=True, help="Path to the DeepPrep output root.")
    predict.add_argument("--model-in", required=True, help="Trained model artifact from the train command.")
    predict.add_argument("--subject-id", required=True, help="Subject to score, e.g. sub-01")
    predict.add_argument("--output-json", help="Optional JSON output path.")
    predict.add_argument("--aparc-name", default=DEFAULT_APARC)
    predict.add_argument("--bold-space", default=DEFAULT_BOLD_SPACE)
    predict.add_argument("--task", default=DEFAULT_TASK)
    predict.add_argument("--no-functional", action="store_true")
    predict.set_defaults(func=_cmd_predict)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except AnalysisError as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
