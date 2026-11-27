"""
Dataset Manager and Benchmark Generator for PROOFLOOP AI.
Supports Classification, Regression, and Time-Series Forecasting benchmarks,
custom CSV datasets in `datasets/`, plus controlled anomaly injection:
- Feature-Target Data Leakage
- Group / Cluster Leakage (non-independent splits)
- Temporal / Future-Lead Leakage
- Gaussian Noise & Class Imbalance
"""

import os
import re
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional, List
from sklearn.datasets import load_breast_cancer, load_wine, load_diabetes, make_classification
from sklearn.feature_extraction.text import HashingVectorizer


CUSTOM_DATASETS_DIR = "datasets"
USER_DATASETS_SUBDIR = "users"
USER_CSV_ID_PATTERN = re.compile(r"^csv:u(\d+):([^/\\]+)$")


class DatasetManager:
    """Provides validated datasets and schema diagnostics across Classification, Regression, and Time-Series."""

    @staticmethod
    def parse_user_csv_owner(dataset_id: str) -> Optional[int]:
        """Returns the owning user_id if dataset_id refers to a private user-uploaded CSV, else None."""
        m = USER_CSV_ID_PATTERN.match(str(dataset_id or "").strip())
        return int(m.group(1)) if m else None

    @staticmethod
    def get_user_csv_dir(user_id: int) -> str:
        """Returns the per-account CSV storage directory for a given publisher user_id."""
        return os.path.join(CUSTOM_DATASETS_DIR, USER_DATASETS_SUBDIR, f"u_{int(user_id)}")

    @staticmethod
    def _summarize_csv_entry(fpath: str, dataset_id: str, fname: str, source: str) -> Optional[Dict[str, Any]]:
        try:
            df = DatasetManager._read_csv_resilient(fpath, nrows=80)
            with open(fpath, encoding="latin-1", errors="ignore") as f:
                row_count = sum(1 for _ in f) - 1
            df_clean, target_col = DatasetManager._clean_and_select_target(df)
            is_reg = bool(
                pd.api.types.is_float_dtype(df_clean[target_col]) and df_clean[target_col].nunique() > 15
            )
            return {
                "id": dataset_id,
                "name": fname.replace(".csv", "").replace("_", " ").title(),
                "source": source,
                "task": "regression" if is_reg else "classification",
                "features": max(1, df_clean.shape[1] - 1),
                "samples": max(0, row_count),
                "description": f"User-uploaded CSV dataset ({fname}, target: {target_col})"
            }
        except Exception:
            return None

    @staticmethod
    def _read_csv_resilient(fpath: str, nrows: Optional[int] = None) -> pd.DataFrame:
        """Reads CSV files across common encodings (UTF-8, UTF-8-SIG, CP1252, Latin-1, UTF-16) and delimiters."""
        encodings = ["utf-8", "utf-8-sig", "cp1252", "latin-1", "utf-16"]
        last_err: Optional[Exception] = None
        df: Optional[pd.DataFrame] = None

        for enc in encodings:
            try:
                df = pd.read_csv(fpath, nrows=nrows, encoding=enc)
                break
            except (UnicodeDecodeError, UnicodeError) as e:
                last_err = e
                continue
            except Exception as e:
                last_err = e
                break

        if df is None:
            try:
                df = pd.read_csv(fpath, nrows=nrows, encoding="utf-8", encoding_errors="replace")
            except Exception as e:
                raise ValueError(f"Failed to parse CSV file: {last_err or e}")

        # Auto-detect semicolon/tab delimiter if parsed as a single column
        if df.shape[1] == 1:
            for enc in encodings:
                try:
                    df_alt = pd.read_csv(fpath, nrows=nrows, encoding=enc, sep=None, engine="python")
                    if df_alt.shape[1] > 1:
                        df = df_alt
                        break
                except Exception:
                    continue

        return df

    @staticmethod
    def _clean_and_select_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
        """
        Cleans malformed trailing Unnamed/empty columns and automatically detects
        the target column for diverse real-world CSV schemas (e.g., Kaggle spam.csv).
        """
        # Drop Unnamed trailing columns that are mostly NaN (>60%), or any >85%-empty column
        keep_cols: List[str] = []
        n_rows = max(1, len(df))
        for c in df.columns:
            c_str = str(c).strip()
            na_frac = float(df[c].isna().mean())
            is_unnamed = bool(re.match(r"^Unnamed:\s*\d+$", c_str, re.IGNORECASE))
            if (is_unnamed and na_frac > 0.50) or na_frac > 0.85:
                continue
            keep_cols.append(c)

        if len(keep_cols) >= 2:
            df = df[keep_cols].copy()

        # Priority target-column heuristics
        lower_map = {str(c).strip().lower(): c for c in df.columns}
        priority_names = [
            "target", "label", "class", "category", "outcome",
            "diagnosis", "y", "spam", "status", "sentiment", "survived", "churn", "fraud", "default",
        ]
        target_col = None
        for pname in priority_names:
            if pname in lower_map:
                target_col = lower_map[pname]
                break

        # Special handling for Kaggle-style v1/v2 schemas (e.g., SMS spam.csv)
        if target_col is None and "v1" in lower_map:
            v1_col = lower_map["v1"]
            if 2 <= int(df[v1_col].nunique(dropna=True)) <= 25:
                target_col = v1_col

        if target_col is None:
            # Prefer last non-ID, populated column
            target_col = df.columns[-1]

        return df, str(target_col)

    @staticmethod
    def _featurize_column(series: pd.Series, col_name: str) -> Dict[str, np.ndarray]:
        """Converts numeric, categorical, or free-form text columns cleanly with zero data leakage."""
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            col_num = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
            median_val = float(col_num.median()) if not col_num.dropna().empty else 0.0
            return {col_name: col_num.fillna(median_val).astype(float).values}

        str_vals = series.astype(str).fillna("")
        n_unique = int(str_vals.nunique())
        med_len = float(str_vals.str.len().median()) if len(str_vals) > 0 else 0.0
        mean_words = float(str_vals.str.split().str.len().mean()) if len(str_vals) > 0 else 0.0

        # Detect free-form natural language text columns (e.g., SMS, reviews, emails)
        if n_unique >= 8 and (med_len >= 20.0 or mean_words >= 3.0):
            out: Dict[str, np.ndarray] = {}
            out[f"{col_name}_char_len"] = str_vals.str.len().astype(float).values
            out[f"{col_name}_word_count"] = str_vals.str.split().str.len().astype(float).values
            out[f"{col_name}_digit_count"] = str_vals.str.count(r"\d").astype(float).values
            out[f"{col_name}_upper_count"] = str_vals.str.count(r"[A-Z]").astype(float).values
            out[f"{col_name}_excl_count"] = str_vals.str.count(r"!").astype(float).values
            out[f"{col_name}_currency_or_link"] = str_vals.str.count(r"(?i)(http|www\.|\$|£|free|win|claim|call|txt)").astype(float).values
            # Stateless HashingVectorizer avoids any vocabulary fit leakage across train/test splits
            hv = HashingVectorizer(n_features=16, alternate_sign=False, ngram_range=(1, 2), norm="l2")
            hashed = hv.transform(str_vals.tolist()).toarray()
            for j in range(hashed.shape[1]):
                out[f"{col_name}_hash_{j:02d}"] = hashed[:, j].astype(float)
            return out

        codes = pd.factorize(str_vals, sort=True)[0].astype(float)
        return {col_name: codes}

    @staticmethod
    def list_available_datasets(user_id: Optional[int] = None) -> List[Dict[str, Any]]:
        """Lists built-in benchmarks, shared CSVs in `datasets/`, and private CSVs for `user_id`."""
        builtin = [
            {
                "id": "breast_cancer",
                "name": "Breast Cancer Wisconsin (Diagnostic)",
                "source": "built-in (scikit-learn)",
                "task": "classification",
                "features": 30,
                "samples": 569,
                "description": "Binary classification benchmark predicting malignant vs benign tumors."
            },
            {
                "id": "diabetes_clinical",
                "name": "Clinical Diabetes Risk Benchmark",
                "source": "built-in (clinical simulation)",
                "task": "classification",
                "features": 8,
                "samples": 768,
                "description": "Non-linear clinical classification benchmark (glucose, BMI, insulin, age)."
            },
            {
                "id": "wine",
                "name": "Wine Recognition Dataset",
                "source": "built-in (scikit-learn)",
                "task": "classification",
                "features": 13,
                "samples": 178,
                "description": "Multiclass chemical analysis classification of cultivars."
            },
            {
                "id": "synthetic",
                "name": "Synthetic Controlled Research Dataset",
                "source": "built-in (procedural)",
                "task": "classification",
                "features": 15,
                "samples": 800,
                "description": "Controllable 15-feature classification benchmark for testing leakage, imbalance, and noise."
            },
            {
                "id": "diabetes_progression",
                "name": "Diabetes Disease Progression (Regression)",
                "source": "built-in (scikit-learn)",
                "task": "regression",
                "features": 10,
                "samples": 442,
                "description": "Continuous quantitative disease progression regression benchmark."
            },
            {
                "id": "clinical_timeseries",
                "name": "ICU Glucose Forecasting (Time-Series)",
                "source": "built-in (temporal simulation)",
                "task": "time_series",
                "features": 7,
                "samples": 420,
                "description": "Sequential time-series benchmark requiring strict chronological walk-forward validation."
            }
        ]

        if os.path.exists(CUSTOM_DATASETS_DIR):
            for fname in sorted(os.listdir(CUSTOM_DATASETS_DIR)):
                if fname.lower().endswith(".csv"):
                    fpath = os.path.join(CUSTOM_DATASETS_DIR, fname)
                    if os.path.isfile(fpath):
                        entry = DatasetManager._summarize_csv_entry(fpath, f"csv:{fname}", fname, "custom_csv")
                        if entry:
                            builtin.append(entry)

        if user_id is not None:
            user_dir = DatasetManager.get_user_csv_dir(user_id)
            if os.path.exists(user_dir):
                for fname in sorted(os.listdir(user_dir)):
                    if fname.lower().endswith(".csv"):
                        fpath = os.path.join(user_dir, fname)
                        if os.path.isfile(fpath):
                            entry = DatasetManager._summarize_csv_entry(
                                fpath, f"csv:u{int(user_id)}:{fname}", fname, "user_csv"
                            )
                            if entry:
                                builtin.append(entry)
        return builtin

    @staticmethod
    def load_dataset(
        name: str,
        leakage: bool = False,
        noise_level: float = 0.0,
        imbalance_ratio: Optional[float] = None,
        group_leakage: bool = False,
        temporal_leakage: bool = False,
        random_state: int = 42,
        drop_columns: Optional[List[str]] = None,
        deduplicate: bool = False,
        user_id: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
        """
        Loads a dataset by name across Classification, Regression, or Time-Series tasks,
        optionally injecting controlled flaws or dropping remediated columns.
        """
        name_lower = name.lower().strip()
        groups: Optional[List[int]] = None

        if name_lower.startswith("csv:") or name_lower.endswith(".csv"):
            owner_id = DatasetManager.parse_user_csv_owner(name.strip())
            if owner_id is not None:
                if user_id is not None and int(owner_id) != int(user_id):
                    raise ValueError(f"Access denied: dataset '{name}' belongs to another account.")
                fname = os.path.basename(name.strip().split(":", 2)[2])
                fpath = os.path.join(DatasetManager.get_user_csv_dir(owner_id), fname)
            else:
                fname = os.path.basename(name[4:] if name_lower.startswith("csv:") else name)
                user_fpath = (
                    os.path.join(DatasetManager.get_user_csv_dir(user_id), fname)
                    if user_id is not None
                    else ""
                )
                fpath = user_fpath if (user_fpath and os.path.exists(user_fpath)) else os.path.join(CUSTOM_DATASETS_DIR, fname)
            if not os.path.exists(fpath):
                raise ValueError(f"Custom CSV dataset not found at '{fpath}'")
            df = DatasetManager._read_csv_resilient(fpath)
            if df.shape[1] < 2:
                raise ValueError("CSV dataset must have at least 1 feature column and 1 target column.")
            df, target_col = DatasetManager._clean_and_select_target(df)
            df = df.dropna(subset=[target_col]).copy().reset_index(drop=True)
            y_raw = df[target_col]
            X_raw = df.drop(columns=[target_col]).copy()

            feat_dict: Dict[str, np.ndarray] = {}
            for col in X_raw.columns:
                feat_dict.update(DatasetManager._featurize_column(X_raw[col], str(col)))
            X = pd.DataFrame(feat_dict)

            is_regression = bool(
                (pd.api.types.is_float_dtype(y_raw) or pd.api.types.is_integer_dtype(y_raw))
                and y_raw.nunique() > 20
            )
            if is_regression:
                y_clean = pd.to_numeric(y_raw, errors="coerce").replace([np.inf, -np.inf], np.nan)
                y = y_clean.fillna(y_clean.median() if not y_clean.dropna().empty else 0.0).astype(float)
                task_kind = "regression"
            else:
                codes, _ = pd.factorize(y_raw.fillna("missing"), sort=True)
                y = pd.Series(codes, name="target", index=X.index)
                # Filter rare classes (< 5 rows) that would fail 5-fold stratified CV / train-test splits
                counts = y.value_counts()
                valid_classes = counts[counts >= 5].index
                if len(valid_classes) >= 2 and len(valid_classes) < len(counts):
                    keep_mask = y.isin(valid_classes)
                    X = X.loc[keep_mask].reset_index(drop=True)
                    y_raw_sub = y.loc[keep_mask].reset_index(drop=True)
                    y = pd.Series(pd.factorize(y_raw_sub, sort=True)[0], name="target")
                elif len(valid_classes) < 2:
                    # Try minimum 2 members only for tiny toy CSVs
                    min2_classes = counts[counts >= 2].index
                    if len(min2_classes) < 2:
                        raise ValueError(
                            f"Target column '{target_col}' has too few repeated samples per class for classification "
                            f"(observed counts: {dict(counts.head(6))}). Ensure target column is selected properly or use numeric values for regression."
                        )
                    keep_mask = y.isin(min2_classes)
                    X = X.loc[keep_mask].reset_index(drop=True)
                    y = pd.Series(pd.factorize(y.loc[keep_mask].reset_index(drop=True), sort=True)[0], name="target")
                if y.nunique() < 2:
                    raise ValueError(f"Custom CSV target '{target_col}' must contain at least 2 distinct classes.")
                task_kind = "classification"

            metadata = {
                "name": f"Custom CSV ({fname})",
                "task": task_kind if task_kind == "regression" else (
                    "multiclass_classification" if y.nunique() > 2 else "binary_classification"
                ),
                "samples": len(X),
                "features": X.shape[1],
                "target_column": target_col,
                "has_injected_leakage": False
            }

        elif "progression" in name_lower or "housing" in name_lower:
            data = load_diabetes(as_frame=True)
            X = data.data.copy()
            y = data.target.copy().astype(float)
            metadata = {
                "name": "Diabetes Disease Progression (Regression)",
                "task": "regression",
                "samples": len(X),
                "features": X.shape[1],
                "has_injected_leakage": False
            }

        elif "timeseries" in name_lower or "forecast" in name_lower or "icu" in name_lower:
            rng = np.random.RandomState(random_state)
            n = 420
            t = np.arange(n, dtype=float)
            signal = 115.0 + 18.0 * np.sin(2 * np.pi * t / 24.0) + 0.08 * t
            ar = np.zeros(n)
            for i in range(1, n):
                ar[i] = 0.65 * ar[i - 1] + rng.normal(0, 4.0)
            series = signal + ar

            # Build strictly causal lag features for time t predicting t+1
            rows = []
            targets = []
            for i in range(7, n - 1):
                rows.append({
                    "hour_of_day": i % 24,
                    "day_trend": i / n,
                    "glucose_lag_1": round(series[i], 2),
                    "glucose_lag_2": round(series[i - 1], 2),
                    "glucose_lag_3": round(series[i - 2], 2),
                    "rolling_mean_6h": round(float(np.mean(series[i - 5:i + 1])), 2),
                    "rolling_std_6h": round(float(np.std(series[i - 5:i + 1])), 2),
                })
                targets.append(round(series[i + 1], 2))

            X = pd.DataFrame(rows)
            y = pd.Series(targets, name="next_hour_glucose", dtype=float)
            metadata = {
                "name": "ICU Glucose Forecasting (Time-Series)",
                "task": "time_series",
                "samples": len(X),
                "features": X.shape[1],
                "has_injected_leakage": False
            }

        elif "cancer" in name_lower or "breast" in name_lower:
            data = load_breast_cancer(as_frame=True)
            X = data.data.copy()
            y = data.target.copy()
            metadata = {
                "name": "Breast Cancer Wisconsin (Diagnostic)",
                "task": "binary_classification",
                "samples": len(X),
                "features": X.shape[1],
                "target_names": list(data.target_names),
                "has_injected_leakage": False
            }

        elif "diabetes" in name_lower:
            rng = np.random.RandomState(random_state)
            n = 768
            glucose = rng.normal(121, 30, n).clip(44, 200)
            bmi = rng.normal(32, 7.2, n).clip(15, 65)
            age = rng.gamma(6.0, 5.5, n).clip(21, 81)
            blood_pressure = rng.normal(72, 12, n).clip(40, 122)
            insulin = rng.exponential(80, n).clip(10, 600)
            skin_thickness = rng.normal(26, 9, n).clip(7, 60)
            pedigree = rng.exponential(0.45, n).clip(0.08, 2.4)
            pregnancies = rng.poisson(3.2, n).clip(0, 15)

            g_norm = (glucose - 120.0) / 30.0
            b_norm = (bmi - 31.0) / 7.0
            a_norm = (age - 40.0) / 12.0
            i_norm = (insulin - 100.0) / 70.0
            non_linear_score = (
                1.35 * (g_norm ** 2 + 0.8 * (b_norm ** 2))
                + 1.6 * np.tanh(g_norm * b_norm * 1.4)
                + 0.9 * (np.maximum(0.0, i_norm) * np.maximum(0.0, a_norm))
                + 0.4 * (pedigree - 0.5)
                - 1.35
                + rng.normal(0, 0.35, n)
            )
            y_arr = (non_linear_score > 0.0).astype(int)

            X = pd.DataFrame({
                "pregnancies": pregnancies,
                "glucose": np.round(glucose, 1),
                "blood_pressure": np.round(blood_pressure, 1),
                "skin_thickness": np.round(skin_thickness, 1),
                "insulin": np.round(insulin, 1),
                "bmi": np.round(bmi, 1),
                "diabetes_pedigree": np.round(pedigree, 3),
                "age": np.round(age, 0)
            })
            y = pd.Series(y_arr, name="diabetes_outcome")
            metadata = {
                "name": "Clinical Diabetes Risk Benchmark",
                "task": "binary_classification",
                "samples": n,
                "features": 8,
                "target_names": ["healthy", "diabetic"],
                "has_injected_leakage": False
            }

        elif "wine" in name_lower:
            data = load_wine(as_frame=True)
            X = data.data.copy()
            y = data.target.copy()
            metadata = {
                "name": "Wine Recognition Dataset",
                "task": "multiclass_classification",
                "samples": len(X),
                "features": X.shape[1],
                "target_names": list(data.target_names),
                "has_injected_leakage": False
            }

        elif "synthetic" in name_lower or "leakage" in name_lower:
            n_samples = 800
            n_features = 15
            weights = [1.0 - imbalance_ratio, imbalance_ratio] if imbalance_ratio else [0.5, 0.5]

            X_arr, y_arr = make_classification(
                n_samples=n_samples,
                n_features=n_features,
                n_informative=8,
                n_redundant=3,
                weights=weights,
                random_state=random_state
            )
            feature_names = [f"feat_{i:02d}" for i in range(n_features)]
            X = pd.DataFrame(X_arr, columns=feature_names)
            y = pd.Series(y_arr, name="target")

            metadata = {
                "name": "Synthetic Controlled Research Dataset",
                "task": "binary_classification",
                "samples": n_samples,
                "features": n_features,
                "has_injected_leakage": False
            }

        else:
            raise ValueError(
                f"Unknown dataset '{name}'. Available: 'breast_cancer', 'diabetes_clinical', 'wine', "
                "'synthetic', 'diabetes_progression', 'clinical_timeseries', or custom CSV."
            )

        # Optional Class Imbalance Injection (classification only)
        if imbalance_ratio is not None and metadata["task"] not in ("regression", "time_series") and "synthetic" not in name_lower and y.nunique() == 2:
            rng = np.random.RandomState(random_state)
            pos_idx = y[y == 1].index
            neg_idx = y[y == 0].index
            target_pos_n = max(10, int(len(neg_idx) * (imbalance_ratio / max(1e-6, 1.0 - imbalance_ratio))))
            if target_pos_n < len(pos_idx):
                keep_pos = rng.choice(pos_idx, size=target_pos_n, replace=False)
                keep_idx = np.sort(np.concatenate([neg_idx, keep_pos]))
                X = X.loc[keep_idx].reset_index(drop=True)
                y = y.loc[keep_idx].reset_index(drop=True)
                metadata["injected_imbalance_ratio"] = imbalance_ratio
                metadata["samples"] = len(X)

        # Adversarial Injection: Feature-Target Data Leakage
        if leakage:
            rng = np.random.RandomState(random_state)
            y_scale = float(np.std(y.values)) or 1.0
            leakage_col = y.values.astype(float) + rng.normal(0, 0.05 * y_scale, size=len(y))
            X["patient_tracking_id_proxy"] = leakage_col
            metadata["has_injected_leakage"] = True
            metadata["leakage_column"] = "patient_tracking_id_proxy"

        # Adversarial Injection: Group / Cluster Leakage (duplicate correlated cluster observations)
        if group_leakage:
            rng = np.random.RandomState(random_state + 7)
            n_clusters = max(10, len(X) // 8)
            cluster_ids = np.arange(len(X)) % n_clusters
            X["patient_cluster_id"] = cluster_ids
            # Create repeated noisy cluster clones so random splits leak patient identity across train/test
            clone_mask = rng.rand(len(X)) < 0.35
            if clone_mask.any():
                X_clones = X.loc[clone_mask].copy()
                num_cols = [c for c in X_clones.columns if c != "patient_cluster_id"]
                X_clones[num_cols] = X_clones[num_cols] + rng.normal(0, 0.01, size=X_clones[num_cols].shape)
                y_clones = y.loc[clone_mask].copy()
                X = pd.concat([X, X_clones], ignore_index=True)
                y = pd.concat([y, y_clones], ignore_index=True)
            groups = X["patient_cluster_id"].astype(int).tolist()
            metadata["has_group_leakage"] = True
            metadata["group_column"] = "patient_cluster_id"
            metadata["samples"] = len(X)

        # Adversarial Injection: Temporal Future-Lead Leakage
        if temporal_leakage:
            rng = np.random.RandomState(random_state + 11)
            y_scale = float(np.std(y.values)) or 1.0
            future_shift = np.roll(y.values.astype(float), -1)
            future_shift[-1] = y.values[-1]
            X["future_lead_t_plus_1"] = future_shift + rng.normal(0, 0.02 * y_scale, size=len(y))
            metadata["has_temporal_leakage"] = True
            metadata["temporal_leakage_column"] = "future_lead_t_plus_1"

        # Adversarial Injection: Gaussian Noise
        if noise_level > 0.0:
            rng = np.random.RandomState(random_state)
            col_stds = X.std().replace(0, 1.0).values
            noise_matrix = rng.normal(0, noise_level, size=X.shape) * col_stds
            X = pd.DataFrame(X.values + noise_matrix, columns=X.columns)
            metadata["injected_noise_level"] = noise_level

        # Remediation: Drop flagged columns
        if drop_columns:
            to_drop = [c for c in drop_columns if c in X.columns]
            if to_drop:
                X = X.drop(columns=to_drop)
                metadata["dropped_columns"] = to_drop
                metadata["features"] = X.shape[1]

        # Remediation: Remove exact duplicate rows (anti-contamination)
        if deduplicate:
            keep_mask = ~X.duplicated(keep="first")
            removed = int((~keep_mask).sum())
            if removed > 0:
                X = X.loc[keep_mask].reset_index(drop=True)
                y = y.loc[keep_mask].reset_index(drop=True)
                if groups is not None:
                    groups = [g for g, keep in zip(groups, keep_mask.tolist()) if keep]
                metadata["deduplicated_rows"] = removed
                metadata["samples"] = len(X)

        if groups is not None:
            metadata["groups"] = groups[:len(X)]

        try:
            from proofloop.core.canonical import array_fingerprint
            metadata["array_fingerprint"] = array_fingerprint(X.values, y.values)[:24]
        except Exception:
            pass

        return X, y, metadata

    @staticmethod
    def inspect_dataset(
        name: str,
        leakage: bool = False,
        noise_level: float = 0.0,
        imbalance_ratio: Optional[float] = None,
        user_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Produces diagnostic statistics for the Dataset Laboratory UI."""
        X, y, meta = DatasetManager.load_dataset(
            name,
            leakage=leakage,
            noise_level=noise_level,
            imbalance_ratio=imbalance_ratio,
            user_id=user_id,
        )
        if meta["task"] not in ("regression", "time_series"):
            class_counts = {str(k): int(v) for k, v in y.value_counts().sort_index().items()}
        else:
            class_counts = {
                "mean": round(float(y.mean()), 3),
                "std": round(float(y.std()), 3),
                "min": round(float(y.min()), 3),
                "max": round(float(y.max()), 3),
            }

        y_num = y.values.astype(float) if pd.api.types.is_numeric_dtype(y) else pd.factorize(y)[0].astype(float)

        feature_stats = []
        for col in X.columns:
            vals = X[col].values.astype(float)
            corr = 0.0
            if np.std(vals) > 1e-9:
                c = float(np.corrcoef(vals, y_num)[0, 1])
                if not np.isnan(c):
                    corr = c
            feature_stats.append({
                "name": col,
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
                "target_correlation": round(corr, 4),
                "suspicious_leakage": abs(corr) >= 0.96
            })

        feature_stats.sort(key=lambda x: abs(x["target_correlation"]), reverse=True)

        return {
            "metadata": {k: v for k, v in meta.items() if k != "groups"},
            "rows": int(len(X)),
            "columns": int(X.shape[1]),
            "duplicate_rows": int(X.duplicated().sum()),
            "missing_values": int(X.isna().sum().sum()),
            "class_distribution": class_counts,
            "feature_stats": feature_stats,
            "preview_rows": X.head(8).round(4).to_dict(orient="records")
        }
