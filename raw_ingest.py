from __future__ import annotations
import io
from typing import Any
import numpy as np
import pandas as pd
from config import (
    BIOSIGNAL_MODALITIES,
    CLASS_DESCRIPTIONS,
    DEFAULT_CLASS_NAMES,
    DIFF_PAIRS,
    MODALITIES,
    RAW_TO_INTERNAL_CHANNEL,
    SAMPLE_SIGNAL_SPECS,
    SAMPLE_TRIALS,
    TASK_FEATURE_COLS,
    WINDOW_SEC,
)


# ---------------------------------------------------------
# 1. Model & Modality Helpers
# ---------------------------------------------------------
def model_requires_task_file(feature_cols: list[str]) -> bool:
    return any(col in TASK_FEATURE_COLS for col in feature_cols)


def get_required_modalities(feature_cols: list[str]) -> list[str]:
    return [
        mod
        for mod in BIOSIGNAL_MODALITIES
        if any(col.startswith(f"{mod}_") for col in feature_cols)
    ]


# ---------------------------------------------------------
# 2. CSV Readers
# ---------------------------------------------------------
def _detect_separator(first_line: str) -> str:
    if ";" in first_line and first_line.count(";") >= first_line.count(","):
        return ";"
    if "," in first_line:
        return ","
    return r"\s+"


def _first_line_is_header(first_line: str, sep: str) -> bool:
    tokens = first_line.split() if sep == r"\s+" else first_line.split(sep)
    if not tokens:
        return False
    try:
        float(tokens[0].strip())
        return False
    except ValueError:
        return True


def _read_csv_auto(raw_bytes: bytes, names: list[str] | None = None) -> pd.DataFrame:
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    first_line = text.splitlines()[0].strip() if text else ""
    sep = _detect_separator(first_line)
    has_header = _first_line_is_header(first_line, sep)

    buf = io.StringIO(text)
    if has_header:
        df = pd.read_csv(buf, sep=sep, engine="c", low_memory=False)
        df.columns = [str(col).strip() for col in df.columns]
        return df

    return pd.read_csv(buf, sep=sep, header=None, names=names, engine="c", low_memory=False)


def _standardize_biosignal_columns(df: pd.DataFrame, raw_cols: list[str]) -> pd.DataFrame:
    expected = ["Timestamp", *raw_cols]
    lower_lookup = {rc.lower(): rc for rc in raw_cols}

    rename_map: dict[str, str] = {}
    for col in df.columns:
        col_low = col.lower()
        if col_low in ("timestamp", "time", "t"):
            rename_map[col] = "Timestamp"
        elif col_low in lower_lookup:
            rename_map[col] = lower_lookup[col_low]

    df = df.rename(columns=rename_map)
    if "Timestamp" not in df.columns and len(df.columns) == len(expected):
        df.columns = expected

    for col in expected:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def load_task_results(raw_bytes: bytes) -> pd.DataFrame:
    df_raw = _read_csv_auto(raw_bytes)
    col_map = {col.lower().replace(" ", "_"): col for col in df_raw.columns}
    if "timestamp" not in col_map:
        return pd.DataFrame()

    df = pd.DataFrame({
        "Timestamp": pd.to_numeric(df_raw[col_map["timestamp"]], errors="coerce"),
        "Activity": (
            df_raw[col_map["activity"]].astype(str).str.strip()
            if "activity" in col_map
            else "Task"
        ),
        "Result": (
            pd.to_numeric(df_raw[col_map["result"]], errors="coerce").fillna(0).astype(int)
            if "result" in col_map
            else 1
        ),
        "Time to Answer": (
            pd.to_numeric(df_raw[col_map["time_to_answer"]], errors="coerce")
            if "time_to_answer" in col_map
            else np.nan
        ),
    })
    return df.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)


def load_biosignal_csv(
    raw_bytes: bytes,
    modality: str,
    ts_min: float | None = None,
    ts_max: float | None = None,
    window_sec: float = WINDOW_SEC,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    raw_cols = MODALITIES[modality]
    df = _read_csv_auto(raw_bytes, names=["Timestamp", *raw_cols])
    df = _standardize_biosignal_columns(df, raw_cols)

    if ts_min is not None and ts_max is not None and "Timestamp" in df.columns:
        in_range = (df["Timestamp"] >= ts_min - 1.0) & (df["Timestamp"] <= ts_max + window_sec + 1.0)
        df = df[in_range]

    df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp", kind="mergesort")
    if df.empty:
        return np.array([], dtype=np.float64), {}

    ts_arr = df["Timestamp"].to_numpy(dtype=np.float64)
    ch_arrays = {
        internal_name: df[raw_name].to_numpy(dtype=np.float64)
        for raw_name, internal_name in RAW_TO_INTERNAL_CHANNEL[modality].items()
        if raw_name in df.columns
    }
    return ts_arr, ch_arrays


# ---------------------------------------------------------
# 3. Windowing & Feature Engineering
# ---------------------------------------------------------
def generate_windows_from_modality_arrays(
    modality_arrays: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]],
    window_sec: float = WINDOW_SEC,
) -> pd.DataFrame:
    t_mins = [float(ts[0]) for ts, _ in modality_arrays.values() if ts.size]
    t_maxs = [float(ts[-1]) for ts, _ in modality_arrays.values() if ts.size]
    if not t_mins or not t_maxs:
        return pd.DataFrame()

    t_start, t_end = min(t_mins), max(t_maxs)
    starts = np.arange(t_start, max(t_start + window_sec, t_end), window_sec)
    return pd.DataFrame({
        "Timestamp": starts,
        "Activity": "Biosignal",
        "Result": 1,
        "Time to Answer": np.nan,
    })


def _compute_channel_window_stats(
    vals: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> dict[str, np.ndarray]:
    n = len(starts)
    out = {stat: np.full(n, np.nan) for stat in ("mean", "std", "min", "max")}
    for i in range(n):
        seg = vals[int(starts[i]) : int(ends[i])]
        valid = seg[~np.isnan(seg)]
        if valid.size == 0:
            continue
        out["mean"][i] = valid.mean()
        out["std"][i] = valid.std()
        out["min"][i] = valid.min()
        out["max"][i] = valid.max()
    return out


def extract_windows_searchsorted(
    df_tasks: pd.DataFrame,
    modality_arrays: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]],
    required_modalities: list[str],
    window_sec: float = WINDOW_SEC,
) -> pd.DataFrame:
    df = df_tasks.copy().reset_index(drop=True)
    n = len(df)
    ts_trials = df["Timestamp"].to_numpy(dtype=np.float64)

    needed_channels = [
        ch
        for mod in required_modalities
        for ch in RAW_TO_INTERNAL_CHANNEL[mod].values()
    ]
    stats = {ch: {s: np.full(n, np.nan) for s in ("mean", "std", "min", "max")} for ch in needed_channels}

    for mod in required_modalities:
        ts_arr, ch_dict = modality_arrays.get(mod, (np.array([]), {}))
        if ts_arr.size == 0:
            continue
        starts = np.searchsorted(ts_arr, ts_trials, side="left")
        ends = np.searchsorted(ts_arr, ts_trials + window_sec, side="right")
        for ch_name, vals in ch_dict.items():
            if ch_name in stats:
                stats[ch_name] = _compute_channel_window_stats(vals, starts, ends)

    derived: dict[str, Any] = {}
    stat_cols: list[str] = []
    for ch in needed_channels:
        for stat in ("mean", "std", "min", "max"):
            col_name = f"{ch}_{stat}"
            derived[col_name] = stats[ch][stat]
            stat_cols.append(col_name)
        derived[f"{ch}_ptp"] = stats[ch]["max"] - stats[ch]["min"]

    df = pd.concat([df, pd.DataFrame(derived, index=df.index)], axis=1)
    df["bio_valid_ratio"] = (1.0 - df[stat_cols].isna().mean(axis=1)) if stat_cols else 0.0
    df["trial_idx"] = np.arange(n, dtype=int)
    df["trial_progress"] = df["trial_idx"] / float(max(1, n - 1))
    df["result"] = df["Result"].astype(int)
    df["is_correct"] = (df["result"] == 1).astype(float)

    tta = pd.to_numeric(df["Time to Answer"], errors="coerce")
    df["time_to_answer"] = tta
    df["speed_accuracy_ratio"] = (df["is_correct"] / (tta.where(tta > 0.0) + 1e-3)).fillna(0.0)
    df["activity_code"] = df["Activity"].astype("category").cat.codes.astype(float)

    diff_cols = {
        diff_col: df[f"{left}_mean"] - df[f"{right}_mean"]
        for left, right, diff_col in DIFF_PAIRS
        if f"{left}_mean" in df.columns and f"{right}_mean" in df.columns
    }
    if diff_cols:
        df = pd.concat([df, pd.DataFrame(diff_cols, index=df.index)], axis=1)

    return df


# ---------------------------------------------------------
# 4. Z-Score Normalization & Alignment
# ---------------------------------------------------------
def _zscore_series(series: pd.Series, keep_neg_one: bool = False) -> pd.Series:
    valid = series[series >= 0] if keep_neg_one else series.dropna()
    mean_val = float(valid.mean()) if len(valid) else 0.0
    std_val = float(valid.std()) if len(valid) > 1 else 1.0
    if np.isnan(std_val) or std_val <= 1e-12:
        std_val = 1.0

    filled = series.fillna(mean_val)
    if keep_neg_one:
        filled = filled.where(series >= 0, -1.0)
    return (filled - mean_val) / std_val


def apply_within_subject_zscore(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    z_bases = {"time_to_answer", "speed_accuracy_ratio"} | {
        col[:-2] for col in feature_cols if col.endswith("_z")
    }

    z_dict: dict[str, pd.Series] = {}
    for src_col in sorted(z_bases):
        series = (
            pd.to_numeric(out[src_col], errors="coerce")
            if src_col in out.columns
            else pd.Series(0.0, index=out.index)
        )
        z_dict[f"{src_col}_z"] = _zscore_series(series, keep_neg_one=(src_col == "time_to_answer"))

    if z_dict:
        out = pd.concat([out, pd.DataFrame(z_dict, index=out.index)], axis=1)

    num_cols = out.select_dtypes(include=[np.number]).columns
    out[num_cols] = out[num_cols].fillna(0.0)
    return out


def align_features_to_model(df_features: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    aligned = df_features.copy()
    for col in feature_cols:
        if col not in aligned.columns:
            aligned[col] = 0.0
    return aligned[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)


# ---------------------------------------------------------
# 5. Inference & Sample Data
# ---------------------------------------------------------
def interpret_cognitive_construct(
    pred_cls: int,
    trial_progress: float,
    time_to_answer_z: float,
    is_correct: float,
    speed_accuracy_z: float,
) -> tuple[str, str]:
    if pred_cls == 0:
        return ("Calm / recovery", CLASS_DESCRIPTIONS[0][1])
    if trial_progress >= 0.70 and time_to_answer_z > 0.50:
        return ("Signs of fatigue", "Response speed slowed late in the session, suggesting reduced alertness.")
    if pred_cls == 2 and is_correct == 0.0:
        return ("Heavy concentration load", CLASS_DESCRIPTIONS[2][1])
    if time_to_answer_z < -0.50 and (is_correct == 0.0 or speed_accuracy_z < -0.50):
        return ("Fast with lower accuracy", "Responses were faster than average while accuracy dropped.")
    return ("Steady focus", CLASS_DESCRIPTIONS[1][1])


def run_inference(
    model: Any,
    df_z: pd.DataFrame,
    feature_cols: list[str],
    include_task: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_aligned = align_features_to_model(df_z, feature_cols)
    preds = model.predict(X_aligned).astype(int)
    probs = model.predict_proba(X_aligned) if hasattr(model, "predict_proba") else None

    interps = [
        interpret_cognitive_construct(int(p), float(tp), float(tta), float(cr), float(sa))
        for p, tp, tta, cr, sa in zip(
            preds,
            df_z["trial_progress"],
            df_z["time_to_answer_z"],
            df_z["is_correct"],
            df_z["speed_accuracy_ratio_z"],
        )
    ]

    df_result = df_z.copy()
    df_result["pred_class"] = preds
    df_result["pred_label"] = [DEFAULT_CLASS_NAMES.get(int(p), str(p)) for p in preds]
    df_result["indikasi_kognitif"] = [it[0] for it in interps]
    df_result["penjelasan_psikologi"] = [it[1] for it in interps]

    if probs is not None:
        for idx_c in range(probs.shape[1]):
            df_result[f"prob_kelas_{idx_c}"] = np.round(probs[:, idx_c], 4)

    base_cols = (
        ["Timestamp", "Activity", "Result", "Time to Answer", "bio_valid_ratio"]
        if include_task
        else ["trial_idx", "Timestamp", "bio_valid_ratio"]
    )
    tail_cols = ["pred_class", "pred_label", "indikasi_kognitif", "penjelasan_psikologi"]
    prob_cols = [c for c in df_result.columns if c.startswith("prob_kelas_")]
    export_cols = [c for c in (base_cols + feature_cols + tail_cols + prob_cols) if c in df_result.columns]

    return df_result, df_result[list(dict.fromkeys(export_cols))].copy()


def generate_sample_csv_bundle(required_modalities: list[str], include_task: bool = False) -> dict[str, str]:
    rng = np.random.default_rng(123)
    bundle: dict[str, str] = {}

    if include_task:
        bundle["D1_S1_task_results.csv"] = pd.DataFrame(SAMPLE_TRIALS).to_csv(index=False, sep=";")

    ts = np.round(np.arange(1000.0, 1024.0, 0.05), 3)
    n = len(ts)

    for mod in required_modalities:
        if mod not in SAMPLE_SIGNAL_SPECS:
            continue
        data = {"Timestamp": ts}
        for col, (mu, sd) in SAMPLE_SIGNAL_SPECS[mod].items():
            data[col] = np.round(rng.normal(mu, sd, n), 4)
        bundle[f"D1_S1_{mod}.csv"] = pd.DataFrame(data).to_csv(index=False)

    return bundle
