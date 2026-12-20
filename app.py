import os
import pickle
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from config import APP_TITLE, DEFAULT_CLASS_NAMES, MODALITY_GUIDE, MODEL_CANDIDATES, WINDOW_SEC
from raw_ingest import (
    apply_within_subject_zscore,
    extract_windows_searchsorted,
    generate_sample_csv_bundle,
    generate_windows_from_modality_arrays,
    get_required_modalities,
    load_biosignal_csv,
    load_task_results,
    model_requires_task_file,
    run_inference,
)
from ui_components import (
    render_class_guide,
    render_header,
    render_results,
    render_upload_cards,
)

st.set_page_config(page_title=APP_TITLE, layout="centered")


@st.cache_resource
def load_model_artifact():
    found_path = next((p for p in MODEL_CANDIDATES if os.path.exists(p)), None)
    if found_path is None:
        return None, "No saved model was found in the `models/` folder."
    try:
        with open(found_path, "rb") as f:
            return pickle.load(f), None
    except (TypeError, pickle.UnpicklingError):
        return None, (
            f"Could not open `{found_path}` because the installed library version "
            f"does not match the model file (current: {sklearn.__version__}, target: 1.6.1)."
        )


artifact, load_error = load_model_artifact()

if load_error:
    st.error(load_error)
    st.stop()

model = artifact["model"]
window_sec = float(artifact.get("window_sec", WINDOW_SEC))
feature_cols = list(artifact.get("selected_bio_features") or artifact["feature_cols"])
required_modalities = get_required_modalities(feature_cols)
needs_task = model_requires_task_file(feature_cols)

render_header()

sample_bundle = generate_sample_csv_bundle(required_modalities, include_task=needs_task)
uploaded_by_slot = render_upload_cards(required_modalities, needs_task, sample_bundle)
render_class_guide(DEFAULT_CLASS_NAMES)

active_bio_slots = [m for m in required_modalities if uploaded_by_slot.get(m) is not None]
task_file = uploaded_by_slot.get("task_results") if needs_task else None
has_upload = (task_file is not None) if needs_task else (len(active_bio_slots) > 0)

if has_upload:
    with st.spinner("Reading your files and estimating mental workload..."):
        df_tasks = pd.DataFrame()
        t_min, t_max = None, None
        if task_file is not None:
            df_tasks = load_task_results(task_file.getvalue())
            if not df_tasks.empty:
                t_min = float(df_tasks["Timestamp"].min())
                t_max = float(df_tasks["Timestamp"].max())

        modality_arrays = {}
        preview_signals: dict[str, pd.Series] = {}
        preview_fnirs: dict[str, pd.Series] = {}

        for mod in active_bio_slots:
            ts_arr, ch_dict = load_biosignal_csv(
                uploaded_by_slot[mod].getvalue(),
                mod,
                ts_min=t_min,
                ts_max=t_max,
                window_sec=window_sec,
            )
            modality_arrays[mod] = (ts_arr, ch_dict)

            if ts_arr.size > 0 and ch_dict:
                step = max(1, ts_arr.size // 300)
                idx_ts = np.round(ts_arr[::step], 2)
                if mod == "fNIRS":
                    for ch_name, ch_arr in ch_dict.items():
                        clean_ch = ch_name.replace("fNIRS_", "").replace("_", " ").title()
                        preview_fnirs[clean_ch] = pd.Series(ch_arr[::step], index=idx_ts)
                else:
                    _, ch_arr = next(iter(ch_dict.items()))
                    label_mod = MODALITY_GUIDE.get(mod, (mod, ""))[0]
                    preview_signals[label_mod] = pd.Series(ch_arr[::step], index=idx_ts)

        if not needs_task:
            df_tasks = generate_windows_from_modality_arrays(modality_arrays, window_sec=window_sec)

        if df_tasks.empty:
            st.warning("Could not find readable timestamps in the uploaded files.")
        else:
            df_win = extract_windows_searchsorted(
                df_tasks,
                modality_arrays,
                required_modalities=required_modalities,
                window_sec=window_sec,
            )
            df_z = apply_within_subject_zscore(df_win, feature_cols=feature_cols)
            df_result, df_export = run_inference(model, df_z, feature_cols, include_task=needs_task)
            render_results(df_result, df_export, preview_signals, preview_fnirs, window_sec)

st.space("small")
st.caption(
    "Note: This tool is for academic exploration only and is not a medical or clinical diagnostic device. "
    "Ensure uploaded biosignals are anonymized."
)
