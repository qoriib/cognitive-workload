from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
import streamlit as st
from config import APP_SUBTITLE, APP_TITLE, CLASS_DESCRIPTIONS, MODALITY_GUIDE

def render_header(window_sec: float) -> None:
    st.title(APP_TITLE, anchor=False, text_alignment="center")
    st.caption(APP_SUBTITLE, text_alignment="center")


def render_class_guide(class_names: dict[int, str]) -> None:
    st.subheader("Workload level guide", anchor=False)
    cols = st.columns(3, gap="medium")
    for idx, cls_id in enumerate(sorted(CLASS_DESCRIPTIONS.keys())):
        short_tag, desc, badge_color = CLASS_DESCRIPTIONS[cls_id]
        label = class_names.get(cls_id, short_tag)
        with cols[idx]:
            with st.container(border=True):
                st.badge(label, color=badge_color)
                st.caption(desc)

def render_upload_cards(
    required_modalities: list[str],
    needs_task: bool,
    sample_bundle: dict[str, str],
) -> dict[str, Any]:
    st.subheader("Upload signal files", anchor=False)

    items: list[tuple[str, str, str, str]] = []
    if needs_task:
        items.append((
            "task_results",
            "Task & answers",
            "Response times and accuracy per trial.",
            "D1_S1_task_results.csv",
        ))

    for mod in required_modalities:
        title, desc = MODALITY_GUIDE.get(
            mod, (f"{mod} signal", "Body sensor recording.")
        )
        items.append((mod, title, desc, f"D1_S1_{mod}.csv"))

    uploaded_by_slot: dict[str, Any] = {}
    cols_per_row = min(4, max(1, len(items)))

    for start in range(0, len(items), cols_per_row):
        row_cols = st.columns(cols_per_row, gap="medium")
        for col_idx, (slot_key, title, desc, sample_name) in enumerate(
            items[start : start + cols_per_row]
        ):
            with row_cols[col_idx]:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    st.caption(desc)
                    uploaded_by_slot[slot_key] = st.file_uploader(
                        f"Upload {title} CSV",
                        type=["csv"],
                        accept_multiple_files=False,
                        key=f"uploader_{slot_key}",
                        label_visibility="collapsed",
                    )
                    if sample_name in sample_bundle:
                        st.download_button(
                            "Sample CSV",
                            data=sample_bundle[sample_name].encode("utf-8"),
                            file_name=sample_name,
                            mime="text/csv",
                            key=f"dl_{slot_key}",
                            width="stretch",
                        )

    return uploaded_by_slot

def render_results(
    df_result: pd.DataFrame,
    df_export: pd.DataFrame,
    preview_signals: dict[str, pd.Series],
    window_sec: float,
) -> None:
    st.space("small")
    st.subheader("Session summary", anchor=False)

    dominant_label = str(df_result["pred_label"].mode().iloc[0])
    completeness_pct = float(df_result["bio_valid_ratio"].mean() * 100.0)

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        with st.container(border=True):
            st.metric("Slices analyzed", f"{len(df_result)}", f"{window_sec:.0f}s per slice")
    with k2:
        with st.container(border=True):
            st.metric("Signal quality", f"{completeness_pct:.0f}%", "Valid sensor coverage")
    with k3:
        with st.container(border=True):
            st.metric("Most common level", dominant_label, "Dominant workload")

    tab_charts, tab_table = st.tabs(["Charts & signals", "Slice breakdown"])

    with tab_charts:
        c_left, c_right = st.columns(2, gap="large")
        with c_left:
            st.markdown("**Workload distribution**")
            counts = df_result["pred_label"].value_counts().sort_index()
            st.bar_chart(
                counts,
                alt="Bar chart showing how many 3-second slices fell into each cognitive workload level",
            )
        with c_right:
            st.markdown("**Workload timeline**")
            timeline_df = pd.DataFrame(
                {"Workload level (0=Minimal, 1=Moderate, 2=High)": df_result["pred_class"].to_numpy()},
                index=df_result["trial_idx"] + 1,
            )
            st.line_chart(
                timeline_df,
                alt="Line chart showing predicted cognitive workload level across consecutive 3-second slices",
            )

        if preview_signals:
            st.markdown("**Uploaded biosignal movement**")
            st.line_chart(
                pd.DataFrame(preview_signals).sort_index(),
                alt="Line chart of downsampled raw biosignal channels over session timestamps",
            )

    with tab_table:
        df_view = pd.DataFrame({
            "Slice": df_result["trial_idx"] + 1,
            "Time (s)": np.round(df_result["Timestamp"], 2),
            "Usable (%)": (df_result["bio_valid_ratio"] * 100).round(0).astype(int),
            "Workload": df_result["pred_label"],
            "Note": df_result["indikasi_kognitif"],
        })
        st.dataframe(
            df_view,
            width="stretch",
            hide_index=True,
            alt="Table of predicted cognitive workload level and note for each 3-second slice",
            column_config={
                "Usable (%)": st.column_config.ProgressColumn(
                    "Usable (%)",
                    min_value=0,
                    max_value=100,
                    format="%d%%",
                ),
            },
        )

    present_classes = (
        df_result[["pred_class", "pred_label"]]
        .drop_duplicates()
        .sort_values("pred_class")
        .reset_index(drop=True)
    )
    unique_interps = (
        df_result[["indikasi_kognitif", "penjelasan_psikologi"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    with st.expander("What the detected levels and notes mean", expanded=True):
        st.markdown("**Workload levels in this session:**")
        for _, row in present_classes.iterrows():
            cls_id = int(row["pred_class"])
            desc = CLASS_DESCRIPTIONS.get(cls_id, ("", "Cognitive workload level.", "blue"))[1]
            st.markdown(f"- **{row['pred_label']}:** {desc}")

        st.markdown("**Session notes:**")
        for _, row in unique_interps.iterrows():
            st.markdown(f"- **{row['indikasi_kognitif']}:** {row['penjelasan_psikologi']}")

    st.download_button(
        "Download full report (CSV)",
        data=df_export.to_csv(index=False).encode("utf-8"),
        file_name="cognitive_workload_report.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
    )
