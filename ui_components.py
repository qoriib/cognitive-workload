from __future__ import annotations
from typing import Any
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from config import APP_SUBTITLE, APP_TITLE, CLASS_DESCRIPTIONS, MODALITY_GUIDE

def _scaled_line_chart(
    df: pd.DataFrame,
    x_title: str,
    y_title: str,
    alt_text: str,
    y_domain: list[float] | None = None,
    y_ticks: list[int] | None = None,
) -> None:
    df_long = df.reset_index().melt(id_vars=df.index.name or "index", var_name="Signal", value_name="Value")
    x_col = df.index.name or "index"

    y_scale = alt.Scale(domain=y_domain) if y_domain is not None else alt.Scale(zero=False)
    y_axis = alt.Axis(values=y_ticks) if y_ticks is not None else alt.Axis()

    chart = (
        alt.Chart(df_long)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X(f"{x_col}:Q", scale=alt.Scale(zero=False), title=x_title),
            y=alt.Y("Value:Q", scale=y_scale, axis=y_axis, title=y_title),
            color=alt.Color("Signal:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[
                alt.Tooltip(f"{x_col}:Q", title=x_title),
                alt.Tooltip("Signal:N", title="Signal"),
                alt.Tooltip("Value:Q", title=y_title, format=".4f"),
            ],
        )
        .properties(height=280)
        .interactive()
    )
    st.altair_chart(chart, width="stretch", alt=alt_text)


def render_header() -> None:
    st.title(APP_TITLE, anchor=False, text_alignment="center")
    st.caption(APP_SUBTITLE, text_alignment="center")


def render_class_guide(class_names: dict[int, str]) -> None:
    st.subheader("Workload Level Guide", anchor=False)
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
    st.subheader("Signal Data", anchor=False)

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
    cols_per_row = 2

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
    preview_fnirs: dict[str, pd.Series],
    window_sec: float,
) -> None:
    st.space("small")
    st.subheader("Session Summary", anchor=False)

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

    c_left, c_right = st.columns(2, gap="large")

    order_labels = ["Minimal", "Moderate", "High"]
    counts = (
        df_result["pred_label"]
        .value_counts()
        .reindex(order_labels, fill_value=0)
        .reset_index()
    )
    counts.columns = ["Workload", "Slices"]

    with c_left:
        st.markdown("**Workload distribution**")
        bar_chart = (
            alt.Chart(counts)
            .mark_bar(color="#0068c9", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Workload:N", sort=order_labels, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Slices:Q", title="Slices", axis=alt.Axis(tickMinStep=1)),
                tooltip=[
                    alt.Tooltip("Workload:N", title="Workload"),
                    alt.Tooltip("Slices:Q", title="Slices"),
                ],
            )
            .properties(height=220)
        )
        st.altair_chart(
            bar_chart,
            width="stretch",
            alt="Bar chart showing how many 3-second slices fell into each cognitive workload level",
        )

    with c_right:
        st.markdown("**Workload timeline**")
        timeline_df = pd.DataFrame(
            {
                "Slice": (df_result["trial_idx"] + 1).to_numpy(),
                "Level": df_result["pred_class"].to_numpy(),
            }
        )
        line_chart = (
            alt.Chart(timeline_df)
            .mark_line(color="#0068c9", strokeWidth=2, point=True)
            .encode(
                x=alt.X("Slice:Q", title="Slice", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y(
                    "Level:Q",
                    title="Level",
                    scale=alt.Scale(domain=[0, 2]),
                    axis=alt.Axis(values=[0, 1, 2], format="d"),
                ),
                tooltip=[
                    alt.Tooltip("Slice:Q", title="Slice"),
                    alt.Tooltip("Level:Q", title="Level"),
                ],
            )
            .properties(height=220)
            .interactive()
        )
        st.altair_chart(
            line_chart,
            width="stretch",
            alt="Line chart showing predicted cognitive workload level across consecutive 3-second slices",
        )

    if preview_fnirs:
        st.markdown("**Forehead oxygen (fNIRS)**")
        df_fnirs = pd.DataFrame(preview_fnirs).sort_index()
        df_fnirs.index.name = "Timestamp"
        _scaled_line_chart(
            df_fnirs,
            x_title="Time (s)",
            y_title="Value",
            alt_text="Line chart of forehead oxygen (fNIRS) channels scaled to data range",
        )

    if preview_signals:
        st.markdown("**Other uploaded biosignals**")
        df_bio = pd.DataFrame(preview_signals).sort_index()
        df_bio.index.name = "Timestamp"
        _scaled_line_chart(
            df_bio,
            x_title="Time (s)",
            y_title="Value",
            alt_text="Line chart of downsampled raw biosignal channels scaled to data range",
        )

    st.subheader("Breakdown Details", anchor=False)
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

    st.download_button(
        "Download full report",
        data=df_export.to_csv(index=False).encode("utf-8"),
        file_name="cognitive_workload_report.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
    )
