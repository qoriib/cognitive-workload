from __future__ import annotations
import os

APP_TITLE = "Cognitive Workload Analyzer"
APP_SUBTITLE = (
    "See how mental workload and focus shift over time from body sensor CSV files "
    "(analyzed in 3-second slices)."
)

MODEL_CANDIDATES: list[str] = [
    os.path.join("models", "decision_tree_workload.joblib"),
    os.path.join("models", "decision_tree_bio_top15.joblib"),
]

WINDOW_SEC = 3.0

DEFAULT_CLASS_NAMES: dict[int, str] = {
    0: "Minimal",
    1: "Moderate",
    2: "High",
}

CLASS_DESCRIPTIONS: dict[int, tuple[str, str, str]] = {
    0: ("Minimal", "Calm or resting state with the lightest attention demand.", "green"),
    1: ("Moderate", "Steady focus with a medium level of mental workload.", "orange"),
    2: ("High", "Heavy effort requiring strong concentration and memory.", "red"),
}

MODALITIES: dict[str, list[str]] = {
    "EEG": ["EEG_AF7", "EEG_AF8"],
    "fNIRS": ["fNIRS_red_AF7", "fNIRS_infrared_AF7", "fNIRS_red_AF8", "fNIRS_infrared_AF8"],
    "ECG": ["ECG"],
    "EDA": ["EDA"],
    "RIP": ["RIP"],
    "PB": ["PB"],
}

BIOSIGNAL_MODALITIES: list[str] = list(MODALITIES.keys())

# Normalize duplicate modality prefixes (e.g., fNIRS_red_AF7 -> fNIRS_red_AF7, EDA -> EDA_EDA)
RAW_TO_INTERNAL_CHANNEL: dict[str, dict[str, str]] = {
    mod: {
        col: f"{mod}_{col[len(mod) + 1:] if col.startswith(f'{mod}_') else col}"
        for col in cols
    }
    for mod, cols in MODALITIES.items()
}

DIFF_PAIRS: list[tuple[str, str, str]] = [
    ("EEG_AF7", "EEG_AF8", "EEG_AF7_AF8_diff"),
    ("fNIRS_red_AF7", "fNIRS_red_AF8", "fNIRS_red_AF7_AF8_diff"),
    ("fNIRS_infrared_AF7", "fNIRS_infrared_AF8", "fNIRS_infrared_AF7_AF8_diff"),
]

TASK_FEATURE_COLS: set[str] = {
    "result",
    "time_to_answer_z",
    "activity_code",
    "trial_idx",
    "trial_progress",
    "is_correct",
    "speed_accuracy_ratio",
    "speed_accuracy_ratio_z",
}

MODALITY_GUIDE: dict[str, tuple[str, str]] = {
    "EEG": ("Brain waves (EEG)", "Electrical signals from the forehead area during focus."),
    "fNIRS": ("Forehead oxygen (fNIRS)", "Blood flow and oxygen shifts in the front of the brain."),
    "ECG": ("Heart rhythm (ECG)", "Electrical heartbeats recorded during the session."),
    "EDA": ("Skin response (EDA)", "Small electrical shifts on the skin linked to tension."),
    "RIP": ("Breathing pattern (RIP)", "Chest and breathing movement across the session."),
    "PB": ("Pulse waves (PB)", "Blood pulse rhythm moving through the vessels."),
}

SAMPLE_SIGNAL_SPECS: dict[str, dict[str, tuple[float, float]]] = {
    "EEG": {"EEG_AF7": (2.0, 12.0), "EEG_AF8": (1.0, 11.5)},
    "fNIRS": {
        "fNIRS_red_AF7": (1.01, 0.02),
        "fNIRS_infrared_AF7": (1.02, 0.02),
        "fNIRS_red_AF8": (1.00, 0.02),
        "fNIRS_infrared_AF8": (1.01, 0.02),
    },
    "ECG": {"ECG": (0.05, 0.30)},
    "EDA": {"EDA": (2.40, 0.35)},
    "RIP": {"RIP": (0.00, 0.25)},
    "PB": {"PB": (0.50, 0.09)},
}

SAMPLE_TRIALS: list[dict[str, object]] = [
    {"Timestamp": 1000.0, "Activity": "Rest", "Result": 1, "Time to Answer": 1.55, "Difficulty": 0},
    {"Timestamp": 1005.0, "Activity": "Task", "Result": 1, "Time to Answer": 1.32, "Difficulty": 1},
    {"Timestamp": 1010.0, "Activity": "Task", "Result": 0, "Time to Answer": 0.72, "Difficulty": 2},
    {"Timestamp": 1015.0, "Activity": "Task", "Result": 0, "Time to Answer": 2.15, "Difficulty": 4},
    {"Timestamp": 1020.0, "Activity": "Task", "Result": 1, "Time to Answer": 2.45, "Difficulty": 3},
]
