from __future__ import annotations

from typing import Literal

METADATA_COLUMNS = [
    "Age",
    "Gender",
    "Dominant_Hand",
    "Average_Sleep",
    "Sleep_Last_Night",
    "Perceived_Tiredness",
    "Perceived_Stress",
    "Substance_Use_8h",
    "Neurological_Condition",
    "Cardiac_Condition",
    "Wearing_Glasses",
    "Highest_Education_Level",
]

COLUMN_GROUPS: dict[str, list[str]] = {
    "ids": ["Subject_ID"],
    "time": ["Timestamp", "Test_Time", "Task_Time", "Frame", "Task_Frame"],
    "task": ["Task_Num", "Task_Type"],
    "self_report": ["Selfreport_valence", "Selfreport_arousal", "Selfreport_focus"],
    "face": ["Face_Detection"],
    "emotion_resmasknet": [
        "resmasknet_anger",
        "resmasknet_disgust",
        "resmasknet_fear",
        "resmasknet_happiness",
        "resmasknet_sadness",
        "resmasknet_surprise",
        "resmasknet_neutral",
    ],
    "emotion_svm": [
        "svm_anger",
        "svm_disgust",
        "svm_fear",
        "svm_happiness",
        "svm_sadness",
        "svm_surprise",
        "svm_neutral",
    ],
    "physio": ["Temperature", "EDA", "BVP", "HeadBandOn"],
    "eeg_delta": ["Delta_TP9", "Delta_AF7", "Delta_AF8", "Delta_TP10"],
    "eeg_theta": ["Theta_TP9", "Theta_AF7", "Theta_AF8", "Theta_TP10"],
    "eeg_alpha": ["Alpha_TP9", "Alpha_AF7", "Alpha_AF8", "Alpha_TP10"],
    "eeg_beta": ["Beta_TP9", "Beta_AF7", "Beta_AF8", "Beta_TP10"],
    "eeg_gamma": ["Gamma_TP9", "Gamma_AF7", "Gamma_AF8", "Gamma_TP10"],
    "eeg_raw": ["RAW_TP9", "RAW_AF7", "RAW_AF8", "RAW_TP10"],
    "demographics": METADATA_COLUMNS,
}

EMOTION_CLASSES = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]


# NPFC-Test section labels from Morán-Mirabal et al., 2025 (Table 1 of the data descriptor).
# Task_Num is stored as a string "X.Y" after load to avoid float rounding on "1.10" vs "1.1".
TASK_NUM_LABELS: dict[str, str] = {
    "1.1": "participant_profile",
    "2.1": "meditation_initial",
    "2.2": "meditation_initial_selfreport",
    "3.1": "math",
    "3.2": "math_selfreport",
    "4.1": "auditory_stimulation",
    "4.2": "auditory_stimulation_selfreport",
    "5.1": "concentration_video_1",
    "5.2": "concentration_video_1_task",
    "5.3": "concentration_video_2",
    "5.4": "concentration_video_2_task",
    "5.5": "concentration_videos_selfreport",
    "6.1": "video_emotional",
    "6.2": "video_emotional_selfreport",
    "7.1": "writing_instructions",
    "7.2": "writing_1",
    "7.3": "writing_2",
    "7.4": "writing_3",
    "7.5": "writing_selfreport",
    "8.1": "meditation_final",
    "8.2": "meditation_final_selfreport",
    "9.1": "ux_survey",
}

CANONICAL_TASK_SEQUENCE: list[str] = [
    "1.1", "2.1", "2.2", "3.1", "3.2", "4.1", "4.2",
    "5.1", "5.2", "5.3", "5.4", "5.5",
    "6.1", "6.2",
    "7.1", "7.2", "7.3", "7.4", "7.5",
    "8.1", "8.2", "9.1",
]

# Thematic groupings used across the phenomenon notebooks.
MEDITATION_TASKS = {"2.1", "8.1"}
SELFREPORT_TASKS = {"2.2", "3.2", "4.2", "5.5", "6.2", "7.5", "8.2"}
MATH_TASKS = {"3.1"}
AUDITORY_TASKS = {"4.1"}
CONCENTRATION_VIDEO_TASKS = {"5.1", "5.2", "5.3", "5.4"}
EMOTIONAL_VIDEO_TASKS = {"6.1"}
WRITING_TASKS = {"7.2", "7.3", "7.4"}
SURVEY_TASKS = {"1.1", "9.1"}

# Higher-level type used for transition-kind analysis in RQ1/RQ2/RQ3.
TASK_KIND: dict[str, str] = {}
for t in MEDITATION_TASKS: TASK_KIND[t] = "meditation"
for t in SELFREPORT_TASKS: TASK_KIND[t] = "selfreport"
for t in MATH_TASKS: TASK_KIND[t] = "math"
for t in AUDITORY_TASKS: TASK_KIND[t] = "auditory"
for t in CONCENTRATION_VIDEO_TASKS: TASK_KIND[t] = "concentration_video"
for t in EMOTIONAL_VIDEO_TASKS: TASK_KIND[t] = "emotional_video"
for t in WRITING_TASKS: TASK_KIND[t] = "writing"
for t in SURVEY_TASKS: TASK_KIND[t] = "survey"

# Repeating task groups used for adaptation curves (RQ2).
REPEATING_TASK_GROUPS: dict[str, list[str]] = {
    "writing": ["7.2", "7.3", "7.4"],
    "meditation": ["2.1", "8.1"],
    "concentration_video": ["5.1", "5.2", "5.3", "5.4"],
}


def task_label_of(task_num: str) -> str:
    """Return the descriptive label for a Task_Num string like '6.1'."""
    return TASK_NUM_LABELS.get(task_num, f"task_{task_num}")


def task_kind_of(task_num: str) -> str:
    """Return the coarse kind for a Task_Num string (e.g. 'writing', 'meditation')."""
    return TASK_KIND.get(task_num, "other")


def feature_columns(
    *,
    include_emotion: Literal["resmasknet", "svm", "both", "none"] = "resmasknet",
    include_self_report: bool = True,
    include_raw_eeg: bool = False,
    include_face_detection: bool = True,
) -> list[str]:
    """Numeric sensor / expression columns for state-vector style analysis."""
    parts: list[str] = []
    parts.extend(COLUMN_GROUPS["physio"])
    for band in ("eeg_delta", "eeg_theta", "eeg_alpha", "eeg_beta", "eeg_gamma"):
        parts.extend(COLUMN_GROUPS[band])
    if include_raw_eeg:
        parts.extend(COLUMN_GROUPS["eeg_raw"])
    if include_face_detection:
        parts.extend(COLUMN_GROUPS["face"])
    if include_emotion in ("resmasknet", "both"):
        parts.extend(COLUMN_GROUPS["emotion_resmasknet"])
    if include_emotion in ("svm", "both"):
        parts.extend(COLUMN_GROUPS["emotion_svm"])
    if include_self_report:
        parts.extend(COLUMN_GROUPS["self_report"])
    return parts
