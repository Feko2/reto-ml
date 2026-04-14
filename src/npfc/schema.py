"""Column groups aligned with ``docs/context.md`` (multimodal + task structure)."""

COLUMN_GROUPS: dict[str, list[str]] = {
    "ids": ["Subject_ID"],
    "time": [
        "Timestamp",
        "Test_Time",
        "Task_Time",
        "Frame",
        "Task_Frame",
    ],
    "task": ["Task_Num", "Task_Type"],
    "self_report": [
        "Selfreport_valence",
        "Selfreport_arousal",
        "Selfreport_focus",
    ],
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
    "demographics": [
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
    ],
}


def feature_columns(
    include_emotion: str = "both",
    include_self_report: bool = True,
    include_raw_eeg: bool = False,
) -> list[str]:
    """
    Per-timestep modalities for state-vector style work (excludes ids, time, task, demographics).

    ``include_emotion``: ``"resmasknet"``, ``"svm"``, or ``"both"``.
    """
    cols: list[str] = []
    cols.extend(COLUMN_GROUPS["physio"])
    for band in ("eeg_delta", "eeg_theta", "eeg_alpha", "eeg_beta", "eeg_gamma"):
        cols.extend(COLUMN_GROUPS[band])
    if include_raw_eeg:
        cols.extend(COLUMN_GROUPS["eeg_raw"])
    if include_emotion in ("resmasknet", "both"):
        cols.extend(COLUMN_GROUPS["emotion_resmasknet"])
    if include_emotion in ("svm", "both"):
        cols.extend(COLUMN_GROUPS["emotion_svm"])
    cols.extend(COLUMN_GROUPS["face"])
    if include_self_report:
        cols.extend(COLUMN_GROUPS["self_report"])
    return cols
