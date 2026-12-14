"""
configs/reliability.py

Cross-source generalization reliability tiers for Model A classes based on
Track 3 V4 Row 11 (`e_combo_e1_e2_e4a`) 2-fold L2 LOSO evaluation
(`pooled_test_loso`, n=32,226 across 20 testable classes and 60/60
(class, source) pairs; 9 classes UNTESTED; see `docs/EXPERIMENT_LOG.md`).

Tier definitions (Exact Spec Rule):
- TESTED_ROBUST: recall >= 0.60 on held-out source
- TESTED_WEAK:   0.30 <= recall < 0.60 on held-out source
- TESTED_FAILED: recall < 0.30 on held-out source
- UNTESTED:      no source-heldout data (support == 0)
"""

MODEL_A_CROSS_SOURCE_RELIABILITY = {
    "rice__normal": "TESTED_WEAK",
    "rice__bacterial_leaf_blight": "TESTED_FAILED",
    "rice__bacterial_leaf_streak": "TESTED_FAILED",
    "rice__bacterial_panicle_blight": "UNTESTED",
    "rice__blast": "TESTED_FAILED",
    "rice__brown_spot": "TESTED_FAILED",
    "rice__downy_mildew": "UNTESTED",
    "rice__tungro": "TESTED_FAILED",
    "rice__hispa": "TESTED_FAILED",
    "rice__leaf_roller": "UNTESTED",
    "rice__yellow_stem_borer": "UNTESTED",
    "sugarcane__healthy": "TESTED_WEAK",
    "sugarcane__dried_leaf": "TESTED_FAILED",
    "sugarcane__mosaic": "TESTED_FAILED",
    "sugarcane__red_rot": "TESTED_WEAK",
    "sugarcane__rust": "TESTED_FAILED",
    "sugarcane__yellow_leaf": "TESTED_FAILED",
    "sugarcane__smut": "UNTESTED",
    "sugarcane__pokkah_boeng": "TESTED_FAILED",
    "sugarcane__grassy_shoot": "TESTED_ROBUST",
    "sugarcane__brown_spot": "UNTESTED",
    "sugarcane__banded_chlorosis": "UNTESTED",
    "sugarcane__sett_rot": "UNTESTED",
    "wheat__healthy": "TESTED_FAILED",
    "wheat__yellow_rust": "TESTED_FAILED",
    "wheat__brown_rust": "TESTED_WEAK",
    "wheat__septoria": "TESTED_WEAK",
    "wheat__powdery_mildew": "TESTED_ROBUST",
    "not_crop": "UNTESTED",
}


def get_cross_source_reliability(class_name: str) -> str:
    """Returns cross-source generalization reliability tier for Model A classes."""
    return MODEL_A_CROSS_SOURCE_RELIABILITY.get(class_name, "UNTESTED")
