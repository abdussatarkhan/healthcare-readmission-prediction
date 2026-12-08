"""Unit & clinical feature tests for Preventable Readmissions Risk Stratifier."""

import glob
import os
import re
import pandas as pd
from scripts.data_collection import MIMICDataLoader
from scripts.feature_engineering import FeatureEngineer
from scripts.preprocessing import EHRPreprocessor
from scripts.utils import load_config

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_synthetic_mimic_and_cci_scoring():
    loader = MIMICDataLoader()
    df_adm = loader.generate_synthetic_mimic_table("admissions", n_records=80)
    assert len(df_adm) > 0 and "subject_id" in df_adm.columns

    fe = FeatureEngineer()
    patients = pd.DataFrame({
        "anchor_age": [75, 45],
        "has_ami": [1, 0],
        "has_heart_failure": [1, 0],
        "has_diabetes": [0, 1],
    })
    scored = fe.calculate_charlson_comorbidity_index(patients)
    assert "charlson_comorbidity_index" in scored.columns
    assert "charlson_age_adjusted_score" in scored.columns
    assert scored["charlson_age_adjusted_score"].iloc[0] > scored["charlson_age_adjusted_score"].iloc[1]


def test_icd_standardization_and_sql():
    prep = EHRPreprocessor()
    df = pd.DataFrame({"icd_code": ["428.0", "I50.9"], "icd_version": [9, 10]})
    out = prep.standardize_icd_codes(df)
    assert list(out["unified_icd10"]) == ["I509", "I509"]

    cfg = load_config()
    assert isinstance(cfg, dict)
    for sf in glob.glob(os.path.join(REPO_ROOT, "sql", "*.sql")):
        txt = open(sf, encoding="utf-8").read()
        assert txt.count("(") == txt.count(")")
        assert re.search(r"\b(CREATE|SELECT|WITH)\b", txt.upper())
