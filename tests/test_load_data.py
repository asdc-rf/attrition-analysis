import pandas as pd
import pytest

from src.load_data import clean_employee_data, load_employee_data, REQUIRED_COLUMNS


def _full_df(**overrides):
    data = {
        "employee_id": [1, 2],
        "department": ["Sales", "HR"],
        "age": [30, 40],
        "monthly_income": [5000, 6000],
        "job_satisfaction": [3, 4],
        "overtime": ["Yes", "No"],
        "travel_frequency": ["Frequent", "Rarely"],
        "years_at_company": [2, 10],
        "attrition": ["Yes", "No"],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_clean_employee_data_raises_when_required_column_missing():
    df = _full_df().drop(columns=["overtime"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(df)


def test_clean_employee_data_normalizes_attrition_to_title_case():
    df = _full_df(attrition=["YES", "no"])
    cleaned = clean_employee_data(df)
    assert list(cleaned["attrition"]) == ["Yes", "No"]


def test_clean_employee_data_fills_string_nulls_with_defaults():
    df = _full_df(
        department=[None, "HR"],
        overtime=[None, "No"],
        travel_frequency=[None, "Rarely"],
    )
    cleaned = clean_employee_data(df)
    assert cleaned.loc[0, "department"] == "Unknown"
    assert cleaned.loc[0, "overtime"] == "No"
    assert cleaned.loc[0, "travel_frequency"] == "Rarely"


def test_clean_employee_data_fills_numeric_nulls():
    df = _full_df(
        job_satisfaction=[None, 4],
        monthly_income=[None, 6000],
    )
    cleaned = clean_employee_data(df)
    assert cleaned.loc[0, "job_satisfaction"] == 3
    # Median of [6000] alone is 6000, so the missing income gets filled with 6000.
    assert cleaned.loc[0, "monthly_income"] == 6000


def test_clean_employee_data_strips_whitespace_from_strings():
    df = _full_df(department=["  Sales  ", "HR"])
    cleaned = clean_employee_data(df)
    assert cleaned.loc[0, "department"] == "Sales"


def test_clean_employee_data_does_not_mutate_input():
    df = _full_df(department=[None, "HR"])
    original = df.copy()
    clean_employee_data(df)
    pd.testing.assert_frame_equal(df, original)


def test_load_employee_data_reads_csv(tmp_path):
    csv = tmp_path / "employees.csv"
    csv.write_text(",".join(REQUIRED_COLUMNS) + "\n1,Sales,30,5000,3,Yes,Frequent,2,Yes\n")
    df = load_employee_data(str(csv))
    assert len(df) == 1
    assert list(df.columns) == REQUIRED_COLUMNS
