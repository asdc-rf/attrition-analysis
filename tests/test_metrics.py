import pandas as pd
import pytest

from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


def _sample_df():
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "HR", "HR", "IT", "IT"],
            "monthly_income": [4000, 5000, 4500, 6000, 5500, 7000],
            "job_satisfaction": [1, 2, 2, 3, 2, 4],
            "overtime": ["Yes", "No", "Yes", "No", "Yes", "No"],
            "attrition": ["Yes", "No", "Yes", "No", "Yes", "No"],
        }
    )


def test_attrition_rate_returns_expected_percent():
    df = _sample_df()
    assert attrition_rate(df) == 50.0


def test_attrition_rate_with_no_leavers():
    df = pd.DataFrame(
        {"employee_id": [1, 2], "attrition": ["No", "No"]}
    )
    assert attrition_rate(df) == 0.0


def test_attrition_by_department_returns_expected_columns_and_values():
    df = _sample_df()
    result = attrition_by_department(df)

    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]
    rows = result.set_index("department").to_dict(orient="index")
    assert rows["Sales"] == {"employees": 2, "leavers": 1, "attrition_rate": 50.0}
    assert rows["HR"] == {"employees": 2, "leavers": 1, "attrition_rate": 50.0}
    assert rows["IT"] == {"employees": 2, "leavers": 1, "attrition_rate": 50.0}


def test_attrition_by_department_sorts_descending_by_rate():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["A", "A", "B", "B"],
            "attrition": ["No", "No", "Yes", "Yes"],
        }
    )
    result = attrition_by_department(df)
    assert list(result["department"]) == ["B", "A"]
    assert list(result["attrition_rate"]) == [100.0, 0.0]


def test_attrition_by_overtime_computes_per_group_rate():
    df = _sample_df()
    result = attrition_by_overtime(df)

    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]
    rows = result.set_index("overtime").to_dict(orient="index")
    assert rows["Yes"] == {"employees": 3, "leavers": 3, "attrition_rate": 100.0}
    assert rows["No"] == {"employees": 3, "leavers": 0, "attrition_rate": 0.0}


def test_average_income_by_attrition_returns_group_means():
    df = _sample_df()
    result = average_income_by_attrition(df)

    assert list(result.columns) == ["attrition", "avg_monthly_income"]
    rows = result.set_index("attrition")["avg_monthly_income"].to_dict()
    # Leavers: 4000, 4500, 5500 -> mean 4666.67
    # Stayers: 5000, 6000, 7000 -> mean 6000.00
    assert rows["Yes"] == pytest.approx(4666.67)
    assert rows["No"] == pytest.approx(6000.0)


def test_satisfaction_summary_uses_per_group_denominator():
    """Regression test: attrition_rate must divide by employees in the group,
    not by total leavers across the whole dataset."""
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "job_satisfaction": [1, 1, 2, 2],
            "attrition": ["Yes", "No", "Yes", "Yes"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")

    # Group 1: 1 leaver out of 2 employees -> 50.0%
    # Group 2: 2 leavers out of 2 employees -> 100.0%
    # Old buggy formula would give 33.33% and 66.67% (denominator = 3 total leavers).
    assert result.loc[1, "total_employees"] == 2
    assert result.loc[1, "leavers"] == 1
    assert result.loc[1, "attrition_rate"] == 50.0
    assert result.loc[2, "total_employees"] == 2
    assert result.loc[2, "leavers"] == 2
    assert result.loc[2, "attrition_rate"] == 100.0


def test_satisfaction_summary_sorted_by_satisfaction_level():
    df = _sample_df()
    result = satisfaction_summary(df)
    assert list(result["job_satisfaction"]) == sorted(result["job_satisfaction"])
