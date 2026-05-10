import pandas as pd

from src.preprocessing import clean_single_dataframe


def test_clean_single_dataframe_normalizes_columns_and_sex() -> None:
    df = pd.DataFrame(
        {
            "Country Name": ["A", "A"],
            "Sex ": [" male", "Female "],
            "Incidence Rate": ["10", "20"],
        }
    )
    cleaned, _ = clean_single_dataframe(df, "test.csv")
    assert "country_name" in cleaned.columns
    assert "sex" in cleaned.columns
    assert cleaned["sex"].tolist() == ["Male", "Female"]
    assert cleaned["incidence_rate"].dtype.kind in ("i", "f")


def test_clean_single_dataframe_removes_duplicates() -> None:
    df = pd.DataFrame({"Country": ["A", "A"], "Incidence": [1, 1]})
    cleaned, _ = clean_single_dataframe(df, "test.csv")
    assert len(cleaned) == 1
