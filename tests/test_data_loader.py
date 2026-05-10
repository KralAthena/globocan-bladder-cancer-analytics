from pathlib import Path

from src.data_loader import discover_csv_files, load_csv


def test_discover_csv_files_empty(tmp_path: Path) -> None:
    files = discover_csv_files(tmp_path)
    assert files == []


def test_load_csv_reads_file(tmp_path: Path) -> None:
    sample = tmp_path / "sample.csv"
    sample.write_text("country,incidence\nA,10\n", encoding="utf-8")
    df = load_csv(sample)
    assert list(df.columns) == ["country", "incidence"]
    assert int(df["incidence"].iloc[0]) == 10
