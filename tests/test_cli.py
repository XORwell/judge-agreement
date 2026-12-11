"""CLI level checks: input parsing and the exit code contract."""

import subprocess
import sys

import pytest

from judge_agreement.cli import main, read_ratings


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_long_form_is_read(tmp_path):
    path = write(tmp_path, "long.csv",
                 "item,rater,rating\nq1,human,pass\nq1,judge,pass\n"
                 "q2,human,fail\nq2,judge,pass\n")
    r = read_ratings(path)
    assert r == {"human": ["pass", "fail"], "judge": ["pass", "pass"]}


def test_long_form_keeps_a_missing_rating_as_none(tmp_path):
    path = write(tmp_path, "sparse.csv",
                 "item,rater,rating\nq1,human,pass\nq1,judge,pass\nq2,judge,fail\n")
    r = read_ratings(path)
    assert r["human"] == ["pass", None]
    assert r["judge"] == ["pass", "fail"]


def test_wide_form_is_read(tmp_path):
    path = write(tmp_path, "wide.csv", "item,human,judge\nq1,pass,pass\nq2,fail,pass\n")
    assert read_ratings(path) == {"human": ["pass", "fail"], "judge": ["pass", "pass"]}


def test_a_short_wide_row_becomes_a_missing_rating_not_a_shifted_one(tmp_path):
    """The bug this guards: zip() would silently drop the judge column and
    align the next row's values with the wrong rater."""
    path = write(tmp_path, "ragged.csv", "item,human,judge\nq1,pass,pass\nq2,fail\n")
    r = read_ratings(path)
    assert r == {"human": ["pass", "fail"], "judge": ["pass", None]}


def test_a_wide_row_with_too_many_columns_is_rejected(tmp_path):
    path = write(tmp_path, "wide-extra.csv",
                 "item,human,judge\nq1,pass,pass\nq2,fail,pass,extra\n")
    with pytest.raises(SystemExit):
        read_ratings(path)


def test_empty_file_is_rejected(tmp_path):
    path = write(tmp_path, "empty.csv", "")
    with pytest.raises(SystemExit):
        read_ratings(path)


def test_gate_exit_codes(tmp_path):
    agree = write(tmp_path, "agree.csv",
                  "item,human,judge\n" + "".join(
                      f"q{i},{v},{v}\n" for i, v in enumerate(["pass", "fail"] * 10)))
    assert main(["gate", agree, "--metric", "cohen", "--min", "0.60"]) == 0
    disagree = write(tmp_path, "disagree.csv",
                     "item,human,judge\n" + "".join(
                         f"q{i},pass,{v}\n" for i, v in enumerate(["pass", "fail"] * 10)))
    assert main(["gate", disagree, "--metric", "cohen", "--min", "0.60"]) == 1


def test_report_runs_on_both_examples():
    for path in ("examples/ratings-quality-scores.csv", "examples/ratings-categories.csv"):
        assert main(["report", path, "--bootstrap", "50"]) == 0


def test_console_script_entry_point_is_importable():
    out = subprocess.run([sys.executable, "-m", "judge_agreement.cli", "--version"],
                         capture_output=True, text=True)
    assert out.returncode == 0
    assert "judge-agreement" in out.stdout
