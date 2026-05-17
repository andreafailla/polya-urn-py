import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _run_cli(args, cwd):
    env = os.environ.copy()
    src = cwd / "src"
    env["PYTHONPATH"] = str(src) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "polya_urn_filter", *args],
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )


def test_cli_matrix_csv_writes_keep_column(tmp_path):
    matrix = tmp_path / "network.csv"
    output = tmp_path / "pvalues.csv"
    np.savetxt(
        matrix,
        np.array(
            [
                [0, 2, 1],
                [0, 0, 3],
                [4, 0, 0],
            ]
        ),
        delimiter=",",
    )

    _run_cli(
        [
            str(matrix),
            "--input-format",
            "matrix-csv",
            "--output",
            str(output),
            "--alpha",
            "0.5",
            "--no-progress",
        ],
        cwd=ROOT,
    )

    with output.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 4
    assert set(rows[0]) == {"source", "target", "weight", "p_value", "keep"}


def test_cli_edge_list_and_resume_skip_existing_rows(tmp_path):
    edge_list = tmp_path / "edges.csv"
    output = tmp_path / "pvalues.csv"
    edge_list.write_text("source,target,weight\n0,1,2\n0,2,1\n1,2,3\n2,0,4\n")
    output.write_text("source,target,weight,p_value\n0,1,2.0,0.25\n")

    _run_cli(
        [
            str(edge_list),
            "--input-format",
            "edge-list",
            "--output",
            str(output),
            "--resume",
            "--no-progress",
        ],
        cwd=ROOT,
    )

    with output.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    keys = [(row["source"], row["target"]) for row in rows]
    assert len(rows) == 4
    assert keys.count(("0", "1")) == 1


def test_cli_help(tmp_path):
    completed = _run_cli(["--help"], cwd=ROOT)

    assert "polya-urn-py" in completed.stdout
