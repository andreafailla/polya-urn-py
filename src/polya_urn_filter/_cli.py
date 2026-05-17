from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from tqdm.auto import tqdm

from ._core import (
    PolyaFilterResult,
    _approx_level,
    _estimate_a,
    _filter_prepared_graph,
    _prepare_graph,
)


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    progress = not args.no_progress
    matrix = _load_input(args.input, args.input_format)
    graph = _prepare_graph(matrix)
    a = _estimate_a(graph, progress=progress) if args.a < 0 else float(args.a)

    existing_edges = _read_existing_edges(args.output) if args.resume else set()
    if existing_edges:
        pending_mask = np.array(
            [
                (int(source), int(target)) not in existing_edges
                for source, target in zip(graph.sources, graph.targets)
            ],
            dtype=bool,
        )
        graph = graph.select(pending_mask)

    approx_level = _approx_level(graph.weights, args.approx_level)
    result = _filter_prepared_graph(
        graph,
        a=a,
        approx_level=approx_level,
        n_jobs=args.n_jobs,
        progress=progress,
    )

    _write_output(
        result,
        output=args.output,
        alpha=args.alpha,
        append=args.resume and args.output.exists(),
        progress=progress,
    )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="polya-urn-py",
        description="Compute Polya urn backbone-filter p-values for a weighted network.",
    )
    parser.add_argument("input", type=Path, help="Input matrix or edge-list file.")
    parser.add_argument(
        "--input-format",
        choices=["auto", "matrix-csv", "matrix-tsv", "npz", "edge-list"],
        default="auto",
        help="Input format. Defaults to auto-detection from the file extension.",
    )
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output CSV path.")
    parser.add_argument("--a", type=float, default=1.0, help="Polya parameter; negative estimates it.")
    parser.add_argument(
        "--approx-level",
        type=float,
        default=10.0,
        help="Approximation threshold. Forced to 0 for non-integer weights.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="If provided, add a keep column for p_value <= alpha.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run by skipping source,target pairs already in the output CSV.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Worker threads for exact p-value computation.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bars.",
    )
    return parser


def _load_input(path: Path, input_format: str):
    resolved_format = _resolve_format(path, input_format)
    if resolved_format == "npz":
        return sparse.load_npz(path)
    if resolved_format == "matrix-csv":
        return np.atleast_2d(np.loadtxt(path, delimiter=","))
    if resolved_format == "matrix-tsv":
        return np.atleast_2d(np.loadtxt(path, delimiter="\t"))
    if resolved_format == "edge-list":
        return _read_edge_list(path)
    raise ValueError(f"Unsupported input format: {resolved_format}")


def _resolve_format(path: Path, input_format: str) -> str:
    if input_format != "auto":
        return input_format

    suffix = path.suffix.lower()
    if suffix == ".npz":
        return "npz"
    if suffix in {".edgelist", ".edges", ".txt"}:
        return "edge-list"
    if suffix == ".tsv":
        return "matrix-tsv"
    if suffix == ".csv":
        return "edge-list" if _looks_like_csv_edge_list(path) else "matrix-csv"
    return "matrix-csv"


def _looks_like_csv_edge_list(path: Path) -> bool:
    rows = []
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row or row[0].lstrip().startswith("#"):
                continue
            rows.append(row)
            if len(rows) >= 5:
                break

    numeric_rows = []
    for row in rows:
        try:
            [float(value) for value in row]
        except ValueError:
            continue
        numeric_rows.append(row)

    return bool(numeric_rows) and all(len(row) == 3 for row in numeric_rows) and len(numeric_rows) != 3


def _read_edge_list(path: Path):
    sources: list[int] = []
    targets: list[int] = []
    weights: list[float] = []
    delimiter = "," if path.suffix.lower() == ".csv" else "\t" if path.suffix.lower() == ".tsv" else None

    with path.open(newline="") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(delimiter) if delimiter else line.split()
            if len(parts) < 3:
                raise ValueError(f"Edge-list row {line_number} must have source, target, weight")
            try:
                source = int(float(parts[0]))
                target = int(float(parts[1]))
                weight = float(parts[2])
            except ValueError:
                if not sources and not targets and not weights:
                    continue
                raise ValueError(f"Invalid numeric edge-list row {line_number}: {line}") from None
            if source < 0 or target < 0:
                raise ValueError(f"Edge-list row {line_number} has a negative node index")
            sources.append(source)
            targets.append(target)
            weights.append(weight)

    if not sources:
        raise ValueError("Edge list is empty")

    size = max(max(sources), max(targets)) + 1
    return sparse.coo_matrix((weights, (sources, targets)), shape=(size, size)).tocsr()


def _read_existing_edges(path: Path) -> set[tuple[int, int]]:
    if not path.exists():
        return set()

    existing = set()
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "source" not in reader.fieldnames or "target" not in reader.fieldnames:
            raise ValueError("Cannot resume: output CSV must contain source and target columns")
        for row in reader:
            existing.add((int(float(row["source"])), int(float(row["target"]))))
    return existing


def _write_output(
    result: PolyaFilterResult,
    output: Path,
    alpha,
    append: bool,
    progress: bool,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["source", "target", "weight", "p_value"]
    if alpha is not None:
        fieldnames.append("keep")

    write_header = not append or not output.exists() or output.stat().st_size == 0
    mode = "a" if append else "w"
    with output.open(mode, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        rows = zip(result.sources, result.targets, result.weights, result.p_values)
        for source, target, weight, p_value in tqdm(
            rows,
            total=len(result.p_values),
            disable=not progress,
            desc="writing output",
            file=sys.stderr,
        ):
            row = {
                "source": int(source),
                "target": int(target),
                "weight": float(weight),
                "p_value": float(p_value),
            }
            if alpha is not None:
                row["keep"] = int(p_value <= alpha)
            writer.writerow(row)
