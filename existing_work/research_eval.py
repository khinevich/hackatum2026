"""Paired local Task 1 evaluation and grouped selection among frozen sensor-only variants."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from evaluate import evaluate, read_trajectory
from score_investigation import metrics


ROOT = Path(__file__).resolve().parent
METADATA = ROOT / "data/recording_metadata.zip"
INCUMBENT = ROOT / "experiments/submillimeter/timing/window_from_fine/acceleration"
PUBLIC = tuple(f"seq{i:02}" for i in range(1, 11))
MEASURES = ("position_rmse_mm", "orientation_rmse_deg")


def summarize(rows):
    frames = sum(row["frames"] for row in rows.values())
    pooled = {"frames": frames}
    for measure in MEASURES:
        squared = sum(row["frames"] * row[measure] ** 2 for row in rows.values())
        pooled[measure] = math.sqrt(squared / frames)
    position = max(rows, key=lambda name: rows[name]["position_rmse_mm"])
    orientation = max(rows, key=lambda name: rows[name]["orientation_rmse_deg"])
    return {
        "pooled": pooled,
        "per_sequence": rows,
        "worst_position": {"sequence": position, "rmse_mm": rows[position]["position_rmse_mm"]},
        "worst_orientation": {"sequence": orientation, "rmse_deg": rows[orientation]["orientation_rmse_deg"]},
    }


def differences(candidate, baseline):
    return {key: candidate[key] - baseline[key] for key in MEASURES}


def report(candidate_rows, baseline_rows):
    candidate, baseline = summarize(candidate_rows), summarize(baseline_rows)
    return {
        "sequences": list(candidate_rows),
        "candidate": candidate,
        "baseline": baseline,
        "deltas": {
            "pooled": differences(candidate["pooled"], baseline["pooled"]),
            "per_sequence": {
                name: differences(candidate_rows[name], baseline_rows[name]) for name in candidate_rows
            },
        },
    }


def measure_directory(poses, references):
    rows = {}
    for name, reference in references.items():
        path = Path(poses) / f"{name}.txt"
        contents = path.read_bytes()
        try:
            lines = contents.splitlines()
            if len(lines) != len(reference) or any(len(line.split()) != 8 for line in lines):
                raise ValueError("expected one eight-column line per video frame")
            track = read_trajectory(io.BytesIO(contents))
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                row = metrics(*evaluate(track, reference))
            if not all(math.isfinite(row[key]) for key in MEASURES):
                raise ValueError("non-finite RMSE")
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            raise ValueError(f"{path}: {error}") from error
        row["pose_sha256"] = hashlib.sha256(contents).hexdigest()
        rows[name] = row
    return rows


def reference_tracks(sequences):
    names = list(sequences)
    if not names or len(set(names)) != len(names) or set(names).difference(PUBLIC):
        raise ValueError(f"Expected distinct public recording IDs, got {names}")
    references = {}
    with ZipFile(METADATA) as archive:
        for name in names:
            base = f"dataset_extracted/{name}"
            with archive.open(f"{base}/timestamps.csv") as recording:
                timestamps = np.loadtxt(recording, skiprows=1)
            with archive.open(f"{base}/trajectory.txt") as trajectory:
                reference = read_trajectory(trajectory)
            if not np.array_equal(reference[:, 0], timestamps):
                raise ValueError(f"{name}: reference and recording timestamps differ")
            references[name] = reference
    return references


def score(poses: Path, sequences: list[str]) -> dict:
    references = reference_tracks(sequences)
    return report(measure_directory(poses, references), measure_directory(INCUMBENT, references))


def validate_groups(groups):
    if not isinstance(groups, dict) or len(groups) < 2:
        raise ValueError("Supply at least two named groups")
    for name, recordings in groups.items():
        if not name or not isinstance(recordings, list) or not recordings:
            raise ValueError(f"{name}: expected a nonempty list of recording IDs")
        if not all(isinstance(sequence, str) for sequence in recordings):
            raise ValueError(f"{name}: recording IDs must be strings")
    all_names = [sequence for names in groups.values() for sequence in names]
    if sorted(all_names) != list(PUBLIC):
        raise ValueError("Assign seq01 through seq10 to groups exactly once each")


def unique_mapping(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate name: {key}")
        result[key] = value
    return result


def grouped(groups, variants):
    validate_groups(groups)
    if "incumbent" in variants or not variants:
        raise ValueError("Provide candidates under distinct names other than incumbent")
    references = reference_tracks(PUBLIC)
    baseline = measure_directory(INCUMBENT, references)
    rows = {"incumbent": baseline}
    for name, directory in variants.items():
        rows[name] = measure_directory(directory, references)
    folds, outer = [], {}
    for group, test in groups.items():
        train = [name for name in PUBLIC if name not in test]
        train_metrics = {
            variant: summarize({seq: entries[seq] for seq in train})["pooled"]
            for variant, entries in rows.items()
        }
        limits = train_metrics["incumbent"]
        eligible = [
            name for name, values in train_metrics.items()
            if all(values[key] <= limits[key] for key in MEASURES)
        ]
        selected = min(eligible, key=lambda name: (
            train_metrics[name]["position_rmse_mm"], train_metrics[name]["orientation_rmse_deg"],
            name != "incumbent", name,
        ))
        held = {seq: rows[selected][seq] for seq in test}
        outer.update(held)
        folds.append({
            "group": group, "train": train, "test": test, "selected": selected,
            "train_metrics": train_metrics, "eligible": eligible,
            "test_result": report(held, {seq: baseline[seq] for seq in test}),
        })
    return {
        "scope": "Historical public recordings, already used in development. Grouping and method provenance are supplied by the researcher.",
        "applicability": "Selection among frozen sensor-only variants. Training on reference poses requires regenerating predictions within each fold.",
        "selection": "Train-only pooled RMSE. Keep methods at least as good as incumbent on both axes, minimize position then orientation, prefer incumbent on ties then sort by name.",
        "variants": {"incumbent": str(INCUMBENT), **{k: str(v) for k, v in variants.items()}},
        "prediction_hashes": {k: {seq: row["pose_sha256"] for seq, row in r.items()} for k, r in rows.items()},
        "folds": folds,
        "assembled_outer": report({seq: outer[seq] for seq in PUBLIC}, baseline),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    compare = sub.add_parser("score", help="Compare poses to incumbent on exactly the requested recordings")
    compare.add_argument("poses", type=Path)
    compare.add_argument("--sequences", nargs="+", choices=PUBLIC, default=PUBLIC)
    cv = sub.add_parser("grouped", help="Leave each declared group out when selecting frozen label-free variants")
    cv.add_argument("--groups", required=True, type=Path, help='JSON object mapping group names to lists of recordings, e.g. {"group-a":["seq01",...],...}')
    cv.add_argument("--variant", required=True, action="append", metavar="NAME=DIR")
    args = parser.parse_args()
    try:
        if args.command == "score":
            result = score(args.poses, args.sequences)
        else:
            groups = json.loads(args.groups.read_text(), object_pairs_hook=unique_mapping)
            pairs = []
            for spec in args.variant:
                name, sep, path = spec.partition("=")
                if not sep or not name or not path:
                    raise ValueError("--variant expects NAME=DIR")
                pairs.append((name, Path(path)))
            result = grouped(groups, unique_mapping(pairs))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, OverflowError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
