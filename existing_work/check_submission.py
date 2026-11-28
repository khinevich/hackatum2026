"""Check a Task 1 trajectory ZIP against organizer frame times."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from evaluate import read_trajectory


def check_submission(path, metadata):
    names = [f"seq{i:02d}" for i in range(11, 21)]
    frames = 0
    with ZipFile(path) as archive, ZipFile(metadata) as source:
        if sorted(archive.namelist()) != [f"{name}.txt" for name in names]:
            raise ValueError("Expected exactly seq11.txt through seq20.txt at archive root")
        for name in names:
            with source.open(f"dataset_extracted/{name}/timestamps.csv") as file:
                expected = np.loadtxt(file, skiprows=1)
            with archive.open(f"{name}.txt") as file:
                contents = file.read()
            lines = contents.splitlines()
            if len(lines) != len(expected) or any(len(row.split()) != 8 for row in lines):
                raise ValueError(f"{name}: expected one eight-column row per timestamp")
            try:
                poses = read_trajectory(BytesIO(contents))
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
            if not np.array_equal(poses[:, 0], expected):
                raise ValueError(f"{name}: frame times differ from metadata")
            frames += len(poses)
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--metadata", type=Path, default=Path("data/recording_metadata.zip"))
    args = parser.parse_args()
    try:
        frames = check_submission(args.archive, args.metadata)
    except (BadZipFile, ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{args.archive}: {error}\n")
    print(f"{args.archive}: 10 trajectories, {frames} frames verified")
