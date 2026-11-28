"""Recover all 20 trajectories and evaluate the ten public recordings."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory, NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import cv2

from estimate import estimate, write_trajectory
from evaluate import evaluate, read_trajectory, summarize


def unpack(archive, seq, directory):
    filenames = ['left.mp4', 'right.mp4', 'calibration.json', 'timestamps.csv']
    for filename in filenames:
        with archive.open(f'dataset_extracted/{seq}/{filename}') as src:
            with (directory / filename).open('wb') as dst:
                copyfileobj(src, dst)


def run(archive_path, output, team):
    output.mkdir(parents=True, exist_ok=True)
    report, error_rows = {}, []
    public = [f'seq{i:02d}' for i in range(1, 11)]
    scored = [f'seq{i:02d}' for i in range(11, 21)]
    cv2.setNumThreads(4)
    with ZipFile(archive_path) as archive:
        for seq in public + scored:
            with TemporaryDirectory(prefix='hackatum-vo-') as scratch:
                directory = Path(scratch)
                unpack(archive, seq, directory)
                cv2.setRNGSeed(0)
                timestamps, poses, tracking = estimate(directory)
                path = output / f'{seq}.txt'
                write_trajectory(path, timestamps, poses)
                entry = dict(tracking)
                if seq in public:
                    ref = directory / 'reference.txt'
                    ref.write_bytes(archive.read(f'dataset_extracted/{seq}/trajectory.txt'))
                    p, a = evaluate(read_trajectory(path), read_trajectory(ref))
                    entry.update(position_m=summarize(p), orientation_deg=summarize(a))
                    error_rows.extend(zip([seq] * len(p), timestamps, p, a))
                report[seq] = entry
                print(seq, json.dumps(entry), flush=True)
    with (output / 'errors.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['sequence', 'timestamp_ms', 'position_m', 'orientation_deg'])
        writer.writerows(error_rows)
    with NamedTemporaryFile(dir=output, suffix='.zip', delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with ZipFile(temp_path, 'w', compression=ZIP_DEFLATED) as z:
            for seq in scored:
                z.write(output / f'{seq}.txt', f'{seq}.txt')
        temp_path.replace(output / f'submission_task1_{team}.zip')
    finally:
        temp_path.unlink(missing_ok=True)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--team', default='baseline', help='team name to use for the local ZIP')
    args = parser.parse_args()
    if not args.team or any(c in args.team for c in '<>:"/\\|?*'):
        parser.error('Use a team name suitable for a filename')
    run(args.archive, args.output, args.team)
