"""Compare frozen trajectories on all public frames and optionally package one method."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from evaluate import evaluate, read_trajectory
from run_dataset import unpack


METHODS = ('baseline', 'gyro', 'bidirectional', 'graph', 'bundle', 'bundle_gyro')


def trajectory(root, method, seq):
    folder = root / 'results' if method == 'baseline' else root / 'experiments' / method
    return folder / f'{seq}.txt'


def rebuild(archive, root):
    scripts = Path(__file__).resolve().parent
    for i in range(1, 21):
        seq = f'seq{i:02d}'
        with TemporaryDirectory(prefix='hackatum-methods-') as scratch:
            directory = Path(scratch)
            unpack(archive, seq, directory)
            (directory/'imu.csv').write_bytes(archive.read(f'dataset_extracted/{seq}/imu.csv'))
            base = trajectory(root, 'baseline', seq)
            bundle = trajectory(root, 'bundle', seq)
            commands = [
                ('estimate.py', base),
                ('gyro_fusion.py', base, trajectory(root, 'gyro', seq)),
                ('bidirectional.py', base, trajectory(root, 'bidirectional', seq)),
                ('pose_graph.py', base, trajectory(root, 'graph', seq)),
                ('bundle.py', base, bundle),
                ('gyro_fusion.py', bundle, trajectory(root, 'bundle_gyro', seq)),
            ]
            for script, *paths in commands:
                subprocess.run([sys.executable, scripts/script, directory, *paths], check=True)


def check_timestamps(archive, seq, path):
    stamps = archive.read(f'dataset_extracted/{seq}/timestamps.csv').decode('utf-8-sig').splitlines()[1:]
    rows = path.read_text(encoding='ascii').splitlines()
    if stamps != [row.split()[0] for row in rows]:
        raise ValueError(f'{path}: timestamp text or frame count differs from recording')


def score(archive, root):
    details = []
    aggregate = {}
    for method in METHODS:
        p_all, r_all = [], []
        for i in range(1, 11):
            seq = f'seq{i:02d}'
            path = trajectory(root, method, seq)
            check_timestamps(archive, seq, path)
            with archive.open(f'dataset_extracted/{seq}/trajectory.txt') as f:
                reference = read_trajectory(f)
            p, r = evaluate(read_trajectory(path), reference)
            p_all.append(p * 1000)
            r_all.append(r)
            details.append({'method': method, 'sequence': seq, 'frames': len(p),
                            'position_rmse_mm': rms(p * 1000), 'angle_rmse_deg': rms(r)})
        aggregate[method] = {'frames': sum(map(len, p_all)),
                             'position_rmse_mm': rms(np.concatenate(p_all)),
                             'angle_rmse_deg': rms(np.concatenate(r_all))}
    return aggregate, details


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def package(archive, root, method, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with ZipFile(tmp, 'w', compression=ZIP_DEFLATED) as out:
            for i in range(11, 21):
                seq = f'seq{i:02d}'
                path = trajectory(root, method, seq)
                check_timestamps(archive, seq, path)
                read_trajectory(path)
                out.write(path, f'{seq}.txt')
        with ZipFile(tmp) as ready:
            expected = [f'seq{i:02d}.txt' for i in range(11,21)]
            if ready.namelist() != expected or ready.testzip() is not None:
                raise ValueError('ZIP validation failed')
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--rebuild', action='store_true', help='recompute all six methods from the stereo/IMU archive before scoring')
    parser.add_argument('--package', choices=METHODS, help='also create a local submission for this method')
    args = parser.parse_args()
    output = args.root / 'experiments'
    with ZipFile(args.archive) as archive:
        if args.rebuild:
            rebuild(archive, args.root)
        totals, rows = score(archive, args.root)
        if args.package:
            package(archive, args.root, args.package, output / f'submission_task1_{args.package}.zip')
    with (output/'comparison.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output/'comparison.json').write_text(json.dumps(totals, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(totals, indent=2))
