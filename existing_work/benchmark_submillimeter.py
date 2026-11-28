"""Compare complete ten-sequence experiments against a per-recording position RMSE target."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from evaluate import read_trajectory
from score_investigation import compare


def relative_displacements(track, gap):
    centers = track[:,1:4]
    return Rotation.from_quat(track[:-gap,4:]).inv().apply(centers[gap:]-centers[:-gap])


def benchmark(archive, directories, target_mm, relative_gaps=()):
    expected = {f'seq{number:02d}' for number in range(1, 11)}
    if target_mm <= 0:
        raise ValueError('The target must be positive')
    for directory in directories:
        missing = sorted(name for name in expected if not (directory/(name+'.txt')).is_file())
        if missing:
            raise ValueError(f'{directory} is missing {", ".join(missing)}')
    results = compare(archive, directories)
    for result in results.values():
        scores = {name: row['position_rmse_mm'] for name, row in result['sequences'].items()}
        worst = max(scores, key=scores.get)
        result['worst_sequence'] = worst
        result['worst_rmse_mm'] = scores[worst]
        result['below_target'] = [name for name, error in scores.items() if error < target_mm]
        result['all_pass'] = len(result['below_target']) == len(expected)
    if relative_gaps:
        with ZipFile(archive) as source:
            for name in sorted(expected):
                with source.open(f'dataset_extracted/{name}/trajectory.txt') as file:
                    ref = read_trajectory(file)
                if any(gap <= 0 or gap >= len(ref) for gap in relative_gaps):
                    raise ValueError(f'Frame gaps must be positive and shorter than {name}')
                truth = {gap: relative_displacements(ref,gap) for gap in relative_gaps}
                for directory in directories:
                    predicted = read_trajectory(directory/(name+'.txt'))
                    row = results[directory.as_posix()]['sequences'][name]
                    row['relative_translation_rmse_mm'] = {
                        gap: float(1000*np.sqrt(np.mean(np.sum(
                            (relative_displacements(predicted,gap) - truth[gap])**2,axis=1))))
                        for gap in relative_gaps}
    return {'target_mm':target_mm, 'methods':results}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('directories',type=Path,nargs='+')
    cli.add_argument('--target-mm',type=float,default=1.)
    cli.add_argument('--relative-gaps',nargs='+',type=int,default=[],
                     help='Also measure displacement error in the starting camera frame at each gap')
    args = cli.parse_args()
    result = benchmark(args.archive,args.directories,args.target_mm,args.relative_gaps)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    for key, row in result['methods'].items():
        print(key, len(row['below_target']), row['worst_sequence'], round(row['worst_rmse_mm'],3),
              round(row['pooled']['position_rmse_mm'],3), round(row['pooled']['orientation_rmse_deg'],3))
