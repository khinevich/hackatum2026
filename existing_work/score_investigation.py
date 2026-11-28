"""Evaluate all complete public trajectories available for each experiment directory."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from evaluate import evaluate, read_trajectory


def metrics(position, angles):
    return {'frames': len(angles), 'position_rmse_mm': float(1000*np.sqrt(np.mean(position**2))),
            'orientation_rmse_deg': float(np.sqrt(np.mean(angles**2)))}


def compare(archive, directories):
    results = {}
    with ZipFile(archive) as source:
        truth = {}
        for index in range(1,11):
            name = f'seq{index:02d}'
            with source.open(f'dataset_extracted/{name}/trajectory.txt') as f:
                truth[name] = read_trajectory(f)
        for directory in directories:
            each, positions, angles = {}, [], []
            for name, gt in truth.items():
                file = directory/(name+'.txt')
                if not file.exists():
                    continue
                err, ang = evaluate(read_trajectory(file), gt)
                each[name] = metrics(err,ang)
                positions.append(err)
                angles.append(ang)
            if not each:
                raise ValueError(f'No public trajectories found in {directory}')
            results[directory.as_posix()] = {'sequences': each, 'pooled': metrics(
                np.concatenate(positions), np.concatenate(angles))}
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('directories',nargs='+',type=Path)
    args = parser.parse_args()
    result = compare(args.archive,args.directories)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n',encoding='utf-8')
    for name, run in result.items():
        print(name,len(run['sequences']),run['sequences'].get('seq10'),run['pooled'])
