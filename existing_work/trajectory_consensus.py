"""Combine a local stereo estimate with independent multi-view reconstructions."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from estimate import write_trajectory
from evaluate import read_trajectory


def consensus(seed_path, candidates, output, disagreement_m):
    seed = read_trajectory(seed_path)
    stamps = [line.split()[0] for line in seed_path.read_text(encoding='ascii').splitlines()]
    ori = Rotation.from_quat(seed[:,4:])
    centered = seed[:,1:4] - seed[:,1:4].mean(axis=0)
    if disagreement_m<=0 or not np.isfinite(disagreement_m):
        raise ValueError('Expected a positive finite disagreement distance')
    differences = []
    angles = []
    weights = []
    for filename in candidates:
        candidate = read_trajectory(filename)
        if not np.array_equal(candidate[:,0],seed[:,0]):
            raise ValueError(f'{filename} uses different timestamps')
        c = candidate[:,1:4] - candidate[:,1:4].mean(axis=0)
        align = Rotation.align_vectors(centered,c)[0]
        delta = align.apply(c)-centered
        difference_rms = float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
        # Agreement in metric space limits the influence of a drifting reconstruction.
        weights.append(1/(1+(difference_rms/disagreement_m)**2))
        differences.append(delta)
        angles.append((ori.inv()*align*Rotation.from_quat(candidate[:,4:])).as_rotvec())
    norm = 1+sum(weights)
    correction = np.einsum('i,ijk->jk',weights,differences)/norm
    angle_correction = np.einsum('i,ijk->jk',weights,angles)/norm
    write_trajectory(output,stamps,np.c_[seed[:,1:4]+correction,
                                         (ori*Rotation.from_rotvec(angle_correction)).as_quat()])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('seeds',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('candidates',type=Path,nargs='+')
    cli.add_argument('--disagreement-mm',type=float,default=3.)
    cli.add_argument('--sequences',nargs='+',default=[f'seq{i:02d}' for i in range(1,11)])
    args = cli.parse_args()
    for seq in args.sequences:
        filename = seq+'.txt'
        consensus(args.seeds/filename,[d/filename for d in args.candidates],args.output/filename,
                  args.disagreement_mm/1000)
