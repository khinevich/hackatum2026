"""Image-free control: locally regress measured camera centers against time."""

import argparse
from pathlib import Path

import numpy as np

from estimate import write_trajectory
from evaluate import read_trajectory


def smooth(source, destination, radius):
    track = read_trajectory(source)
    stamps = [line.split()[0] for line in source.read_text(encoding='ascii').splitlines()]
    if radius < 2 or len(track) < 2*radius+1:
        raise ValueError('Quadratic smoothing requires a complete window of at least five poses')
    width = 2*radius+1
    centers = np.empty_like(track[:,1:4])
    for i in range(len(track)):
        low = min(max(0,i-radius),len(track)-width)
        nearby = track[low:low+width]
        time = (nearby[:,0]-track[i,0]) / 1000.
        design = np.column_stack((np.ones(len(time)),time,time*time))
        centers[i] = np.linalg.lstsq(design,nearby[:,1:4],rcond=None)[0][0]
    write_trajectory(destination,stamps,np.c_[centers,track[:,4:]])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('sequences',nargs='+')
    cli.add_argument('--radius',type=int,default=3)
    args = cli.parse_args()
    for seq in args.sequences:
        smooth(args.input/(seq+'.txt'),args.output/(seq+'.txt'),args.radius)
