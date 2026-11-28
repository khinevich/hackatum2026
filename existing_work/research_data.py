"""Issue sensor-only inputs, inspect capture provenance, and validate release archives."""

import argparse
import csv
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile
import zlib


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "dataset_extracted.zip"
METADATA = ROOT / "data" / "recording_metadata.zip"
FALLBACK = ROOT / "experiments" / "submission_task1_graph.zip"
FALLBACK_SHA256 = "8c971901c8517d5072667cd0a1113e3151ba072c61720715712de201e94da70b"
PUBLIC = tuple(f"seq{i:02d}" for i in range(1, 11))
HIDDEN = tuple(f"seq{i:02d}" for i in range(11, 21))
DIAGNOSTIC = ("seq08", "seq10")
TRANSFER = tuple(seq for seq in PUBLIC if seq not in DIAGNOSTIC)
SENSORS = ("calibration.json", "timestamps.csv", "imu.csv")
MOVIES = ("left.mp4", "right.mp4")


def crc_matches(path, member):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != member.file_size:
        return False
    crc = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            crc = zlib.crc32(chunk, crc)
    return crc == member.CRC


def cached_video(archive, member):
    seq, filename = Path(member.filename).parts[-2:]
    unpacked = ROOT / ".work" / "dataset_extracted" / seq / filename
    if crc_matches(unpacked, member):
        return unpacked
    cache_dir = ROOT / ".work" / "sensor-cache" / seq
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{member.CRC:08x}-{member.file_size}-{filename}"
    if not crc_matches(cached, member):
        with TemporaryDirectory(dir=cache_dir) as scratch:
            temp = Path(scratch) / filename
            with archive.open(member) as source, temp.open("xb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            temp.chmod(0o444)
            temp.replace(cached)
    return cached


def copy_video(source, target):
    if sys.platform == "darwin":
        cloned = subprocess.run(["/bin/cp", "-c", source, target], capture_output=True)
        if cloned.returncode == 0:
            return
    shutil.copyfile(source, target)


def check_existing(destination, members):
    def names(directory):
        return {p.name for p in directory.iterdir() if p.name not in (".DS_Store", "Icon\r")}
    if destination.is_symlink() or not destination.is_dir() or names(destination) != set(members):
        raise ValueError(f"{destination}: use a fresh input directory for this set of recordings")
    for seq, files in members.items():
        directory = destination / seq
        if directory.is_symlink() or not directory.is_dir() or names(directory) != set(files):
            raise ValueError(f"{directory}: unexpected or missing inputs")
        for name, member in files.items():
            if not crc_matches(directory / name, member):
                raise ValueError(f"{directory / name}: input differs from organizer archive")


def prepare(destination: Path, sequences: list[str], videos: bool) -> Path:
    destination = Path(destination)
    if not sequences or len(sequences) != len(set(sequences)) or set(sequences) - set(PUBLIC + HIDDEN):
        raise ValueError("Expected unique recording names from seq01 through seq20")
    inputs = SENSORS + (MOVIES if videos else ())
    with ZipFile(DATA if videos else METADATA) as archive:
        members = {seq: {name: archive.getinfo(f"dataset_extracted/{seq}/{name}") for name in inputs}
                   for seq in sequences}
        if destination.is_symlink() or (destination.exists() and
                (not destination.is_dir() or any(destination.iterdir()))):
            check_existing(destination, members)
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=".input-") as scratch:
            stage = Path(scratch) / "inputs"
            stage.mkdir()
            for seq, files in members.items():
                directory = stage / seq
                directory.mkdir()
                for name, member in files.items():
                    path = directory / name
                    if name in MOVIES:
                        copy_video(cached_video(archive, member), path)
                        if not crc_matches(path, member):
                            raise ValueError(f"{seq}/{name}: bad video copy")
                    else:
                        path.write_bytes(archive.read(member))
                    path.chmod(0o444)
            try:
                stage.rename(destination)
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
                check_existing(destination, members)
    return destination


def audit():
    records = {}
    video_ids = set()
    camera_ids = set()
    with ZipFile(DATA) as data, ZipFile(METADATA) as metadata:
        for seq in PUBLIC + HIDDEN:
            prefix = f"dataset_extracted/{seq}/"
            label = prefix + "trajectory.txt"
            for archive in (data, metadata):
                if (label in archive.namelist()) != (seq in PUBLIC):
                    raise ValueError(f"{seq}: unexpected label availability")
            for name in SENSORS + (("trajectory.txt",) if seq in PUBLIC else ()):
                if data.read(prefix + name) != metadata.read(prefix + name):
                    raise ValueError(f"{seq}/{name}: archives disagree")
            for name in MOVIES:
                video = data.getinfo(prefix + name)
                video_ids.add((video.file_size, video.CRC))
            calibration = json.loads(metadata.read(prefix + "calibration.json"))
            camera_ids.add(calibration["serial_number"])
            canonical = json.dumps(calibration, sort_keys=True).encode()
            rows = csv.DictReader(io.StringIO(metadata.read(prefix + "timestamps.csv").decode("utf-8-sig")))
            times = [float(row["timestamp_ms"]) for row in rows]
            if not times or any(right <= left for left, right in zip(times, times[1:])):
                raise ValueError(f"{seq}: invalid frame times")
            records[seq] = dict(frames=len(times), first_ms=times[0], last_ms=times[-1],
                                calibration_sha256=hashlib.sha256(canonical).hexdigest())
    ordered = sorted(records, key=lambda seq: records[seq]["first_ms"])
    overlaps = [[a, b] for i, a in enumerate(ordered) for b in ordered[i+1:]
                if records[a]["last_ms"] >= records[b]["first_ms"]]
    return dict(records=records, time_order=ordered, overlapping_time_ranges=overlaps,
                distinct_camera_serials=len(camera_ids), distinct_video_size_crc_pairs=len(video_ids),
                diagnostic=DIAGNOSTIC, transfer=TRANSFER, hidden=HIDDEN)


def package(poses, output):
    from check_submission import check_submission

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".package-") as scratch:
        temp = Path(scratch) / "submission.zip"
        with ZipFile(temp, "x", compression=ZIP_DEFLATED) as archive:
            for seq in HIDDEN:
                name = f"{seq}.txt"
                source = poses / name
                if source.is_symlink() or not source.is_file():
                    raise ValueError(f"Expected a regular trajectory file: {source}")
                archive.write(source, name)
        frames = check_submission(temp, METADATA)
        os.link(temp, output)
    return frames


def fallback():
    from check_submission import check_submission

    with FALLBACK.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != FALLBACK_SHA256:
        raise ValueError("Fallback bytes differ from the verified team handoff")
    return dict(path=str(FALLBACK), sha256=digest, frames=check_submission(FALLBACK, METADATA))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit")
    commands.add_parser("fallback")
    inputs = commands.add_parser("prepare")
    inputs.add_argument("destination", type=Path)
    inputs.add_argument("sequences", nargs="+")
    inputs.add_argument("--videos", action="store_true")
    release = commands.add_parser("package")
    release.add_argument("poses", type=Path)
    release.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "audit":
        print(json.dumps(audit(), indent=2))
    elif args.command == "fallback":
        print(json.dumps(fallback(), indent=2))
    elif args.command == "package":
        print(f"{args.output}: {package(args.poses, args.output)} validated frames")
    else:
        print(prepare(args.destination, args.sequences, args.videos))


if __name__ == "__main__":
    main()
