"""Decode rectified stereo into evenly sampled luma planes for bounded JavaScript trials."""

import ctypes as c
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np


BUNDLED = Path("/Applications/Visual Studio Code.app/Contents/Frameworks/Electron Framework.framework/Versions/A/Libraries/libffmpeg.dylib")
EOF_STATUS = -541478725
Pointer = c.c_void_p
Int = c.c_int


class Stream(c.Structure):
    _fields_ = [("av_class", Pointer), ("index", Int), ("id", Int), ("codecpar", Pointer)]


class Format(c.Structure):
    _fields_ = [("av_class", Pointer), ("iformat", Pointer), ("oformat", Pointer),
                ("private", Pointer), ("pb", Pointer), ("flags", Int), ("count", c.c_uint),
                ("streams", c.POINTER(c.POINTER(Stream)))]


class Packet(c.Structure):
    _fields_ = [("buf", Pointer), ("pts", c.c_int64), ("dts", c.c_int64), ("data", Pointer),
                ("size", Int), ("index", Int)]


class Frame(c.Structure):
    _fields_ = [("data", c.POINTER(c.c_uint8) * 8), ("stride", Int * 8), ("extra", Pointer),
                ("width", Int), ("height", Int), ("samples", Int), ("format", Int)]


def backend():
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    if sys.platform == "darwin" and BUNDLED.is_file():
        try:
            lib = c.CDLL(str(BUNDLED))
            if supported_version(lib):
                return str(BUNDLED)
        except (OSError, AttributeError):
            pass
    return None


def supported_version(lib):
    return (lib.avformat_version() >> 16, lib.avcodec_version() >> 16, lib.avutil_version() >> 16) == (62, 62, 60)


def bundled_frames(path):
    lib = c.CDLL(str(BUNDLED))
    if not supported_version(lib):
        raise RuntimeError("Unsupported FFmpeg library ABI")

    def function(name, result, *arguments):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, list(arguments)
        return fn

    def check(status):
        if status < 0:
            raise ValueError(f"FFmpeg failed on {path.name}, status {status}")
        return status

    read_type = c.CFUNCTYPE(Int, Pointer, Pointer, Int)
    seek_type = c.CFUNCTYPE(c.c_int64, Pointer, c.c_int64, Int)
    with path.open("rb") as source:
        @read_type
        def reader(_, buffer, size):
            data = source.read(size)
            if not data:
                return EOF_STATUS
            c.memmove(buffer, data, len(data))
            return len(data)

        @seek_type
        def seeker(_, offset, mode):
            if mode == 0x10000:
                return os.fstat(source.fileno()).st_size
            try:
                return source.seek(offset, mode & 0xffff)
            except (OSError, ValueError):
                return -1

        fmt_ptr, pkt_ptr, frame_ptr = map(c.POINTER, (Format, Packet, Frame))
        fmt = function("avformat_alloc_context", fmt_ptr)()
        buffer = function("av_malloc", Pointer, c.c_size_t)(32768)
        fmt.contents.pb = function("avio_alloc_context", Pointer, Pointer, Int, Int, Pointer,
                                   read_type, Pointer, seek_type)(buffer, 32768, 0, None, reader, None, seeker)
        check(function("avformat_open_input", Int, c.POINTER(fmt_ptr), c.c_char_p, Pointer, Pointer)(
            c.byref(fmt), None, None, None))
        check(function("avformat_find_stream_info", Int, fmt_ptr, Pointer)(fmt, None))
        decoder = Pointer()
        idx = check(function("av_find_best_stream", Int, fmt_ptr, Int, Int, Int, c.POINTER(Pointer), Int)(
            fmt, 0, -1, -1, c.byref(decoder), 0))
        stream = fmt.contents.streams[idx].contents
        if stream.index != idx or not stream.codecpar:
            raise RuntimeError("Unexpected AVStream layout")
        ctx = function("avcodec_alloc_context3", Pointer, Pointer)(decoder)
        check(function("avcodec_parameters_to_context", Int, Pointer, Pointer)(ctx, stream.codecpar))
        check(function("avcodec_open2", Int, Pointer, Pointer, Pointer)(ctx, decoder, None))
        packet = function("av_packet_alloc", pkt_ptr)()
        frame = function("av_frame_alloc", frame_ptr)()
        read_packet = function("av_read_frame", Int, fmt_ptr, pkt_ptr)
        send = function("avcodec_send_packet", Int, Pointer, pkt_ptr)
        receive = function("avcodec_receive_frame", Int, Pointer, frame_ptr)
        unref = function("av_packet_unref", None, pkt_ptr)
        clear = function("av_frame_unref", None, frame_ptr)
        while True:
            status = read_packet(fmt, packet)
            if status != EOF_STATUS:
                check(status)
            if status == 0 and packet.contents.index != idx:
                unref(packet)
                continue
            check(send(ctx, packet if status == 0 else None))
            unref(packet)
            while True:
                result = receive(ctx, frame)
                if result in (-11, -35, EOF_STATUS):
                    break
                check(result)
                f = frame.contents
                if not (32 <= f.height <= 4096 and 32 <= f.width <= f.stride[0] <= 8192 and f.format in (0, 5, 12)):
                    raise ValueError("Unsupported video shape or luma pixel format")
                plane = np.ctypeslib.as_array(f.data[0], shape=(f.height * f.stride[0],))
                yield plane.reshape(f.height, f.stride[0])[:, :f.width]
                clear(frame)
            if status == EOF_STATUS:
                break


def cli_frames(executable, path, width, height):
    command = [executable, "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0",
               "-vf", "extractplanes=y", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    try:
        while chunk := process.stdout.read(width * height):
            if len(chunk) != width * height:
                raise ValueError("Short decoded video frame")
            yield np.frombuffer(chunk, dtype=np.uint8).reshape(height, width)
        if process.wait():
            raise RuntimeError("FFmpeg decode failed")
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.kill()
            process.wait()


def decode(path, output, width, height, count, step):
    decoder = backend()
    if not decoder:
        raise RuntimeError("Install ffmpeg or use a supported local FFmpeg 8 library")
    frames = bundled_frames(path) if decoder == str(BUNDLED) else cli_frames(decoder, path, width, height)
    actual = 0
    with output.open("xb") as handle:
        for image in frames:
            if image.shape != (height, width) or actual >= count:
                raise ValueError("Frame shape or count disagrees with recording metadata")
            handle.write(image[::step, ::step].tobytes())
            actual += 1
    if actual != count:
        raise ValueError(f"Expected {count} image frames, got {actual}")


def stereo_recording(inputs, output, count, deadline):
    calibration = json.loads((inputs / "calibration.json").read_text(encoding="utf-8-sig"))
    left, right = calibration["left"], calibration["right"]
    width, height = left["width"], left["height"]
    if (width, height) != (right["width"], right["height"]):
        raise ValueError("Expected equal rectified stereo dimensions")
    step = max(1, math.ceil(width / 480))
    w, h = math.ceil(width / step), math.ceil(height / step)
    while w * h * count * 2 > 210 * 1024 * 1024:
        step += 1
        w, h = math.ceil(width / step), math.ceil(height / step)
    def camera(side):
        path = output / (side + ".gray")
        command = [sys.executable, "-B", str(Path(__file__).resolve()), str(inputs / (side + ".mp4")),
                   str(path), str(width), str(height), str(count), str(step)]
        with subprocess.Popen(command, start_new_session=True) as process:
            try:
                status = process.wait(timeout=max(.01, deadline - time.monotonic()))
                if status:
                    raise subprocess.CalledProcessError(status, command)
            finally:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
        return str(path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = dict(zip(("left", "right"), pool.map(camera, ("left", "right"))))
    return {"width": w, "height": h, "step": step, "count": count}, paths


if __name__ == "__main__":
    decode(Path(sys.argv[1]), Path(sys.argv[2]), *map(int, sys.argv[3:]))
