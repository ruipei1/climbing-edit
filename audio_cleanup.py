"""Detect and attenuate wind and steady background noise in the location recording."""

from pathlib import Path
import shutil
import struct
import subprocess
import sys


def _pcm_region(path, channels):
    # FFmpeg writes little-endian float WAV. RIFF and RF64 have the same chunk
    # layout here. RF64 supplies the true data length in its ds64 chunk.
    with path.open("rb") as wav:
        header = wav.read(12)
        if header[:4] not in (b"RIFF", b"RF64") or header[8:] != b"WAVE":
            raise ValueError("Invalid PCM analysis file.")
        large_size = None
        while chunk := wav.read(8):
            name, size = struct.unpack("<4sI", chunk)
            offset = wav.tell()
            if name == b"ds64":
                large_size = struct.unpack("<QQ", wav.read(16))[1]
            if name == b"data":
                size = large_size if size == 0xFFFFFFFF else size
                if size is None or size > path.stat().st_size - offset or size % (4 * channels):
                    raise ValueError("Incomplete PCM data.")
                return offset, size // (4 * channels)
            wav.seek(offset + size + size % 2)
    raise ValueError("Missing PCM data.")


def clean_audio(inputs, work, *, channels, audio_filter=None):
    """Return FFmpeg input arguments for cleaned PCM, or None for a clean recording."""
    if not 1 <= channels <= 8 or sys.byteorder != "little":
        raise ValueError("Noise cleanup supports one to eight channels on little-endian systems.")
    compiler = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if not compiler:
        raise ValueError("Noise cleanup needs a C compiler (Apple Command Line Tools on macOS).")
    source = work / "location-float.wav"
    command = inputs + ["-v", "error", "-nostdin", "-n", "-map", "0:a:0"]
    if audio_filter:
        command += ["-af", audio_filter]
    subprocess.run(
        command
        + ["-ar", "48000", "-ac", str(channels), "-c:a", "pcm_f32le", "-rf64", "auto", str(source)],
        check=True,
    )
    offset, frames = _pcm_region(source, channels)
    if frames == 0:
        return None
    exe = work / "noise-reduce"
    subprocess.run(
        [
            compiler,
            "-std=c99",
            "-O3",
            str(Path(__file__).with_name("noise_reduce.c")),
            "-lm",
            "-o",
            str(exe),
        ],
        check=True,
    )
    result = subprocess.check_output(
        [str(exe), str(source), str(offset), str(frames), str(channels)], text=True
    )
    wind, steady = map(int, result.split())
    if not (wind or steady):
        print("No sustained environmental noise detected. Keeping the camera audio.", flush=True)
        return None
    print(
        f"Environmental noise detected: {wind / 48000:.1f}s of low rumble, "
        f"{steady / 48000:.1f}s of steady background noise (intervals can overlap).",
        flush=True,
    )
    return ["-i", str(source)]
