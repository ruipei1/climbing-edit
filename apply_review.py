"""Edit raw climbing footage, apply reviewed cuts, or finish an existing edit."""
import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import wave


def binary(name):
    found = shutil.which(name)
    if found:
        return found
    bundled = Path("/Applications/CapCut.app/Contents/Resources") / name
    if bundled.is_file():
        return str(bundled)
    raise SystemExit(f"Install FFmpeg with {name} on your PATH.")


def probe(path):
    command = [binary("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    media = json.loads(subprocess.check_output(command))
    for stream in media["streams"]:
        if stream["codec_type"] == "video" and not stream.get("duration") and media["format"].get("duration"):
            stream["duration"] = media["format"]["duration"]
    return media["streams"]


def seconds(stamp):
    parts = stamp.split(":")
    if len(parts) != 2 or not parts[0].isdigit() or not 0 <= float(parts[1]) < 60:
        raise ValueError(f"Expected M:SS or M:SS.s, got {stamp!r}")
    return int(parts[0]) * 60 + float(parts[1])


def keep_ranges(removals, duration):
    cursor = 0.0
    for start, end in sorted((seconds(c["start"]), seconds(c["end"])) for c in removals):
        if not cursor <= start < end <= duration:
            raise ValueError("Cuts must be within the input timeline and must not overlap.")
        if cursor < start:
            yield cursor, start
        cursor = end
    if cursor < duration:
        yield cursor, duration


def h264_options(video):
    encoders = subprocess.check_output([binary("ffmpeg"), "-hide_banner", "-encoders"], text=True)
    if "libx264 " in encoders:
        encoder = ["-c:v", "libx264", "-preset", "fast", "-crf", "16"]
    elif "h264_videotoolbox" in encoders:
        bitrate = video.get("bit_rate") or "18000000"
        encoder = ["-c:v", "h264_videotoolbox", "-allow_sw", "1", "-b:v", bitrate]
    else:
        raise SystemExit("This export needs an H.264 encoder in FFmpeg.")
    encoder += ["-bf", "0", "-pix_fmt", "yuv420p"]
    for flag, key in [("-color_primaries", "color_primaries"), ("-color_trc", "color_transfer"), ("-colorspace", "color_space")]:
        if video.get(key) and video[key] != "unknown":
            encoder += [flag, video[key]]
    return encoder


def grade_filter(video):
    # A small S-curve, gently softened whites, and a one-code warm shift in neutral tones.
    source_range = {"pc": "full", "tv": "limited"}.get(video.get("color_range"), "auto")
    luma = ("val-2.4*sin(2*PI*(val-16)/219)"
            "+1.4*pow(clip((70-val)/54,0,1),2)-2.2*pow(clip((val-205)/30,0,1),2)")
    return (f"scale=in_range={source_range}:out_range=limited,format=yuv420p,"
            f"lutyuv=y='clip(round({luma}),16,235)':"
            "u='clip(round(127.3+0.99*(val-128)),16,240)':"
            "v='clip(round(128.6+0.99*(val-128)),16,240)',setparams=range=limited")


def grade_existing(source, output, video):
    subprocess.run([binary("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
                    "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?", "-vf", grade_filter(video),
                    *h264_options(video), "-fps_mode", "passthrough", "-color_range", "tv",
                    "-c:a", "copy", "-movflags", "+faststart", str(output)], check=True)


def clean_existing(movie, work):
    from audio_cleanup import clean_audio

    streams = probe(movie)
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    if not audio:
        print("No camera audio track to clean.", flush=True)
        return movie
    video = next(s for s in streams if s["codec_type"] == "video")
    samples = round(float(video["duration"]) * 48000)
    inputs = [binary("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(movie)]
    aligned = f"aresample=48000:async=1:first_pts=0,apad,atrim=end_sample={samples}"
    cleaned = clean_audio(inputs, work, channels=audio["channels"], audio_filter=aligned)
    if not cleaned:
        return movie
    output = work / "cleaned.mp4"
    subprocess.run(inputs + cleaned + ["-v", "error", "-n", "-map", "0:v:0", "-map", "1:a:0",
                   "-map_metadata:s:a:0", "0:s:a:0", "-c:v", "copy", "-af",
                   f"apad,atrim=end_sample={samples},asetpts=N/SR/TB", "-c:a", "aac", "-b:a", "320k",
                   "-movie_timescale", "48000", "-movflags", "+faststart", str(output)], check=True)
    return output


def render(source, output, segments, video, grade=False):
    ffmpeg = binary("ffmpeg")

    command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-n"]
    filters = []
    rate = Fraction(video["avg_frame_rate"])
    for i, (start, end) in enumerate(segments):
        duration = end - start
        command += ["-ss", f"{start:.9f}", "-t", f"{duration:.9f}", "-threads", "3", "-i", str(source)]
        filters.append(f"[{i}:v:0]trim=end_frame={round(duration * rate)},setpts=PTS-STARTPTS[v{i}]")
        audio = f"[{i}:a:0]atrim=duration={duration:.9f},asetpts=PTS-STARTPTS"
        fade = min(0.004, duration / 2)
        if i:
            audio += f",afade=t=in:d={fade:.6f}"
        if i + 1 < len(segments):
            audio += f",afade=t=out:st={duration-fade:.9f}:d={fade:.6f}"
        filters.append(audio + f"[a{i}]")
    video_inputs = "".join(f"[v{i}]" for i in range(len(segments)))
    audio_inputs = "".join(f"[a{i}]" for i in range(len(segments)))
    look = "," + grade_filter(video) if grade else ""
    filters.append(f"{video_inputs}concat=n={len(segments)}:v=1:a=0,settb={rate.denominator}/{rate.numerator},setpts=N{look}[v]")
    filters.append(f"{audio_inputs}concat=n={len(segments)}:v=0:a=1[a]")
    command += ["-filter_complex", ";".join(filters), "-map", "[v]", "-map", "[a]", *h264_options(video),
                "-r", str(rate), "-fps_mode", "cfr", "-video_track_timescale", str(rate.numerator * 1000),
                "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart"]
    if grade:
        command += ["-color_range", "tv"]
    subprocess.run(command + [str(output)], check=True)


def copy_pcm(reader, writer, start, frames):
    reader.setpos(start)
    while frames:
        count = min(frames, 65536)
        data = reader.readframes(count)
        if len(data) != count * 4:
            raise ValueError("Unexpected end of the stereo music file.")
        writer.writeframesraw(data)
        frames -= count


def fit_music(decoded, fitted, target):
    """Repeat a crossfaded middle passage and keep the original song ending."""
    with wave.open(str(decoded), "rb") as source:
        length = source.getnframes()
        extra = target - length
        if length < 2:
            raise ValueError("The music file is empty or too short.")
        if extra < 24000:
            return decoded
        repeats = math.ceil(extra / max(1, min(length // 2, 48000 * 150)))
        span, remainder = divmod(extra, repeats)
        pivot = (length + span) // 2
        stereo = struct.Struct("<hh")
        with wave.open(str(fitted), "wb") as score:
            score.setparams(source.getparams())
            copy_pcm(source, score, 0, pivot)
            for i in range(repeats):
                repeat_length = span + int(i < remainder)
                restart = pivot - repeat_length
                fade = min(48000, repeat_length // 4, length - pivot)
                source.setpos(pivot)
                outgoing = stereo.iter_unpack(source.readframes(fade))
                source.setpos(restart)
                incoming = stereo.iter_unpack(source.readframes(fade))
                blend = bytearray(fade * stereo.size)
                for frame, (left, right) in enumerate(zip(outgoing, incoming)):
                    weight = (1 - math.cos(math.pi * frame / max(1, fade - 1))) / 2
                    pair = [round(a + weight * (b - a)) for a, b in zip(left, right)]
                    stereo.pack_into(blend, frame * stereo.size, *pair)
                score.writeframesraw(blend)
                copy_pcm(source, score, restart + fade, repeat_length - fade)
            copy_pcm(source, score, pivot, length - pivot)
        with wave.open(str(fitted), "rb") as check:
            if check.getnframes() != target:
                raise RuntimeError("The fitted score does not match the picture duration.")
    return fitted


def mix_music(movie, music, output, *, music_lufs=-24):
    ffmpeg = binary("ffmpeg")
    streams = probe(movie)
    if not any(s["codec_type"] == "audio" for s in streams):
        raise SystemExit("Choose an edit containing its original audio.")
    video = next(s for s in streams if s["codec_type"] == "video")
    duration = float(video["duration"])
    samples = round(duration * 48000)
    decoded = output.parent / "decoded-music.wav"
    meter = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-n", "-i", str(music), "-map", "0:a:0",
         "-af", "volume=-6dB,ebur128=framelog=verbose", "-ac", "2", "-ar", "48000",
         "-c:a", "pcm_s16le", str(decoded)], check=True, capture_output=True, text=True,
    )
    levels = re.findall(r"I:\s*([-+\d.]+) LUFS", meter.stderr)
    if not levels or float(levels[-1]) <= -70:
        raise SystemExit("The music file needs an audible audio track.")
    score = fit_music(decoded, output.parent / "fitted-music.wav", samples)
    gain = min(24, music_lufs - float(levels[-1]))
    fade_in, fade_out = min(1.0, duration / 4), min(2.5, duration / 3)
    stereo = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=N/SR/TB"
    filters = [
        f"[1:a:0]{stereo},volume={gain:.2f}dB,apad,atrim=end_sample={samples},afade=t=in:d={fade_in:.6f},"
        f"afade=t=out:st={duration-fade_out:.6f}:d={fade_out:.6f}[music]",
        f"[0:a:0]{stereo},apad,atrim=end_sample={samples},asplit=2[original][key]",
        "[key]highpass=f=120,lowpass=f=5000[voiceband]",
        "[music][voiceband]sidechaincompress=threshold=0.035:ratio=4:attack=20:release=650[bed]",
        f"[original][bed]amix=inputs=2:duration=first:normalize=0,"
        f"alimiter=limit=0.86:level=0:latency=1,apad,atrim=end_sample={samples}[mix]",
    ]
    subprocess.run(
        [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-n", "-i", str(movie),
         "-i", str(score), "-filter_complex", ";".join(filters), "-map", "0:v:0", "-map", "[mix]",
         "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-b:a", "320k",
         "-movflags", "+faststart", "-movie_timescale", "60000", str(output)], check=True,
    )


def choose_music(args, suggested):
    if args.no_music:
        return None
    path = args.music
    if path is None and sys.stdin.isatty():
        choices = f", y for {suggested.name}" if suggested else ""
        answer = input(f"Background music file (Enter to skip{choices}, or enter a path): ").strip()
        if not answer:
            return None
        if suggested and answer.lower() == "y":
            path = suggested
        else:
            path = Path(answer).expanduser()
            if not path.is_file():
                words = shlex.split(answer)
                if len(words) == 1:
                    path = Path(words[0])
    if path is not None:
        path = path.expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"Music file not found: {path}")
    return path


def choose_effect(option, prompt, default):
    if option is not None:
        return option
    if not sys.stdin.isatty():
        return default
    while True:
        answer = input(f"{prompt} [{'Y/n' if default else 'y/N'}] ").strip().lower()
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Enter y or n.")


def choose_finish(args, suggested=None):
    music = choose_music(args, suggested)
    grade = choose_effect(args.grade, "Apply the subtle warm filter?", False)
    args.denoise = choose_effect(args.denoise, "Reduce wind and steady background noise?",
                                 args.mix_existing is None)
    return music, grade


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "review",
        type=Path,
        nargs="?",
        metavar="MOVIE_OR_REVIEW",
        help="Raw video file or reviewed-cut JSON",
    )
    parser.add_argument(
        "--mix-existing", type=Path, metavar="EDIT", help="Finish an edit with music, a grade, or audio cleanup"
    )
    parser.add_argument(
        "--raw",
        type=Path,
        metavar="MOVIE",
        help="Automatically select and frame climbing and ground conversation",
    )
    parser.add_argument(
        "--use-plan", type=Path, metavar="JSON", help="Render a saved raw cut and framing plan"
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Analyze raw footage and save decisions without exporting video",
    )
    parser.add_argument(
        "--editing", choices=("classic", "updated"),
        help="Raw cut selection (default: classic). Both modes use stabilized framing and the current audio mix.",
    )
    parser.add_argument(
        "--no-transitions", action="store_false", dest="transitions",
        help="Disable continuous takeoffs, matched cuts, landing dissolves and sound crossfades in new plans",
    )
    parser.add_argument(
        "--subject",
        metavar="TIME,X,Y",
        help="Optional climber anchor in top-left normalized image coordinates",
    )
    parser.add_argument(
        "--language",
        default="en-US",
        help="On-device transcript locale for raw footage (default en-US, or off)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="FILE.mp4",
        help="Destination for a raw edit and its adjacent JSON plan",
    )
    intro_options = parser.add_mutually_exclusive_group()
    intro_options.add_argument("--choose-intro", action="store_true",
                               help="Review intro moments again, including when using a saved plan")
    intro_options.add_argument("--intro-order", metavar="NUMBERS",
                               help="Use these intro moments in order without prompting, e.g. 3,6,4")
    intro_options.add_argument("--no-intro", action="store_true",
                               help="Skip the intro and its prompt")
    grade_options = parser.add_mutually_exclusive_group()
    grade_options.add_argument(
        "--grade", action="store_true", help="Apply the subtle warm filter without prompting"
    )
    grade_options.add_argument(
        "--no-grade", action="store_false", dest="grade", help="Skip the filter without prompting"
    )
    parser.set_defaults(grade=None)
    parser.add_argument(
        "--denoise", action=argparse.BooleanOptionalAction, default=None,
        help="Detect and reduce environmental noise (on for raw and reviewed cuts, opt in for --mix-existing)",
    )
    music_options = parser.add_mutually_exclusive_group()
    music_options.add_argument("--music", type=Path, metavar="FILE", help="Use this local audio file")
    music_options.add_argument(
        "--no-music", action="store_true", help="Skip the interactive music prompt"
    )
    args = parser.parse_args()
    if (
        args.review
        and args.review.suffix.lower() in {".mov", ".mp4", ".m4v", ".mkv", ".avi", ".mts", ".m2ts"}
        and not args.raw
    ):
        args.raw, args.review = args.review, None
    if sum(x is not None for x in (args.review, args.mix_existing, args.raw, args.use_plan)) != 1:
        parser.error("Provide raw footage, a review JSON, --use-plan JSON, or --mix-existing EDIT.")
    if not args.transitions and not args.raw:
        parser.error("--no-transitions applies only to new raw analysis. Saved plans contain their transitions.")
    if args.editing and not args.raw:
        parser.error("--editing applies only when analyzing a raw movie. Saved plans already contain cuts.")
    if args.use_plan and (args.plan_only or args.subject):
        parser.error("--plan-only and --subject apply when analyzing new raw footage.")
    if not (args.raw or args.use_plan) and (args.output or args.plan_only or args.subject or args.language!="en-US"):
        parser.error("--output, --plan-only, --subject and --language belong to raw footage mode.")
    if not (args.raw or args.use_plan) and (args.choose_intro or args.no_intro or args.intro_order is not None):
        parser.error("Intro choices apply only to raw movies and --use-plan.")
    if args.raw or args.use_plan:
        from raw_climb import raw_workflow

        try:
            raw_workflow(args)
        except (ValueError, FileExistsError) as exc:
            raise SystemExit(str(exc)) from None
        return
    plan = json.loads(args.review.read_text()) if args.review else {}
    suggested = (args.review.parent / plan["suggested_music"]) if plan.get("suggested_music") else None
    music, grade = choose_finish(args, suggested)
    if args.mix_existing:
        if music is None and not grade and not args.denoise:
            print("Music and filter skipped.")
            return
        source = output = args.mix_existing.resolve()
    else:
        source = (args.review.parent / plan["input"]).resolve()
        output = (args.review.parent / plan["output"]).resolve()
    if args.denoise:
        output = output.with_name(f"{output.stem} - noise cleanup.mp4")
    if music:
        output = output.with_name(f"{output.stem} - {music.stem}.mp4")
    if grade:
        output = output.with_name(f"{output.stem} - graded.mp4")
    if output.exists():
        raise SystemExit(f"Output already exists: {output}")
    streams = probe(source)
    video = next(s for s in streams if s["codec_type"] == "video")
    duration = float(video["duration"])
    if args.review and not math.isclose(duration, plan["input_duration_seconds"], abs_tol=0.025):
        raise SystemExit("The source duration does not match this review timeline.")
    segments = list(keep_ranges(plan.get("remove", []), duration))
    if not segments:
        raise SystemExit("The cut list removes the entire video.")
    expected = sum(end - start for start, end in segments)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".climbing-review-") as folder:
        movie = source
        if args.review:
            movie = Path(folder) / "reviewed.mp4"
            render(source, movie, segments, video, grade=grade)
        elif grade:
            movie = Path(folder) / "graded.mp4"
            grade_existing(source, movie, video)
        if args.denoise:
            movie = clean_existing(movie, Path(folder))
            if args.mix_existing and movie == source and not music and not grade:
                print(f"No new export needed. The original edit is at {source}.")
                return
        if music:
            mixed = Path(folder) / "mixed.mp4"
            mix_music(movie, music, mixed)
            movie = mixed
        tracks = probe(movie)
        kinds = ["video", "audio"] if any(s["codec_type"] == "audio" for s in streams) else ["video"]
        for kind in kinds:
            track = next(s for s in tracks if s["codec_type"] == kind)
            if abs(float(track["duration"]) - expected) > 0.05:
                raise RuntimeError(f"Unexpected {kind} duration: {track['duration']}")
        os.link(movie, output)
    print(f"Saved {output} ({expected:.3f} seconds)")


if __name__ == "__main__":
    main()
