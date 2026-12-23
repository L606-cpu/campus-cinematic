#!/usr/bin/env python3
"""Campus movie CLI. No network access. Writes into a dedicated run directory."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from flight import load_sites, plan, validate
from model import build
from PIL import Image
from score import peaks, write_score

HERE = Path(__file__).resolve().parent


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda obj: obj.tolist(),
        )
        + "\n"
    )
    tmp.replace(path)


def probe(file):
    return json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_streams",
                "-of",
                "json",
                str(file),
            ]
        )
    )["streams"]


def verify(file, w, h, fps, n, audio):
    tracks = probe(file)
    v = next(x for x in tracks if x["codec_type"] == "video")
    validate(
        (v["width"], v["height"]) == (w, h)
        and int(v["nb_read_frames"]) == n
        and Fraction(v["avg_frame_rate"]) == fps
        and v["codec_name"] == "h264",
        f"{file}: unexpected video format, duration or frame count",
    )
    validate(abs(float(v["duration"]) - n / fps) < 0.5 / fps, "video duration error")
    out = dict(
        file=file.name,
        frames=n,
        size=[w, h],
        fps=fps,
        video=v["codec_name"],
        seconds=float(v["duration"]),
    )
    if audio:
        a = next(x for x in tracks if x["codec_type"] == "audio")
        validate(
            a["codec_name"] == "aac" and abs(float(a["duration"]) - n / fps) < 0.080,
            "audio duration or codec error",
        )
        out.update(audio=a["codec_name"], audio_seconds=float(a["duration"]))
    return out


def preview(renderer, shots, out):
    w, h = renderer.w, renderer.h
    rows = len(shots)
    cols = 4 if h >= w else 2
    width = min(w, 400 if cols == 4 else 720)
    height = round(h * width / w)
    sheet = Image.new(
        "RGB",
        (width * cols + 6 * (cols - 1), rows * height + 6 * (rows - 1)),
        (18, 22, 25),
    )
    for j, shot in enumerate(shots):
        for k, u in enumerate([0, 0.45, 0.65, 0.96] if cols == 4 else [0.12, 0.83]):
            i = shot["start"] + round((shot["stop"] - shot["start"] - 1) * u)
            im = Image.frombytes("RGB", (w, h), renderer.frame(shot, i))
            validate(
                np.std(np.asarray(im.convert("L"))) > 2,
                f"flat frame {i + 1}, inspect camera",
            )
            im = im.resize((width, height), Image.Resampling.LANCZOS)
            sheet.paste(im, (k * (width + 6), j * (height + 6)))
    sheet.save(out / "preview.jpg", quality=94)


def shot_hash(renderer, model, data, ss):
    h = hashlib.sha256()
    for p in sorted([*HERE.glob("*.py"), *HERE.glob("*.glsl")]):
        h.update(p.read_bytes())
    for group in model.groups.values():
        h.update(group)
    h.update(
        json.dumps(
            [
                renderer.device,
                data["name"],
                data.get("subtitle"),
                renderer.titles,
                renderer.fps,
                renderer.total,
                renderer.w,
                renderer.h,
                ss,
                os.getenv("CAMPUS_FONT"),
            ],
            ensure_ascii=False,
        ).encode()
    )
    h.update(renderer.facade_bytes)
    if os.getenv("CAMPUS_FONT"):
        h.update(Path(os.environ["CAMPUS_FONT"]).read_bytes())
    return h


def film(renderer, shots, data, music, offset, out, model, ss):
    w, h, fps, n = renderer.w, renderer.h, renderer.fps, renderer.total
    base = shot_hash(renderer, model, data, ss)
    cache = out / "shots"
    cache.mkdir(exist_ok=True)
    paths = []
    for j, shot in enumerate(shots):
        digest = base.copy()
        digest.update(
            json.dumps(shot, sort_keys=True, default=lambda obj: obj.tolist()).encode()
        )
        file = cache / f"{j + 1:02d}-{digest.hexdigest()[:16]}.mp4"
        paths.append(file)
        length = shot["stop"] - shot["start"]
        if file.is_file():
            try:
                verify(file, w, h, fps, length, False)
                print("Cached", file.name, flush=True)
                continue
            except (ValueError, KeyError, StopIteration, subprocess.CalledProcessError):
                pass
        temp = file.with_suffix(".part.mp4")
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            "scale=out_color_matrix=bt709,format=yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:v",
            "libx264",
            "-threads",
            "6",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-video_track_timescale",
            str(fps * 1000),
            str(temp),
        ]
        then = time.monotonic()
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            try:
                for i in range(shot["start"], shot["stop"]):
                    process.stdin.write(renderer.frame(shot, i))
                process.stdin.close()
                if process.wait():
                    raise RuntimeError("video encoding failed")
            except BaseException:
                process.kill()
                raise
        verify(temp, w, h, fps, length, False)
        temp.replace(file)
        print(
            f"Shot {j + 1}/{len(shots)}: {length} frames, {time.monotonic() - then:.1f}s",
            flush=True,
        )
    # Portable optional second edit via Qingyun Cine's build_trailer.py.
    recut = dict(
        canvas=f"{w}x{h}",
        fps=fps,
        output="recut.mp4",
        clips=[
            dict(
                src=f"shots/{file.name}",
                start=0,
                end=(shot["stop"] - shot["start"]) / fps,
            )
            for file, shot in zip(paths, shots)
        ],
    )
    if music:
        recut.update(
            bgm="score.wav" if music == out / "score.wav" else str(music.resolve()),
            bgm_start=offset,
            bgm_gain_db=0,
        )
    save(out / "qingyun.json", recut)
    listing = out / "concat.txt"
    # Segment container durations may round up to the next millisecond.
    # Use differences between absolute boundaries so rounding never accumulates.
    timestamps = [0] + [round(s["stop"] * 1_000_000 / fps) for s in shots]
    listing.write_text(
        "".join(
            f"file 'shots/{file.name}'\nduration {(b - a) / 1e6:.6f}\n"
            for file, a, b in zip(paths, timestamps, timestamps[1:])
        )
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "1",
        "-i",
        str(listing),
    ]
    if music:
        fade = min(0.43, n / fps * 0.21)
        cmd += [
            "-ss",
            str(offset),
            "-i",
            str(music),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-af",
            f"aresample=48000,apad,atrim=duration={n / fps:.9f},afade=t=out:st={n / fps - fade}:d={fade}",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
        ]
    else:
        cmd += ["-an"]
    temp = out / "movie.part.mp4"
    cmd += ["-c:v", "copy", "-movflags", "+faststart", str(temp)]
    subprocess.run(cmd, check=True)
    report = verify(temp, w, h, fps, n, bool(music))
    temp.replace(out / "movie.mp4")
    report.update(
        file="movie.mp4", renderer=renderer.device, shots=[file.name for file in paths]
    )
    save(out / "verification.json", report)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "preview", "render", "blend", "all"])
    parser.add_argument("config", type=Path)
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--size", help="WIDTHxHEIGHT, even dimensions")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--fps", type=int)
    parser.add_argument(
        "--ss", type=float, choices=[1, 1.5, 2], default=1, help="supersampling"
    )
    music = parser.add_mutually_exclusive_group()
    music.add_argument("--music", type=Path)
    music.add_argument("--silent", action="store_true")
    parser.add_argument("--offset", type=float, default=0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="update the same dedicated run, preserving reusable shots",
    )
    args = parser.parse_args()
    raw = json.loads(args.config.read_text())
    data = dict(size=[720, 1280], duration=12, fps=30, bpm=120)
    data.update(raw)
    validate(isinstance(data["name"], str) and data["name"].strip(), "name required")
    if raw.get("camera") and not raw.get("shots"):
        # Campus 3D Modeling blockout-style [frame, xyz, look-at, focal_mm].
        rows = np.array(raw["camera"], float)
        validate(
            rows.ndim == 2
            and rows.shape[1] == 8
            and rows[0, 0] == 1
            and len(rows) > 1
            and np.all(np.diff(rows[:, 0]) > 0)
            and np.all(rows[:, -1] > 0),
            "invalid legacy camera",
        )

        data["fps"] = raw.get("fps", 24)
        data["duration"] = raw.get("duration", rows[-1, 0] / data["fps"])
        data["size"] = raw.get("size", [1920, 1080])
        ratio = min(data["size"]) / max(data["size"])
        keys = [
            [
                (r[0] - 1) / (rows[-1, 0] - 1),
                *r[1:7],
                math.degrees(2 * math.atan(18 * ratio / r[7])),
                0,
            ]
            for r in rows
        ]
        data["shots"] = [dict(move="keys", keys=keys, smooth=False)]
    if args.size:
        data["size"] = list(map(int, args.size.lower().split("x")))
    if args.fps is not None:
        data["fps"] = args.fps
    if args.duration is not None:
        data["duration"] = args.duration
    fps = data["fps"]
    validate(
        type(fps) == int
        and 1 <= fps <= 120
        and math.isfinite(data["duration"])
        and data["duration"] > 0
        and 30 <= data["bpm"] <= 280,
        "check duration, bpm and fps",
    )
    n = round(data["duration"] * fps)
    data["duration"] = n / fps
    if args.music:
        validate(
            args.music.is_file() and args.offset >= 0,
            "supply a music file and a nonnegative offset",
        )
        pulse = peaks(args.music, fps, n / fps, args.offset)
    else:
        validate(not args.offset, "offset requires --music")
        pulse = (
            []
            if args.silent
            else [
                (round(i * 60 * fps / data["bpm"]), 1.0)
                for i in range(1, math.ceil(n / fps * data["bpm"] / 60))
            ]
        )
    sites = load_sites(data)
    for site in sites.values():
        if site["type"] == "facade":
            src = (args.config.resolve().parent / site["image"]).resolve()
            with Image.open(src) as im:
                im.verify()
            site["image"] = str(src)
    shots = plan(data, sites, pulse)
    out = args.out.resolve()
    stamp = out / ".campus-cinematic"
    run_id = hashlib.sha256()
    run_id.update(args.config.read_bytes())
    run_id.update(
        json.dumps(
            [
                data["size"],
                data["fps"],
                n,
                str(args.music.resolve()) if args.music else None,
                args.offset,
                args.silent,
                args.ss,
            ]
        ).encode()
    )
    for site in sites.values():
        if site["type"] == "facade":
            run_id.update(Path(site["image"]).read_bytes())
    if args.music:
        with args.music.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1048576), b""):
                run_id.update(chunk)
    if os.getenv("CAMPUS_FONT"):
        run_id.update(Path(os.environ["CAMPUS_FONT"]).read_bytes())
    for file in sorted([*HERE.glob("*.py"), *HERE.glob("*.glsl")]):
        run_id.update(file.read_bytes())
    marker = str(args.config.resolve()) + "\n" + run_id.hexdigest()
    if out.exists() and any(out.iterdir()):
        validate(
            args.resume and stamp.is_file() and stamp.read_text() == marker,
            "use a fresh output folder or --resume with identical inputs, parameters and scripts",
        )
    out.mkdir(parents=True, exist_ok=True)
    stamp.write_text(marker)
    report = dict(
        name=data["name"],
        size=data["size"],
        fps=fps,
        frames=n,
        seconds=n / fps,
        source=data.get("source", "unverified"),
        music="silent"
        if args.silent
        else (str(args.music.resolve()) if args.music else "synth"),
        offset=args.offset,
        transients=len(pulse),
        shots=[{k: v for k, v in s.items() if k != "path"} for s in shots],
    )
    report["swept_clearance_m"] = 0.6
    print(
        data["name"],
        data["size"],
        n,
        "frames | cuts:",
        [s["start"] for s in shots],
        "| camera lift (m):",
        [round(s["lift"], 1) for s in shots],
        flush=True,
    )
    # Save normalized inputs and exact poses. Local facade paths are absolute.
    save(
        out / "campus.json",
        {
            **data,
            "sites": [{k: v for k, v in s.items() if k != "R"} for s in sites.values()],
        },
    )
    save(out / "poses.json", [s["path"].round(7) for s in shots])
    save(out / "edit_plan.json", report)
    if args.mode == "plan":
        print("Output:", out)
        return
    model = build(data, sites, shots)
    song = args.music
    if args.mode != "preview" and not song and not args.silent:
        song = out / "score.wav"
        write_score(song, n / fps, data["bpm"], data.get("seed", 1))
    if args.mode in ["render", "preview", "all"]:
        from view import Renderer

        r = Renderer(data, sites, model, args.ss)
        try:
            preview(r, shots, out)
            if args.mode != "preview":
                film(r, shots, data, song, args.offset, out, model, args.ss)
        finally:
            r.ctx.release()
    if args.mode in ["blend", "all"]:
        from editor import export

        if args.music:
            # Pack only the used excerpt. This preserves sub-frame offsets for editing.
            song = out / "excerpt.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    str(args.offset),
                    "-i",
                    str(args.music),
                    "-map",
                    "0:a:0",
                    "-af",
                    f"apad,atrim=duration={n / fps:.9f}",
                    "-ac",
                    "2",
                    "-ar",
                    "48000",
                    str(song),
                ],
                check=True,
            )
        export(data, sites, model, shots, out, song)
    print("Output:", out)


if __name__ == "__main__":
    try:
        cli()
    except (ValueError, KeyError, FileNotFoundError) as e:
        sys.exit(f"Campus input error: {e}")
