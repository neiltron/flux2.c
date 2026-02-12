#!/usr/bin/env python3
"""
Generate a style-morph random walk video using flux --morph-daemon.

Workflow:
1) Ensure five anchor latents exist (encode from images if needed)
2) Start morph daemon with those anchors
3) Emit preview/render frames along a random walk in (x, y)
4) Compile frames into a video with ffmpeg
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
import subprocess
import sys
from pathlib import Path


ANCHORS = ["center", "tl", "tr", "bl", "br"]


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {result.returncode}")


def read_json_line(proc: subprocess.Popen[str]) -> dict:
    assert proc.stdout is not None
    while True:
        line = proc.stdout.readline()
        if line == "":
            code = proc.poll()
            raise RuntimeError(f"Daemon exited unexpectedly (code={code})")
        line = line.strip()
        if not line:
            continue
        # Daemon logs may be interleaved if streams are merged.
        if not line.startswith("{"):
            print(line)
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            print(line)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def smoothstep01(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def validate_no_whitespace_path(p: Path) -> None:
    if any(ch.isspace() for ch in str(p)):
        raise ValueError(
            f"Path contains whitespace and cannot be used with daemon output parsing: {p}"
        )


def resolve_flux_binary(path_arg: str, repo_root: Path) -> Path:
    p = Path(path_arg)
    if p.is_absolute():
        return p
    return (repo_root / p).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate random walk frames/video using flux morph daemon"
    )

    parser.add_argument("--model-dir", default="flux-klein-4b", help="Model directory")
    parser.add_argument("--flux-binary", default="flux", help="Path to flux binary")
    parser.add_argument("--prompt", default="", help="Prompt used for preview/render")
    parser.add_argument(
        "--output-dir",
        default="morph_walk_output",
        help="Output directory (frames, latents, metadata, video)",
    )

    # Anchor inputs: either image or latent per anchor.
    for name in ANCHORS:
        parser.add_argument(f"--{name}-image", help=f"{name} anchor image path")
        parser.add_argument(f"--{name}-latent", help=f"{name} anchor latent path (.flxlat)")

    parser.add_argument(
        "--mode",
        choices=["preview", "render"],
        default="preview",
        help="Use daemon preview or render command for frame generation",
    )
    parser.add_argument("--frames", type=int, default=120, help="Number of frames")
    parser.add_argument("--fps", type=int, default=12, help="Output video FPS")
    parser.add_argument("--seed", type=int, default=42, help="Generation seed per frame")
    parser.add_argument(
        "--walk-seed", type=int, default=1234, help="Random seed for random walk path"
    )
    parser.add_argument(
        "--path-mode",
        choices=["flow", "walk", "lissajous", "waypoints"],
        default="flow",
        help="Path generator for (x,y) trajectory",
    )
    parser.add_argument(
        "--step-std",
        type=float,
        default=0.09,
        help="Random-walk step std-dev (used by --path-mode walk)",
    )
    parser.add_argument(
        "--walk-inertia",
        type=float,
        default=0.82,
        help="Random-walk inertia (used by --path-mode walk)",
    )

    parser.add_argument(
        "--flow-speed",
        type=float,
        default=0.03,
        help="Base speed for --path-mode flow",
    )
    parser.add_argument(
        "--flow-speed-jitter",
        type=float,
        default=0.004,
        help="Per-frame speed jitter for --path-mode flow",
    )
    parser.add_argument(
        "--flow-turn-std",
        type=float,
        default=0.16,
        help="Heading turn std-dev (radians/frame) for --path-mode flow",
    )
    parser.add_argument(
        "--flow-min-speed",
        type=float,
        default=0.01,
        help="Min speed clamp for --path-mode flow",
    )
    parser.add_argument(
        "--flow-max-speed",
        type=float,
        default=0.08,
        help="Max speed clamp for --path-mode flow",
    )

    parser.add_argument(
        "--lissajous-ax",
        type=float,
        default=0.92,
        help="X amplitude for --path-mode lissajous",
    )
    parser.add_argument(
        "--lissajous-ay",
        type=float,
        default=0.92,
        help="Y amplitude for --path-mode lissajous",
    )
    parser.add_argument(
        "--lissajous-fx",
        type=float,
        default=1.0,
        help="X cycle count across clip for --path-mode lissajous",
    )
    parser.add_argument(
        "--lissajous-fy",
        type=float,
        default=1.7,
        help="Y cycle count across clip for --path-mode lissajous",
    )
    parser.add_argument(
        "--lissajous-random-phase",
        action="store_true",
        help="Use random phase offsets for --path-mode lissajous",
    )

    parser.add_argument(
        "--waypoint-min-frames",
        type=int,
        default=18,
        help="Minimum frames per segment for --path-mode waypoints",
    )
    parser.add_argument(
        "--waypoint-max-frames",
        type=int,
        default=42,
        help="Maximum frames per segment for --path-mode waypoints",
    )
    parser.add_argument(
        "--waypoint-min-dist",
        type=float,
        default=0.35,
        help="Minimum distance between waypoint targets",
    )
    parser.add_argument(
        "--waypoint-arc",
        type=float,
        default=0.18,
        help="Arc amount for curved waypoint interpolation",
    )

    parser.add_argument("--morph-beta", type=float, default=3.0, help="Center stickiness beta")

    parser.add_argument("--width", type=int, default=1024, help="Render width")
    parser.add_argument("--height", type=int, default=1024, help="Render height")
    parser.add_argument("--steps", type=int, default=4, help="Render steps")
    parser.add_argument("--guidance", type=float, default=1.0, help="Render guidance")

    parser.add_argument(
        "--anchor-width",
        type=int,
        default=0,
        help="Width used when encoding anchor images (default: preview width)",
    )
    parser.add_argument(
        "--anchor-height",
        type=int,
        default=0,
        help="Height used when encoding anchor images (default: preview height)",
    )

    parser.add_argument("--preview-width", type=int, default=512, help="Preview width")
    parser.add_argument("--preview-height", type=int, default=512, help="Preview height")
    parser.add_argument("--preview-steps", type=int, default=4, help="Preview steps")
    parser.add_argument("--preview-guidance", type=float, default=1.0, help="Preview guidance")

    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip ffmpeg video compilation (frames still generated)",
    )
    parser.add_argument(
        "--video-name",
        default="morph_random_walk.mp4",
        help="Output video filename inside output dir",
    )
    parser.add_argument("--crf", type=int, default=18, help="ffmpeg CRF (lower is higher quality)")
    return parser.parse_args()


def ensure_anchor_latents(
    args: argparse.Namespace, flux_bin: Path, model_dir: str, latents_dir: Path, repo_root: Path
) -> dict[str, Path]:
    latents: dict[str, Path] = {}
    for name in ANCHORS:
        latent_arg = getattr(args, f"{name}_latent")
        image_arg = getattr(args, f"{name}_image")

        if latent_arg:
            p = Path(latent_arg).expanduser().resolve()
            if not p.exists():
                raise FileNotFoundError(f"{name} latent not found: {p}")
            latents[name] = p
            continue

        if not image_arg:
            raise ValueError(
                f"Missing anchor input for '{name}'. Provide --{name}-image or --{name}-latent."
            )

        image_path = Path(image_arg).expanduser().resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"{name} image not found: {image_path}")

        latent_out = latents_dir / f"{name}.flxlat"
        cmd = [
            str(flux_bin),
            "-d",
            model_dir,
            "-i",
            str(image_path),
            "-W",
            str(args.anchor_width),
            "-H",
            str(args.anchor_height),
            "--encode-latent",
            str(latent_out),
            "-q",
        ]
        run_cmd(cmd, cwd=repo_root)
        latents[name] = latent_out

    return latents


def generate_path_points(args: argparse.Namespace) -> list[tuple[float, float]]:
    rng = random.Random(args.walk_seed)
    n = args.frames
    points: list[tuple[float, float]] = []

    if args.path_mode == "walk":
        x = 0.0
        y = 0.0
        vx = 0.0
        vy = 0.0
        inertia = clamp(args.walk_inertia, 0.0, 0.99)
        for _ in range(n):
            vx = inertia * vx + rng.gauss(0.0, args.step_std)
            vy = inertia * vy + rng.gauss(0.0, args.step_std)
            x = clamp(x + vx, -1.0, 1.0)
            y = clamp(y + vy, -1.0, 1.0)
            points.append((x, y))
        return points

    if args.path_mode == "flow":
        x = 0.0
        y = 0.0
        heading = rng.uniform(-math.pi, math.pi)
        speed = args.flow_speed
        min_speed = min(args.flow_min_speed, args.flow_max_speed)
        max_speed = max(args.flow_min_speed, args.flow_max_speed)

        for _ in range(n):
            heading += rng.gauss(0.0, args.flow_turn_std)
            speed = clamp(speed + rng.gauss(0.0, args.flow_speed_jitter), min_speed, max_speed)

            nx = x + math.cos(heading) * speed
            ny = y + math.sin(heading) * speed

            # Reflect heading at borders instead of hard-clamping trajectory.
            if nx < -1.0 or nx > 1.0:
                heading = math.pi - heading
                nx = clamp(nx, -1.0, 1.0)
            if ny < -1.0 or ny > 1.0:
                heading = -heading
                ny = clamp(ny, -1.0, 1.0)

            x, y = nx, ny
            points.append((x, y))
        return points

    if args.path_mode == "lissajous":
        phase_x = rng.uniform(0.0, 2.0 * math.pi) if args.lissajous_random_phase else 0.0
        phase_y = rng.uniform(0.0, 2.0 * math.pi) if args.lissajous_random_phase else math.pi / 2.0

        denom = max(1, n - 1)
        for i in range(n):
            t = i / denom
            x = args.lissajous_ax * math.sin(2.0 * math.pi * args.lissajous_fx * t + phase_x)
            y = args.lissajous_ay * math.sin(2.0 * math.pi * args.lissajous_fy * t + phase_y)
            points.append((clamp(x, -1.0, 1.0), clamp(y, -1.0, 1.0)))
        return points

    # path_mode == "waypoints"
    seg_min = max(2, args.waypoint_min_frames)
    seg_max = max(seg_min, args.waypoint_max_frames)
    min_dist = clamp(args.waypoint_min_dist, 0.0, 2.0)
    arc = max(0.0, args.waypoint_arc)

    x = 0.0
    y = 0.0
    prev_target: tuple[float, float] | None = None

    while len(points) < n:
        target = None
        for _ in range(200):
            tx = rng.uniform(-1.0, 1.0)
            ty = rng.uniform(-1.0, 1.0)
            if math.hypot(tx - x, ty - y) < min_dist:
                continue
            if prev_target is not None and math.hypot(tx - prev_target[0], ty - prev_target[1]) < min_dist * 0.75:
                continue
            target = (tx, ty)
            break
        if target is None:
            target = (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0))

        sx, sy = x, y
        tx, ty = target
        seg_frames = rng.randint(seg_min, seg_max)
        seg_len = max(1e-6, math.hypot(tx - sx, ty - sy))
        dx = (tx - sx) / seg_len
        dy = (ty - sy) / seg_len
        # Perpendicular for optional arc bowing.
        px, py = -dy, dx
        arc_sign = -1.0 if rng.random() < 0.5 else 1.0
        arc_amp = arc * seg_len * arc_sign

        for j in range(seg_frames):
            if len(points) >= n:
                break
            t = (j + 1) / seg_frames
            e = smoothstep01(t)
            bx = sx + (tx - sx) * e
            by = sy + (ty - sy) * e
            bow = math.sin(math.pi * t) * arc_amp
            bx += px * bow
            by += py * bow
            points.append((clamp(bx, -1.0, 1.0), clamp(by, -1.0, 1.0)))

        x, y = points[-1]
        prev_target = target

    return points


def main() -> int:
    args = parse_args()
    if args.frames <= 0:
        raise ValueError("--frames must be > 0")
    if args.step_std < 0:
        raise ValueError("--step-std must be >= 0")
    if not (0.0 <= args.walk_inertia < 1.0):
        raise ValueError("--walk-inertia must be in [0, 1)")
    if args.morph_beta <= 0:
        raise ValueError("--morph-beta must be > 0")

    if args.anchor_width <= 0:
        args.anchor_width = args.preview_width
    if args.anchor_height <= 0:
        args.anchor_height = args.preview_height

    if args.anchor_width < 64 or args.anchor_height < 64:
        raise ValueError("anchor encoding size must be >= 64x64")
    if args.anchor_width % 16 != 0 or args.anchor_height % 16 != 0:
        raise ValueError("anchor encoding size must be divisible by 16")

    repo_root = Path(__file__).resolve().parents[1]
    output_dir = Path(args.output_dir).expanduser().resolve()
    validate_no_whitespace_path(output_dir)

    frames_dir = output_dir / "frames"
    latents_dir = output_dir / "latents"
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    latents_dir.mkdir(parents=True, exist_ok=True)

    flux_bin = resolve_flux_binary(args.flux_binary, repo_root)
    if not flux_bin.exists():
        raise FileNotFoundError(f"flux binary not found: {flux_bin}")

    if shutil.which("ffmpeg") is None and not args.no_video:
        raise RuntimeError("ffmpeg not found in PATH (use --no-video to skip compile)")

    prep_start = time.perf_counter()
    print("Preparing anchor latents...")
    latents = ensure_anchor_latents(args, flux_bin, args.model_dir, latents_dir, repo_root)
    prep_seconds = time.perf_counter() - prep_start

    daemon_cmd = [
        str(flux_bin),
        "-d",
        args.model_dir,
        "--morph-daemon",
        "--anchor-center-latent",
        str(latents["center"]),
        "--anchor-tl-latent",
        str(latents["tl"]),
        "--anchor-tr-latent",
        str(latents["tr"]),
        "--anchor-bl-latent",
        str(latents["bl"]),
        "--anchor-br-latent",
        str(latents["br"]),
        "--morph-beta",
        str(args.morph_beta),
        "--preview-width",
        str(args.preview_width),
        "--preview-height",
        str(args.preview_height),
        "--preview-steps",
        str(args.preview_steps),
        "--preview-guidance",
        str(args.preview_guidance),
        "-W",
        str(args.width),
        "-H",
        str(args.height),
        "-s",
        str(args.steps),
        "-g",
        str(args.guidance),
        "-p",
        args.prompt,
        "-q",
    ]

    print("+", " ".join(daemon_cmd))
    proc = subprocess.Popen(
        daemon_cmd,
        cwd=str(repo_root),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    frame_times_ms: list[float] = []
    run_start = time.perf_counter()
    try:
        ready = read_json_line(proc)
        if not ready.get("ok") or ready.get("event") != "ready":
            raise RuntimeError(f"Unexpected daemon ready payload: {ready}")
        print("Daemon ready:", ready)

        path_points = generate_path_points(args)
        print(f"Path mode: {args.path_mode} ({len(path_points)} points)")

        meta_path = output_dir / "frames.jsonl"
        with meta_path.open("w", encoding="utf-8") as meta:
            for i, (x, y) in enumerate(path_points):
                frame_path = frames_dir / f"frame_{i:05d}.png"
                validate_no_whitespace_path(frame_path)

                cmd = f"{args.mode} {x:.6f} {y:.6f} {args.seed} {frame_path}\n"
                frame_t0 = time.perf_counter()
                assert proc.stdin is not None
                proc.stdin.write(cmd)
                proc.stdin.flush()

                resp = read_json_line(proc)
                if not resp.get("ok"):
                    raise RuntimeError(f"Daemon error on frame {i}: {resp}")
                frame_ms = (time.perf_counter() - frame_t0) * 1000.0
                frame_times_ms.append(frame_ms)

                resp["frame"] = i
                resp["x"] = x
                resp["y"] = y
                resp["frame_gen_ms"] = round(frame_ms, 3)
                meta.write(json.dumps(resp) + "\n")
                print(f"[{i + 1}/{args.frames}] {frame_path.name} ({frame_ms:.1f} ms)")

            proc.stdin.write("quit\n")
            proc.stdin.flush()
            _ = read_json_line(proc)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

    video_seconds = 0.0
    if not args.no_video:
        video_path = output_dir / args.video_name
        video_t0 = time.perf_counter()
        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(args.fps),
            "-i",
            str(frames_dir / "frame_%05d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(args.crf),
            "-movflags",
            "+faststart",
            str(video_path),
        ]
        run_cmd(ffmpeg_cmd)
        video_seconds = time.perf_counter() - video_t0
        print(f"Video written: {video_path}")

    run_seconds = time.perf_counter() - run_start
    if frame_times_ms:
        sorted_ms = sorted(frame_times_ms)
        n = len(sorted_ms)
        mean_ms = sum(sorted_ms) / n
        p50_ms = sorted_ms[n // 2]
        p90_ms = sorted_ms[min(n - 1, int(math.ceil(0.90 * n)) - 1)]
        timing = {
            "count": n,
            "min_ms": round(sorted_ms[0], 3),
            "p50_ms": round(p50_ms, 3),
            "p90_ms": round(p90_ms, 3),
            "mean_ms": round(mean_ms, 3),
            "max_ms": round(sorted_ms[-1], 3),
        }
    else:
        timing = {
            "count": 0,
            "min_ms": 0.0,
            "p50_ms": 0.0,
            "p90_ms": 0.0,
            "mean_ms": 0.0,
            "max_ms": 0.0,
        }

    summary = {
        "path_mode": args.path_mode,
        "frames": args.frames,
        "fps": args.fps,
        "mode": args.mode,
        "prompt": args.prompt,
        "prep_seconds": round(prep_seconds, 3),
        "run_seconds": round(run_seconds, 3),
        "video_seconds": round(video_seconds, 3),
        "frame_timing": timing,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        "Frame timing (ms): "
        f"min={timing['min_ms']} p50={timing['p50_ms']} "
        f"p90={timing['p90_ms']} mean={timing['mean_ms']} max={timing['max_ms']}"
    )
    print(f"Summary written: {summary_path}")
    print(f"Done. Frames directory: {frames_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        raise SystemExit(1)
