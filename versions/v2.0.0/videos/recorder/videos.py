"""Encode one successful image-goal navigation rollout using CPU H.264."""
from functools import lru_cache
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ACTIONS = ("前进", "后退", "左转", "右转", "停车")
WIDTH, HEIGHT, FPS = 480, 256, 4
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@lru_cache(maxsize=1)
def _encoder():
    explicit = os.environ.get("VUSFA_FFMPEG")
    if explicit:
        return explicit
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


@lru_cache(maxsize=4)
def _font(size):
    return ImageFont.truetype(os.environ.get("VUSFA_FONT", str(Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts/msyh.ttc")), size)


def _image(source):
    if isinstance(source, (str, os.PathLike)):
        with Image.open(source) as original:
            return original.convert("RGB")
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    return Image.fromarray(np.asarray(source)).convert("RGB")


def _label(draw, title):
    lines = [""]
    for char in str(title):
        if draw.textlength(lines[-1] + char, font=_font(16)) > 208:
            if len(lines) == 2:
                lines[-1] = lines[-1][:-1] + "…"
                break
            lines.append("")
        lines[-1] += char
    for i, line in enumerate(lines):
        draw.text((252, 9 + i * 20), line, font=_font(16), fill="#ffffff")


def _check_movie(movie, expected_frames):
    args = [_encoder(), "-v", "error", "-xerror", "-nostdin", "-threads", "1",
            "-i", str(movie), "-map", "0:v:0", "-f", "null", "-",
            "-progress", "pipe:1", "-nostats"]
    process = subprocess.run(args, capture_output=True, creationflags=HIDDEN, check=True)
    counts = [int(v.split(b"=", 1)[1]) for v in process.stdout.splitlines()
              if v.startswith(b"frame=")]
    if not counts or counts[-1] != expected_frames:
        raise ValueError(f"Video frame count differs: {counts!r} vs {expected_frames}")


def save_video(path, frame_paths, actions, goal_image, title, start_distance, poses=None):
    """Write and fully decode an MP4. One action lands on the following RGB frame.

    Frames can be paths, PIL images, or uint8 RGB arrays. The optional position
    array has rows (world x in metres, world z in metres, heading in degrees).
    """
    dest = Path(path)
    total = len(actions)
    if total < 1 or len(frame_paths) != total + 1 or int(actions[-1]) != 4:
        raise ValueError("A successful rollout needs initial RGB, one RGB per action, and final STOP.")
    if poses is not None and len(poses) != len(frame_paths):
        raise ValueError("Pose/frame counts differ.")
    base = Image.new("RGB", (WIDTH, HEIGHT), "#14272b")
    d = ImageDraw.Draw(base)
    _label(d, title)
    d.text((252, 53), "目标参考画面", font=_font(14), fill="#b2c9c8")
    base.paste(_image(goal_image).resize((128, 128), Image.Resampling.LANCZOS), (252, 75))
    d.text((252, 220), f"起点可行走距离 {float(start_distance):.2f} 米",
           font=_font(14), fill="#c8dddd")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".recording-", suffix=".mp4")
    os.close(fd)
    tmp = Path(tmp)
    try:
        args = [_encoder(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
                "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
                "-threads", "1", "-preset", "veryfast", "-crf", "19", "-pix_fmt",
                "yuv420p", "-movflags", "+faststart", str(tmp)]
        count = 0
        with tempfile.TemporaryFile() as errors:
            with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                  stderr=errors, creationflags=HIDDEN) as proc:
                try:
                    for step, item in enumerate(frame_paths):
                        canvas = base.copy()
                        rgb = _image(item)
                        if rgb.size != (224, 224):
                            rgb = rgb.resize((224, 224), Image.Resampling.BILINEAR)
                        canvas.paste(rgb, (8, 7))
                        action = ACTIONS[int(actions[step-1])] if step else "起点"
                        caption = "成功停车" if step == total else action
                        draw = ImageDraw.Draw(canvas)
                        draw.text((8, 232), f"{step}/{total} 步   {caption}", font=_font(14),
                                  fill="#9ae3ad" if step == total else "#e7f3f1")
                        repeat = FPS if step in (0, total) else 1
                        raw = canvas.tobytes()
                        for _ in range(repeat):
                            proc.stdin.write(raw)
                        count += repeat
                finally:
                    proc.stdin.close()
                if proc.wait():
                    errors.seek(0)
                    raise RuntimeError(errors.read().decode(errors="replace"))
        _check_movie(tmp, count)
        tmp.replace(dest)
        return count
    finally:
        tmp.unlink(missing_ok=True)
