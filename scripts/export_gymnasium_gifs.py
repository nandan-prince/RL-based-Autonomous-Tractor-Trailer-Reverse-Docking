"""Convert the submission's Gymnasium MP4s to presentation-ready looping GIFs."""

import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "20261209-1636_submission_gymnasium-replays"
METRICS = ROOT / "results" / EXPERIMENT / "metrics.csv"
MEDIA = ROOT / "reports/presentation/media"
OUTPUT = MEDIA / "gymnasium_gifs"


def convert(row):
    source = ROOT / row["video"]
    destination = OUTPUT / (source.stem + ".gif")
    frames = encode_gif(source, destination)
    return {
        **row,
        "gif": destination.name,
        "frames": frames,
        "size_bytes": destination.stat().st_size,
    }


def encode_gif(source, destination, *, width=960, fps=None):
    """Write and verify a looping GIF from one source video."""
    sampling = "" if fps is None else f"fps={fps},"
    filter_graph = (
        f"[0:v]{sampling}scale={width}:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=96:stats_mode=diff[p];"
        "[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle"
    )
    temp = destination.with_suffix(".tmp.gif")
    try:
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-threads",
                "1",
                "-i",
                str(source),
                "-filter_complex_threads",
                "1",
                "-filter_complex",
                filter_graph,
                "-loop",
                "0",
                str(temp),
            ],
            check=True,
        )
        with Image.open(temp) as gif:
            assert gif.format == "GIF" and gif.is_animated and gif.info["loop"] == 0
            gif.seek(gif.n_frames - 1)
            gif.load()
            frames = gif.n_frames
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
    return frames


def main():
    with METRICS.open(encoding="utf-8", newline="") as file:
        rows = [
            {
                key: row[key]
                for key in ("case", "method", "outcome", "episode_seed", "video")
            }
            for row in csv.DictReader(file)
        ]
    rows.append(
        {
            "case": "archived-compact-90deg-demo",
            "method": "compact-arc90-final",
            "outcome": "success",
            "episode_seed": "200002",
            "video": str((MEDIA / "compact_90deg_ppo_2d.mp4").relative_to(ROOT)),
        }
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(convert, rows))
    with (OUTPUT / "index.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved {len(results)} animated GIFs in {OUTPUT}")


if __name__ == "__main__":
    main()
