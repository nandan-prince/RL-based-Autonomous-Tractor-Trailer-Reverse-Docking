"""Read-only window for saved or live PPO training metrics."""

from __future__ import annotations

import argparse
import csv
import io
import json
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace

import yaml

from trailer_docking.training.metrics import DIAGNOSTIC_COLUMNS
from trailer_docking.ui.metrics_view import TrainingMetricsView


def read_history(path: Path) -> tuple[SimpleNamespace, ...]:
    # A separate writer may be appending the last row while we read the file.
    complete, _, _ = path.read_text(encoding="utf-8").rpartition("\n")
    records = []
    for row in csv.DictReader(io.StringIO(complete)):
        diagnostics = None
        if row.get("final_dock_distance_m"):
            values = {}
            for key in DIAGNOSTIC_COLUMNS:
                value = row.get(key)
                if key.endswith("reward_terms"):
                    values[key] = json.loads(value) if value else {}
                elif key in ("drifted", "recovered"):
                    values[key] = value == "True"
                elif key == "full_rig_success":
                    values[key] = None if not value else value == "True"
                else:
                    values[key] = float(value) if value else None
            diagnostics = SimpleNamespace(**values)
        records.append(
            SimpleNamespace(
                index=int(row["index"]),
                timesteps=int(row["timesteps"]),
                outcome=row["outcome"],
                success=row["success"] == "True",
                steps=int(row["steps"]),
                total_reward=float(row["total_reward"]),
                diagnostics=diagnostics,
            )
        )
    return tuple(records)


def campaign_metrics(campaign: Path) -> Path | None:
    """Find the newest run that belongs to this campaign."""
    latest = None
    latest_mtime = -1
    for path in campaign.parent.glob("*/metrics.csv"):
        try:
            mtime = path.stat().st_mtime_ns
            if mtime <= latest_mtime:
                continue
            manifest = yaml.safe_load(
                path.with_name("manifest.yaml").read_text(encoding="utf-8")
            )
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(manifest, dict) and manifest.get("campaign_id") == campaign.name:
            latest, latest_mtime = path, mtime
    return latest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="run directory or metrics.csv")
    parser.add_argument("--campaign", action="store_true", help="follow the latest run")
    parser.add_argument("--smoke-test", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    target = args.run.resolve()
    source = target if target.suffix == ".csv" else target / "metrics.csv"
    if not args.campaign and not source.is_file():
        parser.error(f"metrics file not found: {source}")

    root = tk.Tk()
    root.title("PPO training metrics")
    root.geometry("1050x760")
    status = tk.StringVar(value="Waiting for the first training run")
    ttk.Label(root, textvariable=status, padding=8).pack(fill=tk.X)
    view = TrainingMetricsView(root, show_reward_curves=False)
    history: tuple[SimpleNamespace, ...] = ()
    signature: tuple[Path, int, int] | None = None

    def refresh() -> None:
        nonlocal signature, history
        path = campaign_metrics(target) if args.campaign else source
        if path is not None:
            try:
                stat = path.stat()
                current = (path, stat.st_mtime_ns, stat.st_size)
                if current != signature:
                    history = read_history(path)
                    signature = current
                    status.set(
                        f"{path.parent.name}  ·  {len(history)} completed episodes"
                    )
            except (OSError, ValueError, KeyError):
                # Not a training metrics file (yet): keep what is shown.
                pass
        view.refresh(history)
        root.after(1000, refresh)

    refresh()
    if args.smoke_test is not None:
        root.after(int(args.smoke_test * 1000), root.destroy)
    root.mainloop()


if __name__ == "__main__":
    main()
