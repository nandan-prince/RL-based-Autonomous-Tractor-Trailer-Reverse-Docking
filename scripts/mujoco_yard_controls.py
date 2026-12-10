"""Select a door and a site-frame starting pose for the live campus."""

import argparse
import json
import subprocess
import sys
import tkinter as tk
from math import isfinite
from tkinter import ttk

from mujoco_noise_controls import install_raise_handler

# Quartz window coordinates and Tk geometry both use the primary display's
# top-left origin. AppKit screen frames use the primary display's bottom-left.
MAC_VIEWER_SCREEN = """
ObjC.import('AppKit');
ObjC.import('CoreGraphics');
function run(argv) {
    const screens = $.NSScreen.screens;
    if (!Number(screens.count)) return '';
    const primary = screens.objectAtIndex(0).frame;
    const top = primary.origin.y + primary.size.height;
    const windows = ObjC.deepUnwrap($.CGWindowListCopyWindowInfo(17, 0)) || [];
    const viewer = windows.find(w => Number(w.kCGWindowOwnerPID) === Number(argv[0])
        && Number(w.kCGWindowLayer) === 0 && w.kCGWindowBounds.Width >= 300);
    const pointer = $.NSEvent.mouseLocation;
    const x = viewer ? viewer.kCGWindowBounds.X + viewer.kCGWindowBounds.Width / 2
                     : pointer.x;
    const y = viewer ? viewer.kCGWindowBounds.Y + viewer.kCGWindowBounds.Height / 2
                     : top - pointer.y;
    for (let i = 0; i < Number(screens.count); i++) {
        const screen = screens.objectAtIndex(i);
        const frame = screen.frame;
        const left = frame.origin.x;
        const upper = top - frame.origin.y - frame.size.height;
        if (x < left || x >= left + frame.size.width ||
            y < upper || y >= upper + frame.size.height) continue;
        const usable = screen.visibleFrame;
        return JSON.stringify([usable.origin.x,
            top - usable.origin.y - usable.size.height,
            usable.size.width, usable.size.height]);
    }
    return '';
}
"""


def route_panel_position(bounds, width):
    left, top, screen_width, _ = bounds
    return round(left + max(0, screen_width - width - 28)), round(top + 48)


def place_route_panel(root, viewer_pid):
    root.update_idletasks()
    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                [
                    "/usr/bin/osascript",
                    "-l",
                    "JavaScript",
                    "-e",
                    MAC_VIEWER_SCREEN,
                    str(viewer_pid),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=2,
            )
            if result.stdout.strip():
                x, y = route_panel_position(
                    json.loads(result.stdout), root.winfo_reqwidth()
                )
                root.geometry(f"+{x}+{y}")
                return
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    x, y = root.winfo_pointerxy()
    root.geometry(f"+{x + 12}+{y + 12}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=json.loads)
    settings = parser.parse_args().state
    root = tk.Tk()
    root.title("Service Center Route Setup")
    root.withdraw()
    root.attributes("-topmost", True)
    frame = ttk.Frame(root, padding=16)
    frame.grid()
    door = tk.StringVar(value=f"{settings['door']:02d}")
    labels = (
        "Trailer tail site X (m)",
        "Trailer tail site Y (m)",
        "Trailer site yaw (deg)",
        "Hitch angle (deg)",
    )
    ttk.Label(frame, text="Free dock door").grid(row=0, column=0, sticky="w", pady=3)
    door_picker = ttk.Combobox(
        frame,
        state="readonly",
        textvariable=door,
        width=11,
        values=[f"{number:02d}" for number in settings["doors"]],
    )
    door_picker.grid(row=0, column=1, sticky="ew")
    live_pose = ttk.Label(frame)
    live_pose.grid(row=1, columnspan=2, sticky="w", pady=(8, 3))
    values = []
    displayed_pose = [f"{value:.3f}" for value in settings["pose"]]
    assigned_door = settings["door"]
    for row, (label, value) in enumerate(zip(labels, displayed_pose, strict=True), 2):
        variable = tk.StringVar(value=value)
        values.append(variable)
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(frame, textvariable=variable, width=15).grid(
            row=row, column=1, sticky="ew"
        )
    x_min, x_max, y_min, y_max = settings["bounds"]
    status = tk.StringVar(
        value=f"Site bounds: X {x_min:g} to {x_max:g} m, "
        f"Y {y_min:g} to {y_max:g} m. East facade is X = 0."
    )

    def update(message):
        nonlocal assigned_door, displayed_pose
        if "pose" in message:
            pose = [f"{value:.3f}" for value in message["pose"]]
            live_pose.configure(
                text=f"Live pose  X {pose[0]}  Y {pose[1]}  "
                f"Yaw {pose[2]}°  Hitch {pose[3]}°"
            )
            for variable, previous, current in zip(
                values, displayed_pose, pose, strict=True
            ):
                if variable.get() == previous:
                    variable.set(current)
            displayed_pose = pose
        if "door" in message:
            picked = int(door.get())
            if picked == assigned_door:
                door.set(f"{message['door']:02d}")
            assigned_door = message["door"]
        if "status" in message:
            status.set(message["status"])

    def apply(use_entered_pose=False):
        pose = None
        if use_entered_pose:
            try:
                pose = [float(variable.get()) for variable in values]
                if not all(isfinite(value) for value in pose):
                    raise ValueError
            except ValueError:
                status.set("Enter finite numbers in the four pose fields.")
                return
        print(json.dumps({"door": int(door.get()), "pose": pose}), flush=True)
        status.set("Sent to MuJoCo.")

    ttk.Button(frame, text="Select door and plan from live pose", command=apply).grid(
        row=6, columnspan=2, sticky="ew", pady=(12, 4)
    )
    ttk.Button(frame, text="Plan with entered pose", command=lambda: apply(True)).grid(
        row=7, columnspan=2, sticky="ew", pady=4
    )
    ttk.Label(frame, textvariable=status, wraplength=350).grid(
        row=8, columnspan=2, sticky="w"
    )
    root.bind("<Return>", lambda _event: apply())
    root.bind("<Escape>", lambda _event: root.destroy())
    update(settings)

    def place():
        place_route_panel(root, settings["viewer_pid"])

    install_raise_handler(root, update, before_show=place)
    place()
    root.deiconify()
    root.after_idle(door_picker.focus_force)
    root.mainloop()


if __name__ == "__main__":
    main()
