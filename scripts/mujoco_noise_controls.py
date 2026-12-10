"""Editable sensor-noise controls for the live MuJoCo viewer."""

import argparse
import json
import sys
from math import isfinite
from queue import SimpleQueue
from threading import Thread


def parse_deviation(value):
    try:
        deviation = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a numeric value") from error
    if not isfinite(deviation) or deviation < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return deviation


def install_raise_handler(root, on_message=None, *, before_show=None):
    commands = SimpleQueue()

    def read_commands():
        with open(sys.stdin.fileno(), "rb", buffering=0, closefd=False) as source:
            for line in source:
                commands.put(line.strip())

    def check_commands():
        while not commands.empty():
            message = commands.get_nowait()
            if message == b"show":
                if before_show is not None:
                    before_show()
                root.deiconify()
                root.lift()
                root.focus_force()
            elif on_message is not None:
                on_message(json.loads(message))
        root.after(50, check_commands)

    Thread(target=read_commands, daemon=True).start()
    root.after(50, check_commands)


def main():
    import tkinter as tk
    from tkinter import ttk

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("position", type=parse_deviation)
    parser.add_argument("angle", type=parse_deviation)
    parser.add_argument("--route-setup", action="store_true")
    args = parser.parse_args()

    root = tk.Tk()
    root.title("MuJoCo Sensor Noise")
    root.geometry("+32+72")
    root.attributes("-topmost", True)
    frame = ttk.Frame(root, padding=16)
    frame.grid(sticky="nsew")
    position = tk.StringVar(value=f"{args.position:.12g}")
    angle = tk.StringVar(value=f"{args.angle:.12g}")
    status = tk.StringVar(value="Edit either value, then apply it to the next run.")

    def send():
        try:
            values = parse_deviation(position.get()), parse_deviation(angle.get())
        except argparse.ArgumentTypeError as error:
            status.set(f"Enter two values. Each {error}.")
            return
        print(json.dumps(values), flush=True)
        status.set("Waiting for the viewer to confirm…")

    for row, (label, variable, step) in enumerate(
        (
            ("Position SD (m)", position, 0.05),
            ("Heading and hitch SD (degrees)", angle, 0.25),
        )
    ):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Spinbox(
            frame,
            textvariable=variable,
            from_=0,
            to=float("inf"),
            increment=step,
            width=10,
        ).grid(row=row, column=1, padx=(12, 0), sticky="ew")
    ttk.Button(frame, text="Apply to next run", command=send).grid(
        row=2, columnspan=2, sticky="ew", pady=(12, 4)
    )
    ttk.Label(frame, textvariable=status, wraplength=330).grid(
        row=3, columnspan=2, sticky="w"
    )
    if args.route_setup:
        ttk.Button(
            frame,
            text="Choose door and start pose",
            command=lambda: print(json.dumps({"open_route_setup": True}), flush=True),
        ).grid(row=4, columnspan=2, sticky="ew", pady=(10, 0))
    root.bind("<Return>", lambda _event: send())

    def confirm(message):
        status.set(message["status"])

    install_raise_handler(root, confirm)
    root.mainloop()


if __name__ == "__main__":
    main()
