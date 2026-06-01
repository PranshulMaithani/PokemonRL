"""Create the training start save-state.

Opens Pokemon Red in a real window so YOU can play through the intro:
choose a starter (or not), name your character, and walk to wherever you want
every training episode to begin. When you reach that point, CLOSE THE WINDOW
and the script saves the state to roms/start_state.state.

Run it interactively from the Claude Code prompt:
    ! python scripts/make_start_state.py

Keyboard controls (PyBoy defaults):
    Arrow keys = D-pad   |   A = button A   |   S = button B
    Enter = Start        |   Backspace = Select
    (Hold space to fast-forward.)
"""
import os
import sys
from pyboy import PyBoy

# Resolve paths relative to the repo root (this file's parent's parent), so the
# script works no matter what directory you launch it from.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROM = os.path.join(REPO, "roms", "Pokemon_Red.gb")
# Optional output path: `python scripts/make_start_state.py roms/start_state_charmander.state`
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "roms", "start_state.state")


def main():
    if not os.path.exists(ROM):
        raise FileNotFoundError(f"ROM not found at {ROM}")

    pyboy = PyBoy(ROM, window="SDL2")
    # Run at real Game Boy speed (1x) so a HUMAN can actually play. Without this,
    # PyBoy runs flat-out and the window appears frozen ("Not Responding").
    pyboy.set_emulation_speed(1)
    print("Play through the intro. CLOSE THE WINDOW when you're at the start point.")

    # tick() returns False once the window is closed.
    while pyboy.tick():
        pass

    with open(OUT, "wb") as f:
        pyboy.save_state(f)
    print(f"Saved start state -> {OUT}")
    pyboy.stop(save=False)


if __name__ == "__main__":
    main()
