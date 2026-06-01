"""Heal every curriculum save-state to FULL HP.

The states were extracted mid-adventure from the Go-Explore archive, so most spawn
with badly DAMAGED parties (Forest mean ~0.48, Route 2 ~0.05). An agent that spawns
crippled faints on the first wild hit and white-outs BACKWARD to the last Center
(Viridian), losing all its forward progress — and the Forest has no Center to heal at.

A real player sets out from a Center at full HP, so we restore every party member's
current HP to its max (a full Center heal). Then the heal-then-fight loop is taught by
the HP they LOSE during a life (gym fights, combat), not by an unfair crippled spawn.

Backs up the originals to roms/curriculum_damaged_backup/ first. Idempotent.
"""
import glob
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pyboy import PyBoy
from environment import ram_map

ROM = "roms/Pokemon_Red.gb"
SRC = "roms/curriculum"
BACKUP = "roms/curriculum_damaged_backup"


def write_u16(pb, addr, value):
    pb.memory[addr] = (value >> 8) & 0xFF
    pb.memory[addr + 1] = value & 0xFF


def main():
    states = sorted(glob.glob(os.path.join(SRC, "*.state")))
    if not states:
        print("no states found in", SRC)
        return
    os.makedirs(BACKUP, exist_ok=True)
    pb = PyBoy(ROM, window="null")
    n_healed = 0
    for path in states:
        bak = os.path.join(BACKUP, os.path.basename(path))
        if not os.path.exists(bak):
            shutil.copy2(path, bak)              # one-time backup of the damaged original
        with open(path, "rb") as f:
            pb.load_state(f)
        pb.tick(1, True, False)
        before = ram_map.read_party_hp_fraction(pb)
        size = ram_map.read_party_size(pb)
        for i in range(size):
            mx = ram_map.read_u16(pb, ram_map.PARTY_MAX_HP[i])
            if 0 < mx <= 999:                    # sane max-HP only
                write_u16(pb, ram_map.PARTY_HP[i], mx)   # current HP <- max HP (full heal)
        after = ram_map.read_party_hp_fraction(pb)
        with open(path, "wb") as f:
            pb.save_state(f)
        n_healed += 1
        print(f"{os.path.basename(path):28s} {before:.2f} -> {after:.2f}")
    pb.stop(save=False)
    print(f"\nhealed {n_healed} states to full HP (backups in {BACKUP}/)")


if __name__ == "__main__":
    main()
