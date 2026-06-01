"""Game Boy RAM addresses for Pokemon Red, plus derived-value helpers.

Reading RAM directly is far more reliable than inferring state from pixels.
Addresses verified against the pokered disassembly (github.com/pret/pokered).

All helpers take a PyBoy 2.x instance and read via `pyboy.memory[addr]`.
"""

# ---------------------------------------------------------------------------
# Player position
# ---------------------------------------------------------------------------
PLAYER_X = 0xD362
PLAYER_Y = 0xD361
MAP_ID   = 0xD35E          # which map/area the player is on

# ---------------------------------------------------------------------------
# Battle state
# ---------------------------------------------------------------------------
IN_BATTLE    = 0xD057      # 0 = not in battle, 1 = wild, 2 = trainer
ENEMY_HP     = 0xCFE6      # enemy current HP (2 bytes, big-endian). NOTE: the spec
                           # said 0xCFE7 — that's WRONG (off by one) and reads garbage;
                           # 0xCFE6 verified against ENEMY_MAX_HP via diagnose_combat.py.
ENEMY_MAX_HP = 0xCFF4      # enemy max HP (2 bytes, big-endian)
ENEMY_LEVEL  = 0xCFF3      # enemy current level (1 byte), sits right before MAX_HP

# ---------------------------------------------------------------------------
# Party (up to 6 Pokemon). HP/MaxHP are 2 bytes each, big-endian.
# ---------------------------------------------------------------------------
PARTY_SIZE = 0xD163
PARTY_HP = [0xD16C, 0xD198, 0xD1C4, 0xD1F0, 0xD21C, 0xD248]
PARTY_MAX_HP = [0xD18D, 0xD1B9, 0xD1E5, 0xD211, 0xD23D, 0xD269]
PARTY_LEVEL = [0xD18C, 0xD1B8, 0xD1E4, 0xD210, 0xD23C, 0xD268]

# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------
BADGES        = 0xD356     # bitmask: bit 0 = Boulder Badge ... bit 7 = Earth
POKEDEX_OWNED = 0xD2F7     # 19-byte bitmask, one bit per Pokemon (#1..#151)
MONEY         = [0xD347, 0xD348, 0xD349]  # 3 bytes, BCD encoded

# Bag inventory: count at 0xD31D, then (item_id, qty) pairs from 0xD31E, 0xFF-term.
BAG_COUNT     = 0xD31D
BAG_ITEMS     = 0xD31E
OAKS_PARCEL_ID = 0x46      # the item id for Oak's Parcel (verified: empty bag at start)
POKE_BALL_ID  = 0x04       # Poke Ball item id (Gen 1: Master=1,Ultra=2,Great=3,Poke=4)

# Quest map ids (for the parcel curriculum).
VIRIDIAN_MART = 42         # where you pick up Oak's Parcel (was mislabeled 41 = Pokecenter)
OAKS_LAB      = 40         # where you deliver it

# Dead-end maps: high discovery-rank but NO forward progress for the early game, so the
# depth-weighting must NOT treat them as a frontier. Route 22 is the westward road to the
# Pokemon League — gated shut until all 8 badges, so pre-Brock it's a pure distraction sink.
DEAD_END_MAPS = {33}       # ROUTE_22

# Fixed GEOGRAPHIC depth along the Pallet->Brock(->beyond) path. Used for the forward-gate
# and anti-backtrack seeding instead of discovery-rank, because with FIXED deep spawns the
# discovery order is scrambled (an env spawned at the North Gate "discovers" the Forest by
# walking BACK, so ever_maps would wrongly rank the Forest as deeper -> let it farm the
# +250 Forest-clear by bouncing). This fixed map is always geographically correct. Maps not
# listed are off-path (treated as not-forward, so no exploration reward there).
PATH_DEPTH = {
    0: 0,    # Pallet Town
    12: 1,   # Route 1
    1: 2,    # Viridian City
    13: 3,   # Route 2
    50: 4,   # Forest South Gate
    51: 5,   # Viridian Forest
    47: 6,   # Forest North Gate
    2: 7,    # Pewter City
    58: 7,   # Pewter Pokecenter (side-stop at Pewter's depth)
    54: 8,   # Pewter Gym (Brock)
    14: 9,   # Route 3
    59: 10, 60: 11, 61: 12,   # Mt. Moon
    3: 13,   # Cerulean City
}

# The ACTUAL overworld progress path (Pallet -> Brock and a little beyond). ONLY these count
# as a real frontier for Go-Explore branching/eviction; everything else (shops, houses,
# Pokecenters, gyms-except-Brock, gated dead-ends) is rank 0 so envs spawn ON THE ROAD toward
# the goal, never parked inside a building. Raw discovery-rank can't tell these apart — a
# whitelist can. Extend this as the agent earns badges and the frontier moves on.
FRONTIER_MAPS = {
    0,           # Pallet Town
    12,          # Route 1
    1,           # Viridian City
    13,          # Route 2 (Forest approach + north leg to Pewter)
    50,          # Viridian Forest South Gate
    51,          # Viridian Forest
    47,          # Viridian Forest North Gate
    2,           # Pewter City
    54,          # Pewter Gym (Brock — the goal)
    14,          # Route 3 (beyond Pewter)
    59, 60, 61,  # Mt. Moon
    3,           # Cerulean City
    15,          # Route 4
}

# ---------------------------------------------------------------------------
# Event flags (story progression)
# ---------------------------------------------------------------------------
GOT_STARTER  = 0xD74B
BEAT_BROCK   = 0xD755
BEAT_MISTY   = 0xD75E
SS_ANNE_LEFT = 0xD803

# The game's event-flag bit-array (story progress). Each set bit = an event done
# (got parcel, delivered parcel, got pokedex, each badge, HMs, key items, ...).
# Counting set bits here = total story progress, the signal that opens gates.
EVENT_FLAGS_START = 0xD747
EVENT_FLAGS_END   = 0xD886   # exclusive; ~319 bytes covering Kanto's event flags


# ---------------------------------------------------------------------------
# Low-level reads
# ---------------------------------------------------------------------------
def read_u16(pyboy, addr):
    """Read a 2-byte big-endian value (Game Boy stores HP this way)."""
    return (pyboy.memory[addr] << 8) | pyboy.memory[addr + 1]


# ---------------------------------------------------------------------------
# Derived values
# ---------------------------------------------------------------------------
def read_badges(pyboy):
    """Number of badges earned (popcount of the badge bitmask)."""
    return bin(pyboy.memory[BADGES]).count("1")


def read_party_size(pyboy):
    # Clamp defensively — uninitialized RAM can read garbage before a party exists.
    return min(pyboy.memory[PARTY_SIZE], 6)


def read_lead_level(pyboy):
    """Level of party slot 0 — the STARTER/lead (Charmander in our save). Used to reward
    training the starter specifically, instead of letting it fall behind caught Pokemon."""
    if read_party_size(pyboy) < 1:
        return 0
    return pyboy.memory[PARTY_LEVEL[0]]


def read_party_hp_fraction(pyboy):
    """Total current HP / total max HP across the party, in [0, 1]."""
    total_hp = total_max = 0
    size = read_party_size(pyboy)
    for i in range(size):
        total_hp += read_u16(pyboy, PARTY_HP[i])
        total_max += read_u16(pyboy, PARTY_MAX_HP[i])
    return total_hp / max(total_max, 1)


def read_party_levels_sum(pyboy):
    """Sum of party Pokemon levels — a smooth proxy for training progress."""
    size = read_party_size(pyboy)
    return sum(pyboy.memory[PARTY_LEVEL[i]] for i in range(size))


def read_pokedex_count(pyboy):
    """How many distinct species the player owns (popcount over 19 bytes)."""
    count = 0
    for addr in range(POKEDEX_OWNED, POKEDEX_OWNED + 19):
        count += bin(pyboy.memory[addr]).count("1")
    return count


def read_money(pyboy):
    """Decode the 3-byte BCD money value into an int."""
    total = 0
    for b in MONEY:
        byte = pyboy.memory[b]
        total = total * 100 + (byte >> 4) * 10 + (byte & 0x0F)
    return total


def read_in_battle(pyboy):
    return pyboy.memory[IN_BATTLE]


def read_event_flags(pyboy):
    """The raw event-flag bytes as a list (one per address in the region)."""
    return [pyboy.memory[a] for a in range(EVENT_FLAGS_START, EVENT_FLAGS_END)]


def read_event_flag_count(pyboy):
    """Total number of set event-flag bits = a story-progress score."""
    return sum(bin(b).count("1") for b in read_event_flags(pyboy))


def read_has_item(pyboy, item_id):
    """True if item_id is somewhere in the bag (scans the (id, qty) pairs)."""
    count = pyboy.memory[BAG_COUNT]
    if count > 20:                      # garbage guard
        return False
    for i in range(count):
        if pyboy.memory[BAG_ITEMS + i * 2] == item_id:
            return True
    return False


def read_item_count(pyboy, item_id):
    """Quantity of item_id in the bag (0 if absent). Used to detect ball throws."""
    count = pyboy.memory[BAG_COUNT]
    if count > 20:
        return 0
    for i in range(count):
        if pyboy.memory[BAG_ITEMS + i * 2] == item_id:
            return pyboy.memory[BAG_ITEMS + i * 2 + 1]
    return 0


def read_position(pyboy):
    """(map_id, x, y) — the key for tracking visited tiles."""
    return (pyboy.memory[MAP_ID], pyboy.memory[PLAYER_X], pyboy.memory[PLAYER_Y])


# ---------------------------------------------------------------------------
# Human-readable map names (from the pokered disassembly). Early/critical path.
# ---------------------------------------------------------------------------
MAP_NAMES = {
    0: "Pallet Town", 1: "Viridian City", 2: "Pewter City", 3: "Cerulean City",
    4: "Lavender Town", 5: "Vermilion City", 6: "Celadon City", 7: "Fuchsia City",
    8: "Cinnabar Island", 9: "Indigo Plateau", 10: "Saffron City",
    12: "Route 1", 13: "Route 2", 14: "Route 3", 15: "Route 4", 16: "Route 5",
    17: "Route 6", 18: "Route 7", 19: "Route 8", 20: "Route 9", 21: "Route 10",
    22: "Route 11", 23: "Route 12", 24: "Route 13", 25: "Route 14", 26: "Route 15",
    27: "Route 16", 28: "Route 17", 29: "Route 18", 30: "Route 19", 31: "Route 20",
    32: "Route 21", 33: "Route 22", 34: "Route 23", 35: "Route 24", 36: "Route 25",
    37: "Red's House 1F", 38: "Red's House 2F", 39: "Blue's House",
    40: "Oak's Lab", 41: "Viridian Pokecenter", 42: "Viridian Mart",
    43: "Viridian School", 44: "Viridian House", 45: "Viridian Gym",
    46: "Diglett's Cave (Rt2)", 47: "Forest North Gate", 48: "Route 2 Trade House",
    49: "Route 2 Gate", 50: "Forest South Gate",
    51: "Viridian Forest", 52: "Museum 1F", 53: "Museum 2F", 54: "Pewter Gym",
    55: "Pewter House", 56: "Pewter Mart", 57: "Pewter House 2", 58: "Pewter Pokecenter",
    59: "Mt. Moon 1F", 60: "Mt. Moon B1F", 61: "Mt. Moon B2F",
}


def map_name(mid):
    return MAP_NAMES.get(int(mid), f"Map {int(mid)}")
