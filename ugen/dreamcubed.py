"""E17 Dream-Cubed (real human-built Minecraft maps) -> our voxel format (AIR / SOLID / STAIR, z up).

Raw data: data/dreamcubed_raw/human_map_chunks/<map>/*.npz (CC BY-NC 4.0; the map creator forbids redistribution and
reconstruction of the maps, so nothing derived from these files goes into git or a public page). Each file holds
`voxels` (n, 32, 32, 32) uint16 block ids (names in data/dreamcubed_raw/block_types_updated.json, from the Dream-Cubed
GitHub assets) with the vertical axis second, and `labels` (n, 3) chunk origins. Only `voxels` is read, with
allow_pickle=False (the other arrays are pickled objects and are never unpickled).

Block classes: names with STAIRS -> STAIR; blocks a player walks through (plants, torches, signs, rails, carpets,
doors, gates, ladders, small decorations) -> AIR; everything else, including water and lava, -> SOLID (liquids become
floors, so the movement rules of the guarantee stay unchanged). A level is a chunk with a walkable route of at least 20
steps between two cells of its largest reachable region; keys, doors, chests and hazards are placed by
generator_v2.place_objects, exactly as for caves and towers."""
import glob, json, os
import numpy as np
from .voxels import AIR, SOLID, STAIR
from .objects import Objects, World, reachable
from .generator_v2 import place_objects
from .generator_env import NW
from .route import waypoints

MAPS = ["ancient_empire", "kingdom_of_sarano", "marethea", "osirion", "sora_kingdom", "the_5_bridges"]
RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dreamcubed_raw")

PASS_EXACT = {"AIR", "CAVE_AIR", "VOID_AIR", "LIGHT", "STRUCTURE_VOID", "GRASS", "SHORT_GRASS", "TALLGRASS", "FERN",
              "BUSH", "DEADBUSH", "DEAD_BUSH", "SNOW", "SNOW_LAYER", "FIRE", "SOUL_FIRE", "WEB", "COBWEB", "REEDS",
              "SUGAR_CANE", "WHEAT", "CARROTS", "POTATOES", "BEETROOTS", "COCOA", "NETHER_WART", "WATERLILY", "LILY_PAD",
              "PORTAL", "END_PORTAL", "END_GATEWAY", "NETHER_PORTAL", "LADDER", "VINE", "LEVER", "REDSTONE_WIRE",
              "TRIPWIRE", "TRIPWIRE_HOOK", "END_ROD", "FLOWER_POT", "SEA_PICKLE", "GLOW_LICHEN", "SCULK_VEIN",
              "FROGSPAWN", "POINTED_DRIPSTONE", "SPORE_BLOSSOM", "MANGROVE_PROPAGULE", "PINK_PETALS", "LEAF_LITTER",
              "WILDFLOWERS", "RESIN_CLUMP", "PALE_HANGING_MOSS", "HANGING_ROOTS", "SWEET_BERRY_BUSH", "KELP",
              "KELP_PLANT", "SEAGRASS", "TALL_SEAGRASS", "SKULL", "RED_FLOWER", "YELLOW_FLOWER", "DOUBLE_PLANT",
              "SAPLING", "UNPOWERED_REPEATER", "POWERED_REPEATER", "UNPOWERED_COMPARATOR", "POWERED_COMPARATOR",
              "COMPARATOR", "REPEATER", "CHAIN", "IRON_CHAIN", "TRAPDOOR", "IRON_TRAPDOOR"}
PASS_SUB = ("TORCH", "BUTTON", "PRESSURE_PLATE", "SIGN", "BANNER", "RAIL", "CARPET", "TULIP", "ORCHID", "POPPY",
            "DANDELION", "ALLIUM", "BLUET", "DAISY", "CORNFLOWER", "LILY_OF_THE_VALLEY", "WITHER_ROSE", "ROSE_BUSH",
            "PEONY", "LILAC", "SUNFLOWER", "SAPLING", "TALL_GRASS", "DRY_GRASS", "LARGE_FERN", "_VINES", "DOOR",
            "FENCE_GATE", "_HEAD", "WALL_SKULL", "_SKULL", "POTTED_", "LANTERN", "_ROOTS", "SPROUTS", "FUNGUS",
            "_BUD", "DRIPLEAF", "TORCHFLOWER", "EYEBLOSSOM", "PITCHER", "CORAL_FAN", "_COPPER_CHAIN")


def block_class(name):
    if "STAIRS" in name or name.startswith("STAIR_"): return STAIR
    if name in PASS_EXACT or any(s in name for s in PASS_SUB): return AIR
    if name.endswith("_CANDLE") or name == "CANDLE" or name.endswith("_STEM") and ("MELON" in name or "PUMPKIN" in name): return AIR
    if name.endswith("_CORAL") or name.endswith("_MUSHROOM"): return AIR      # coral plants, small mushrooms (not *_BLOCK)
    return SOLID


def lut():
    names = {int(k): v for k, v in json.load(open(os.path.join(RAW, "block_types_updated.json"))).items()}
    t = np.full(max(names) + 1, SOLID, np.int8)
    for k, v in names.items(): t[k] = block_class(v)
    return t


def map_files(m):
    return sorted(glob.glob(os.path.join(RAW, "human_map_chunks", m, "*.npz")))


def load_chunks(m, n, seed, table=None):
    """n random chunks of map m, converted to (z up, y, x) int8 grids."""
    table = lut() if table is None else table; rng = np.random.default_rng(seed); fs = map_files(m)
    sizes = []
    for f in fs:
        with np.load(f, allow_pickle=False) as d: sizes.append(d["voxels"].shape[0])
    pick = np.sort(rng.choice(sum(sizes), min(n, sum(sizes)), replace=False)); off = np.cumsum([0] + sizes); out = []
    for i, f in enumerate(fs):
        idx = pick[(pick >= off[i]) & (pick < off[i + 1])] - off[i]
        if len(idx) == 0: continue
        with np.load(f, allow_pickle=False) as d: v = d["voxels"][idx]
        out.append(table[np.minimum(v, len(table) - 1)].transpose(0, 2, 1, 3))   # (n, X, Y, Z) -> (n, Y=up, X, Z)
    g = np.concatenate(out); g[:, 0] = SOLID                                     # a closed floor under the chunk
    return g, pick


def make_level(g, rng, tries=4, D=32):
    """Largest reachable region from a random walkable cell; start there, goal far away; objects as for E16."""
    w = World(g); cells = [(int(z), int(y), int(x)) for z, y, x in zip(*np.nonzero(g == AIR)) if w.walkable((int(z), int(y), int(x)), 0)]
    if len(cells) < 60: return None
    for _ in range(tries):
        s = cells[int(rng.integers(len(cells)))]; R = sorted(reachable(g, Objects(), s))
        if len(R) < 60: continue
        P = np.array(R); far = [R[i] for i in np.nonzero(np.abs(P - np.array(s)).sum(1) >= 16)[0]]
        if not far: continue
        lv = place_objects(rng, g.copy(), [s], far, R, len(set(c[0] for c in R)), D)
        if lv is None: continue
        sp = set(lv["obj"].keys) | set(lv["obj"].doors); wp = set(waypoints(lv["walk"]))
        if sum(1 for c in lv["walk"] if tuple(c) in wp or tuple(c) in sp) <= NW: return lv
    return None


def sample_map(m, n_try, seed):
    g, pick = load_chunks(m, n_try, seed); rng = np.random.default_rng(seed + 1); out = []
    for i in range(len(g)):
        lv = make_level(g[i], rng)
        if lv is not None: lv["src"] = int(pick[i]); out.append(lv)
    return out
