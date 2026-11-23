"""v2 sequence format (spec Section 6): 73-token vocabulary, route + objects + detail, entrance face and depth.

[BOS] [FACE] [DEPTH] [z y x]*NW (PAD-filled) [KEY1 z y x][DOOR1 z y x][KEY2 z y x][DOOR2 z y x]
[CHEST z y x]*3 [FIRE|POISON z y x SZ]*4 [SEP] [d_1..d_M] [EOS]
An absent object slot is all NONE. Pairs are consistent: DOOR_i present iff KEY_i present; KEY2 only if KEY1."""
import numpy as np
import torch

PAD, SEP, BOS, EOS, NONE = 32, 33, 34, 35, 36
DET0 = 37                                     # detail values 37..52
KEY1, DOOR1, KEY2, DOOR2, CHEST, FIRE, POISON = range(53, 60)
SZ = {2: 60, 4: 61, 6: 62, 8: 63}; SZ_INV = {v: k for k, v in SZ.items()}
FACE = {None: 64, "-x": 65, "+x": 66, "-y": 67, "+y": 68}; FACE_INV = {v: k for k, v in FACE.items()}
DEPTH0 = 69
V = 73


class SeqV2:
    def __init__(self, NW=21, M=128, NL=16):
        self.NW, self.M, self.NL = NW, M, NL
        kinds = ["face", "depth"] + [("route", i) for i in range(3 * NW)]
        for slot, typ in enumerate((KEY1, DOOR1, KEY2, DOOR2)):
            kinds += [("otype", slot, (typ,))] + [("ocoord", slot)] * 3
        for c in range(3):
            kinds += [("otype", 4 + c, (CHEST,))] + [("ocoord", 4 + c)] * 3
        for h in range(4):
            kinds += [("otype", 7 + h, (FIRE, POISON))] + [("ocoord", 7 + h)] * 3 + [("osize", 7 + h)]
        kinds += ["sep"] + [("detail", j) for j in range(M)] + ["eos"]
        self.kinds = kinds; self.L = len(kinds); self.V = V; self.BOS = BOS
        self.route_start = 2; self.route_len = 3 * NW
        self.obj_start = 2 + 3 * NW; self.sep_pos = kinds.index("sep"); self.det_start = self.sep_pos + 1
        self.PAD, self.SEP, self.OFF = PAD, SEP, DET0
        # static allowed table (L, V)
        A = np.zeros((self.L, V), bool)
        for i, k in enumerate(kinds):
            if k == "face": A[i, 64:69] = True
            elif k == "depth": A[i, 69:73] = True
            elif k == "sep": A[i, SEP] = True
            elif k == "eos": A[i, EOS] = True
            elif k[0] == "route":
                A[i, :32] = True; j = k[1]
                if j >= 6: A[i, PAD] = True                  # padding may follow 2+ waypoints; it starts on a triple (dynamic rule)
            elif k[0] == "otype": A[i, list(k[2])] = True; A[i, NONE] = True
            elif k[0] == "ocoord": A[i, :32] = True; A[i, NONE] = True
            elif k[0] == "osize": A[i, 60:64] = True; A[i, NONE] = True
            elif k[0] == "detail": A[i, DET0:DET0 + NL] = True
        self.allowed = A

    # ---------------- build ----------------
    def build(self, wps, obj_table, Q, face=None, depth=0):
        """wps: list of (z,y,x); obj_table: (11,6) rows (present,z,y,x,size,type); Q: (M,) ints. -> list of L ints (no BOS)."""
        s = [FACE[face], DEPTH0 + depth]
        r = [int(v) for p in list(wps)[:self.NW] for v in p]; s += r + [PAD] * (3 * self.NW - len(r))
        for slot, typ in enumerate((KEY1, DOOR1, KEY2, DOOR2)):
            o = obj_table[slot]; s += [typ, int(o[1]), int(o[2]), int(o[3])] if o[0] == 1 else [NONE] * 4
        for c in range(3):
            o = obj_table[4 + c]; s += [CHEST, int(o[1]), int(o[2]), int(o[3])] if o[0] == 1 else [NONE] * 4
        for h in range(4):
            o = obj_table[7 + h]
            s += [FIRE if o[5] == 0 else POISON, int(o[1]), int(o[2]), int(o[3]), SZ[int(o[4])]] if o[0] == 1 else [NONE] * 5
        s += [SEP] + [DET0 + int(q) for q in Q[:self.M]] + [EOS]
        assert len(s) == self.L; return s

    # ---------------- parse ----------------
    def parse(self, row):
        r = [int(v) for v in row]; out = dict(face=FACE_INV.get(r[0]), depth=r[1] - DEPTH0)
        R = r[2:2 + 3 * self.NW]; out["wps"] = [tuple(R[3 * i:3 * i + 3]) for i in range(self.NW) if R[3 * i] != PAD]
        p = self.obj_start; T = np.full((11, 6), -1, np.int16); T[:, 0] = 0
        for slot in range(4):
            if r[p] != NONE: T[slot] = (1, r[p + 1], r[p + 2], r[p + 3], -1, -1)
            p += 4
        for c in range(3):
            if r[p] != NONE: T[4 + c] = (1, r[p + 1], r[p + 2], r[p + 3], -1, -1)
            p += 4
        for h in range(4):
            if r[p] != NONE: T[7 + h] = (1, r[p + 1], r[p + 2], r[p + 3], SZ_INV[r[p + 4]], 0 if r[p] == FIRE else 1)
            p += 5
        out["obj"] = T; out["Q"] = np.array(r[self.det_start:self.det_start + self.M]) - DET0
        return out

    # ---------------- dynamic masks during sampling ----------------
    def step_mask(self, i, state, nxt=None):
        """Return a (n,V) bool mask of extra forbidden tokens at position i given per-sequence state tensors,
        or update state with the sampled token nxt (if given)."""
        k = self.kinds[i]
        if nxt is not None:
            if isinstance(k, tuple) and k[0] == "route": state["padded"] |= nxt == PAD
            if isinstance(k, tuple) and k[0] == "otype":
                slot = k[1]; state["absent"] = nxt == NONE
                if slot < 4: state["pair_present"][:, slot] = nxt != NONE
            return None
        n = state["padded"].shape[0]; dev = state["padded"].device; F = torch.zeros(n, V, dtype=torch.bool, device=dev)
        if isinstance(k, tuple) and k[0] == "route":
            F[state["padded"], :32] = True                      # once padded, only PAD
            if k[1] % 3 != 0: F[~state["padded"], PAD] = True    # padding can only start at the first value of a triple
        elif isinstance(k, tuple) and k[0] == "otype":
            slot = k[1]; pp = state["pair_present"]
            if slot == 1 or slot == 3:                          # door i present iff key i present
                F[pp[:, slot - 1], NONE] = True; F[~pp[:, slot - 1], :NONE] = True; F[~pp[:, slot - 1], NONE + 1:] = True
            if slot == 2:                                       # KEY2 only after a KEY1/DOOR1 pair
                F[~pp[:, 0], :NONE] = True; F[~pp[:, 0], NONE + 1:] = True
        elif isinstance(k, tuple) and k[0] in ("ocoord", "osize"):
            ab = state["absent"]; F[ab, :NONE] = True; F[ab, NONE + 1:] = True; F[~ab, NONE] = True
        return F

    def new_state(self, n, dev):
        return dict(padded=torch.zeros(n, dtype=torch.bool, device=dev), absent=torch.zeros(n, dtype=torch.bool, device=dev),
                    pair_present=torch.zeros(n, 4, dtype=torch.bool, device=dev))
