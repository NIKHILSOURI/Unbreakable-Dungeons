"""Quantisation and the sequence format.

v1 format (pilot, no objects):  [BOS] [z y x] x NW (PAD-filled) [SEP] [d_1 .. d_M]
Token ids: 0..D-1 coordinates, D = PAD, D+1 = SEP, D+2 .. D+2+NL-1 detail values, V = BOS (input only).
The v2 format with objects, entrance face and depth (73-token vocabulary, spec Section 6) extends this later."""
import numpy as np


class Quantizer:
    """Per-coefficient uniform quantiser; ranges are the 0.5 / 99.5 percentiles of TRAINING codes only."""

    def __init__(self, C_train, M, NL=16):
        self.M, self.NL = M, NL
        self.lo = np.percentile(C_train[:, :M], 0.5, 0).astype(np.float32)
        self.hi = np.percentile(C_train[:, :M], 99.5, 0).astype(np.float32)

    def q(self, C):
        return np.clip(np.round((C[:, :self.M] - self.lo) / (self.hi - self.lo) * (self.NL - 1)), 0, self.NL - 1).astype(np.int64)

    def dq(self, Q):
        return self.lo + np.asarray(Q, np.float32) / (self.NL - 1) * (self.hi - self.lo)

    def dq_t(self, Q):
        import torch
        lo = torch.as_tensor(self.lo, device=Q.device); hi = torch.as_tensor(self.hi, device=Q.device)
        return lo + Q.float() / (self.NL - 1) * (hi - lo)

    def state(self):
        return dict(M=self.M, NL=self.NL, lo=self.lo, hi=self.hi)

    @staticmethod
    def from_state(s):
        q = Quantizer.__new__(Quantizer); q.M, q.NL, q.lo, q.hi = s["M"], s["NL"], s["lo"], s["hi"]; return q


class SeqFormat:
    def __init__(self, D=32, NW=21, M=128, NL=16):
        self.D, self.NW, self.M, self.NL = D, NW, M, NL
        self.PAD, self.SEP, self.OFF = D, D + 1, D + 2
        self.V = self.OFF + NL                     # output vocabulary size
        self.BOS = self.V                          # input-only token
        self.route_len = 3 * NW
        self.L = self.route_len + 1 + M            # tokens after BOS

    def route_tokens(self, wps):
        w = list(wps)[:self.NW]; tok = [int(v) for p in w for v in p]
        return tok + [self.PAD] * (self.route_len - len(tok))

    def build(self, route_tok, Q):
        """route tokens (n, 3NW) and detail values (n, M) -> (n, 1+L) with BOS."""
        n = len(Q)
        return np.concatenate([np.full((n, 1), self.BOS), route_tok, np.full((n, 1), self.SEP), Q + self.OFF], 1).astype(np.int64)

    def parse(self, row):
        """Generated row (L tokens, no BOS) -> (waypoints, detail values)."""
        r = [int(v) for v in row]
        w = [tuple(r[3 * i:3 * i + 3]) for i in range(self.NW) if r[3 * i] != self.PAD]
        return w, np.array(r[self.route_len + 1:], np.int64) - self.OFF
