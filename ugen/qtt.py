"""Quantics reshape and the shared tensor-train basis (TT-PCA, Wang, Aggarwal and Aeron 2019), fitted on the GPU.

Site i holds bit i (MSB first) of z, y and x: one 2x2x2 zoom step. The last site is the class (K)."""
import numpy as np
import torch
from .voxels import K, bits


def order(D):
    B = bits(D)
    o = [a * B + i for i in range(B) for a in range(3)] + [3 * B]
    return o, list(np.argsort(o))


def to_qtt(g):
    """(D,D,D) ints -> flat one-hot quantics vector (numpy float32), length D^3*K."""
    D = g.shape[0]; B = bits(D); o, _ = order(D)
    oh = np.eye(K, dtype=np.float32)[g]
    return oh.reshape([2] * (3 * B) + [K]).transpose(o).reshape(-1)


def to_qtt_t(G):
    """Batched GPU version: (n,D,D,D) int tensor -> (n, D^3*K) float32."""
    n, D = G.shape[0], G.shape[1]; B = bits(D); o, _ = order(D)
    oh = torch.nn.functional.one_hot(G.long(), K).float()
    return oh.reshape(n, *[2] * (3 * B), K).permute(0, *[i + 1 for i in o]).reshape(n, -1)


def from_logits_t(lg, D):
    """(n, D^3*K) logits in quantics order -> (n,D,D,D) int8 argmax grid."""
    B = bits(D); _, inv = order(D); n = lg.shape[0]
    x = lg.reshape(n, *[2] * (3 * B), K).permute(0, *[int(i) + 1 for i in inv]).reshape(n, D, D, D, K)
    return x.argmax(-1).to(torch.int8)


def qtt_index(D):
    """(D,D,D,K) array: row of the basis that holds cell (z,y,x), class k."""
    B = bits(D); _, inv = order(D)
    return np.arange(D ** 3 * K).reshape([2] * (3 * B) + [K]).transpose(inv).reshape(D, D, D, K)


class TTBasis:
    """Shared TT basis. cores[i] has shape (r_{i-1}, d_i, r_i); the last rank is the number of code columns."""

    def __init__(self, cores, D):
        self.cores = cores; self.D = D; self._L = None

    @staticmethod
    def fit(levels_iter, D, ranks, device="cuda", batch=500):
        """Streaming fit. levels_iter() yields (n,D,D,D) int8 numpy batches; one pass over the data per site.
        Gram matrices are accumulated in float64."""
        dims = [8] * bits(D) + [K]; cores = []
        for site, (d, rk) in enumerate(zip(dims, ranks)):
            r = 1 if site == 0 else cores[-1].shape[2]; G = None
            for Gb in levels_iter():
                X = to_qtt_t(torch.as_tensor(Gb, device=device))            # (n, NV)
                cur = X.T.reshape(-1)                                       # sites x n, row-major
                cur = cur.reshape(dims[0], -1)
                rr = 1
                for c in cores:                                            # project through the cores found so far
                    cur = cur.reshape(rr * c.shape[1], -1); cur = c.reshape(rr * c.shape[1], -1).T @ cur; rr = c.shape[2]
                cur = cur.reshape(r * d, -1)
                g = (cur @ cur.T).double()                                  # fp32 matmul (fast), fp64 accumulation
                G = g if G is None else G + g
                del X, cur
            w, U = torch.linalg.eigh(G)
            U = U.flip(1)[:, :min(rk, U.shape[0])].float().contiguous()
            cores.append(U.reshape(r, d, -1))
        return TTBasis(cores, D)

    @property
    def M(self):
        return self.cores[-1].shape[2]

    def numbers(self):
        return int(sum(c.numel() for c in self.cores))

    def L(self):
        """Dense (NV, M) basis with orthonormal columns (a cache for fast decoding at 32^3)."""
        if self._L is None:
            left = self.cores[0].reshape(self.cores[0].shape[1], -1)
            for c in self.cores[1:]:
                left = (left @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[2])
            self._L = left.contiguous()
        return self._L

    def encode(self, G, batch=500):
        """(n,D,D,D) numpy int -> (n,M) numpy float32 codes."""
        L = self.L(); out = []
        for i in range(0, len(G), batch):
            X = to_qtt_t(torch.as_tensor(np.asarray(G[i:i + batch]), device=L.device))
            out.append((X @ L).cpu().numpy())
        return np.concatenate(out)

    def decode_t(self, C, M=None):
        """(n,M') torch codes (M' <= M, missing columns are zero) -> (n,D,D,D) int8 torch grids."""
        L = self.L(); M = C.shape[1] if M is None else M
        return from_logits_t(C[:, :M].float() @ L[:, :M].T, self.D)

    def decode(self, C, batch=200):
        L = self.L(); out = []
        for i in range(0, len(C), batch):
            out.append(self.decode_t(torch.as_tensor(np.asarray(C[i:i + batch]), device=L.device, dtype=torch.float32)).cpu().numpy())
        return np.concatenate(out)

    def save(self, path):
        torch.save({"cores": [c.cpu() for c in self.cores], "D": self.D}, path)

    @staticmethod
    def load(path, device="cuda"):
        d = torch.load(path); return TTBasis([c.to(device) for c in d["cores"]], d["D"])


class PCABasis:
    """Dense uncentred PCA basis (same family as TT-PCA, no structure). Same interface as TTBasis."""

    def __init__(self, L, D):
        self._L = L; self.D = D

    @staticmethod
    def fit(G, D, m, device="cuda"):
        X = to_qtt_t(torch.as_tensor(np.asarray(G), device=device))
        w, U = torch.linalg.eigh((X @ X.T).double()); w, U = w.flip(0)[:m], U.flip(1)[:, :m]
        L = ((X.T.double() @ U) / w.clamp_min(1e-12).sqrt()).float().contiguous()
        return PCABasis(L, D)

    @property
    def M(self):
        return self._L.shape[1]

    def numbers(self):
        return int(self._L.numel())

    def L(self):
        return self._L

    encode = TTBasis.encode; decode_t = TTBasis.decode_t; decode = TTBasis.decode


def tt_encode(cores, X):
    """(n, NV) quantics one-hot -> (n, M) codes, contracting site by site (no dense basis; for large D)."""
    n = X.shape[0]; cur = X.reshape(n, 1, -1); 
    for c in cores:
        r, d, r2 = c.shape
        cur = cur.reshape(n, r * d, -1)                                  # (n, r*d, rest)
        cur = torch.einsum("nar,ab->nbr", cur, c.reshape(r * d, r2))     # (n, r2, rest)
    return cur.reshape(n, -1)


def tt_decode_logits(cores, C):
    """(n, M) codes -> (n, NV) logits in quantics order (no dense basis)."""
    n = C.shape[0]; cur = C.reshape(n, -1, 1)                            # (n, r_last, rest=1)
    for c in reversed(cores):
        r, d, r2 = c.shape
        cur = torch.einsum("nbr,ab->nar", cur, c.reshape(r * d, r2))     # (n, r*d, rest)
        cur = cur.reshape(n, r, -1)
    return cur.reshape(n, -1)
