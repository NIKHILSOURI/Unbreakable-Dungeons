"""Whole-sequence CUDA-graph sampler for the v2 format.

All L decoding steps (transformer step, format masks, sampling, state update) are recorded once into a single
CUDA graph and replayed with one launch, so there is no Python or kernel-launch overhead between tokens.
- Sampling is Gumbel-max: argmax(logits/T + mask + G) with G ~ Gumbel(0,1), which draws exactly from softmax(logits/T)
  restricted to the allowed tokens. The noise is drawn before the replay into a static buffer.
- The format's dynamic rules (route padding, key/door pairs, absent objects) are rewritten as pure tensor ops
  (`dyn_mask`), tested against SeqV2.step_mask in tests/test_fullgraph.py.
- share_route: every row takes row 0's route and object tokens, then its own detail (best-of-n in one pass).
- prefix: the first P tokens are forced (P is fixed per graph).
`sample_eager` runs exactly the same ops without the graph (reference for tests)."""
import torch
import torch.nn.functional as F
from .tokens_v2 import PAD, NONE, V


def dyn_mask(fmt, i, st, n, dev):
    """(n,V) bool: extra forbidden tokens at position i (same rule as SeqV2.step_mask, without data-dependent indexing)."""
    k = fmt.kinds[i]; ar = torch.arange(V, device=dev); isnone = (ar == NONE)[None]
    if isinstance(k, tuple) and k[0] == "route":
        pd = st["padded"][:, None]; m = pd & (ar < 32)[None]
        return m | (~pd & (ar == PAD)[None]) if k[1] % 3 != 0 else m
    if isinstance(k, tuple) and k[0] == "otype":
        slot = k[1]
        if slot in (1, 3):
            p = st["pp"][:, slot - 1][:, None]; return (p & isnone) | (~p & ~isnone)
        if slot == 2:
            p = st["pp"][:, 0][:, None]; return ~p & ~isnone
        return None
    if isinstance(k, tuple) and k[0] in ("ocoord", "osize"):
        a = st["absent"][:, None]; return (a & ~isnone) | (~a & isnone)
    return None


def dyn_update(fmt, i, st, nxt):
    k = fmt.kinds[i]
    if isinstance(k, tuple) and k[0] == "route": st["padded"] |= nxt == PAD
    if isinstance(k, tuple) and k[0] == "otype":
        st["absent"].copy_(nxt == NONE)
        if k[1] < 4: st["pp"][:, k[1]].copy_(nxt != NONE)


class FullGraphSampler:
    def __init__(self, model, fmt, n, attn="manual"):
        self.m, self.fmt, self.n, self.attn = model.eval(), fmt, n, attn
        dev = next(model.parameters()).device; self.dev = dev; L = fmt.L
        nb = len(model.blocks); d = model.tok.embedding_dim; H = model.blocks[0].h; dh = d // H
        self.d, self.H, self.dh, self.L = d, H, dh, L; self.scale = dh ** -0.5
        self.kc = torch.zeros(nb, n, H, L, dh, device=dev); self.vc = torch.zeros_like(self.kc)
        self.tok = torch.zeros(n, 1, dtype=torch.long, device=dev)
        self.out = torch.zeros(n, L, dtype=torch.long, device=dev)
        self.prefix = torch.zeros(n, L, dtype=torch.long, device=dev)
        self.gum = torch.zeros(n, L, V, device=dev)
        self.st = dict(padded=torch.zeros(n, dtype=torch.bool, device=dev), absent=torch.zeros(n, dtype=torch.bool, device=dev),
                       pp=torch.zeros(n, 4, dtype=torch.bool, device=dev))
        neg = torch.finfo(torch.float32).min; self.neg = neg
        self.static = torch.where(torch.as_tensor(fmt.allowed, device=dev), 0.0, neg)
        self.ds = fmt.det_start; self.graphs = {}

    def _run(self, T, detail_T, P, share, stop=None):
        """The whole sequence as a fixed list of GPU ops (captured into the graph). stop: only the first `stop` tokens are
        generated (the rest of `out` is set to 0); the tensor-train detail is ordered coarse to fine, so this is a shorter level code."""
        m, fmt, n, d, H, dh = self.m, self.fmt, self.n, self.d, self.H, self.dh
        self.tok.fill_(fmt.BOS)
        for s in self.st.values(): s.zero_()
        stop = self.L if stop is None else stop
        if stop < self.L: self.out[:, stop:].zero_()
        for i in range(stop):
            h = m.tok(self.tok) + m.pos.weight[i]
            for li, blk in enumerate(m.blocks):
                q, k, v = blk.qkv(blk.l1(h)).split(d, 2)
                q, k, v = [t.view(n, 1, H, dh).transpose(1, 2) for t in (q, k, v)]
                self.kc[li, :, :, i:i + 1].copy_(k); self.vc[li, :, :, i:i + 1].copy_(v)
                if self.attn == "sdpa":
                    y = F.scaled_dot_product_attention(q, self.kc[li, :, :, :i + 1], self.vc[li, :, :, :i + 1])
                else:                                            # one query token: plain matmul-softmax-matmul is faster
                    a = torch.softmax((q @ self.kc[li, :, :, :i + 1].transpose(-1, -2)) * self.scale, -1)
                    y = a @ self.vc[li, :, :, :i + 1]
                h = h + blk.o(y.transpose(1, 2).reshape(n, 1, d)); h = h + blk.mlp(blk.l2(h))
            if i < P:
                nxt = self.prefix[:, i]
            else:
                Ti = detail_T if (detail_T is not None and i >= self.ds) else T
                lg = m.out(m.ln(h[:, 0])) / Ti + self.static[i]
                dm = dyn_mask(fmt, i, self.st, n, self.dev)
                if dm is not None: lg = lg.masked_fill(dm, self.neg)
                nxt = (lg + self.gum[:, i]).argmax(-1)
                if share and i < self.ds: nxt = nxt[:1].expand(n)
            dyn_update(fmt, i, self.st, nxt)
            self.out[:, i].copy_(nxt); self.tok.copy_(nxt[:, None])

    def _noise(self, generator):
        u = torch.rand(self.gum.shape, device=self.dev, generator=generator).clamp_(1e-10, 1 - 1e-10)
        self.gum.copy_(-torch.log(-torch.log(u)))

    @torch.no_grad()
    def sample_eager(self, T=1.0, prefix=None, generator=None, detail_T=None, share_route=False, noise=True, stop=None):
        P = 0 if prefix is None else prefix.shape[1]
        if prefix is not None: self.prefix[:, :P].copy_(prefix)
        if noise: self._noise(generator)
        self._run(T, detail_T, P, share_route, stop); return self.out.clone()

    @torch.no_grad()
    def sample(self, T=1.0, prefix=None, generator=None, detail_T=None, share_route=False, noise=True, stop=None):
        P = 0 if prefix is None else prefix.shape[1]; key = (T, detail_T, P, share_route, stop)
        if prefix is not None: self.prefix[:, :P].copy_(prefix)
        if noise: self._noise(generator)
        if key not in self.graphs:
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self._run(*key)                                   # warm-up outside the graph
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): self._run(*key)
            self.graphs[key] = g
        self.graphs[key].replay(); return self.out.clone()
