"""Fast sampling for small batches: one decoding step of the transformer is captured as a CUDA graph and replayed
for every token (static KV cache, additive attention mask, static input buffers). The format's masks and the
multinomial draw stay outside the graph. Same outputs as LevelTransformer.sample_fmt for the same random draws."""
import torch
import torch.nn.functional as F


class GraphSampler:
    def __init__(self, model, fmt, n):
        self.m, self.fmt, self.n = model.eval(), fmt, n
        dev = next(model.parameters()).device; self.dev = dev
        nb = len(model.blocks); d = model.tok.embedding_dim; H = model.blocks[0].h; dh = d // H; Lq = fmt.L
        self.d, self.H, self.dh, self.Lq = d, H, dh, Lq
        self.kc = torch.zeros(nb, n, H, Lq, dh, device=dev); self.vc = torch.zeros_like(self.kc)
        self.tok = torch.zeros(n, 1, dtype=torch.long, device=dev); self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.mask = torch.full((1, 1, 1, Lq), float("-inf"), device=dev)
        neg = torch.finfo(torch.float32).min
        self.static = torch.where(torch.as_tensor(fmt.allowed, device=dev), 0.0, neg)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3): self._step()
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g), torch.no_grad():
            self.logits = self._step()

    def _step(self):
        m = self.m; n, d, H, dh = self.n, self.d, self.H, self.dh
        h = m.tok(self.tok) + m.pos(self.pos)[None]
        for li, blk in enumerate(m.blocks):
            q, k, v = blk.qkv(blk.l1(h)).split(d, 2)
            q, k, v = [t.view(n, 1, H, dh).transpose(1, 2) for t in (q, k, v)]
            self.kc[li].index_copy_(2, self.pos, k); self.vc[li].index_copy_(2, self.pos, v)
            y = F.scaled_dot_product_attention(q, self.kc[li], self.vc[li], attn_mask=self.mask)
            h = h + blk.o(y.transpose(1, 2).reshape(n, 1, d)); h = h + blk.mlp(blk.l2(h))
        return m.out(m.ln(h[:, 0]))

    @torch.no_grad()
    def sample(self, T=1.0, prefix=None, generator=None, detail_T=None, share_route=False):
        """share_route: every row gets row 0's route and object tokens, then its own detail (best-of-n in one pass)."""
        fmt, n = self.fmt, self.n; neg = torch.finfo(torch.float32).min
        self.mask.fill_(float("-inf")); self.kc.zero_(); self.vc.zero_()
        out = torch.empty(n, self.Lq, dtype=torch.long, device=self.dev); state = fmt.new_state(n, self.dev)
        self.tok.fill_(fmt.BOS); P = 0 if prefix is None else prefix.shape[1]
        ds = getattr(fmt, "det_start", self.Lq); de = ds + getattr(fmt, "M", 0)
        if fast_detail := (detail_T is not None or T is not None):
            u = torch.rand(n, max(0, de - ds), self.static.shape[1], device=self.dev, generator=generator)
            gum = -torch.log(-torch.log(u.clamp_(1e-10, 1 - 1e-10)))          # Gumbel-max: argmax(lg + G) ~ softmax(lg)
        for i in range(self.Lq):
            self.pos.fill_(i); self.mask[..., i] = 0.0; self.g.replay()
            if i < P:
                nxt = prefix[:, i]
            elif fast_detail and ds <= i < de:                               # detail tokens: static mask only
                Ti = detail_T if detail_T is not None else T
                nxt = (self.logits / Ti + self.static[i] + gum[:, i - ds]).argmax(-1)
                out[:, i] = nxt; self.tok.copy_(nxt[:, None]); continue
            else:
                Ti = detail_T if (detail_T is not None and i >= fmt.det_start) else T
                lg = self.logits / Ti + self.static[i]
                lg = lg.masked_fill(fmt.step_mask(i, state), neg)
                nxt = torch.multinomial(F.softmax(lg, -1), 1, generator=generator)[:, 0]
                if share_route and i < ds: nxt = nxt[:1].expand(n).contiguous()
            fmt.step_mask(i, state, nxt); out[:, i] = nxt; self.tok.copy_(nxt[:, None])
        return out
