"""LevelTransformer: a small decoder-only transformer over level tokens (not a language model).
Port of the pilot Block/model, plus a pre-allocated KV cache for fast sampling and forced prefixes for best-of-N."""
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {"S": dict(d=128, h=4, n=4), "M": dict(d=192, h=6, n=6)}


class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.l1, s.l2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, x):
        B_, T, C_ = x.shape; q, k, v = s.qkv(s.l1(x)).split(C_, 2)
        q, k, v = [t.view(B_, T, s.h, C_ // s.h).transpose(1, 2) for t in (q, k, v)]
        x = x + s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B_, T, C_))
        return x + s.mlp(s.l2(x))


class LevelTransformer(nn.Module):
    def __init__(s, V, Lseq, d=128, h=4, n=4):
        super().__init__(); s.V, s.Lseq = V, Lseq
        s.tok, s.pos = nn.Embedding(V + 1, d), nn.Embedding(Lseq + 1, d)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(n)]); s.ln, s.out = nn.LayerNorm(d), nn.Linear(d, V)

    def forward(s, x):
        h = s.tok(x) + s.pos(torch.arange(x.shape[1], device=x.device))
        for b in s.blocks: h = b(h)
        return s.out(s.ln(h))

    @torch.no_grad()
    def sample_fmt(s, fmt, n, T=1.0, prefix=None, generator=None, detail_T=None):
        """Generic sampler for formats with `allowed` (L,V) and step_mask/new_state (tokens_v2.SeqV2)."""
        dev = next(s.parameters()).device; s.eval()
        nb = len(s.blocks); d = s.tok.embedding_dim; H = s.blocks[0].h; dh = d // H; Lq = fmt.L
        kc = torch.zeros(nb, n, H, Lq + 1, dh, device=dev); vc = torch.zeros_like(kc)
        neg = torch.finfo(torch.float32).min
        static = torch.where(torch.as_tensor(fmt.allowed, device=dev), 0.0, neg)
        out = torch.empty(n, Lq, dtype=torch.long, device=dev)
        cur = torch.full((n, 1), fmt.BOS, dtype=torch.long, device=dev); state = fmt.new_state(n, dev)
        P = 0 if prefix is None else prefix.shape[1]
        for i in range(Lq):
            h = s.tok(cur) + s.pos.weight[i]
            for li, blk in enumerate(s.blocks):
                q, k, v = blk.qkv(blk.l1(h)).split(d, 2)
                q, k, v = [t.view(n, 1, H, dh).transpose(1, 2) for t in (q, k, v)]
                kc[li, :, :, i] = k[:, :, 0]; vc[li, :, :, i] = v[:, :, 0]
                y = F.scaled_dot_product_attention(q, kc[li, :, :, :i + 1], vc[li, :, :, :i + 1])
                h = h + blk.o(y.transpose(1, 2).reshape(n, 1, d)); h = h + blk.mlp(blk.l2(h))
            if i < P:
                nxt = prefix[:, i]
            else:
                Ti = detail_T if (detail_T is not None and i >= fmt.det_start) else T
                lg = s.out(s.ln(h[:, 0])) / Ti + static[i]
                lg = lg.masked_fill(fmt.step_mask(i, state), neg)
                nxt = torch.multinomial(F.softmax(lg, -1), 1, generator=generator)[:, 0]
            fmt.step_mask(i, state, nxt); out[:, i] = nxt; cur = nxt[:, None]
        return out

    @torch.no_grad()
    def sample(s, fmt, n, T=1.0, prefix=None, generator=None):
        """Sample n sequences (without BOS) under the format's masks. prefix: (n, P) tokens forced at the start."""
        dev = next(s.parameters()).device; s.eval()
        nb = len(s.blocks); d = s.tok.embedding_dim; H = s.blocks[0].h; dh = d // H; Lq = fmt.L
        kc = torch.zeros(nb, n, H, Lq + 1, dh, device=dev); vc = torch.zeros_like(kc)
        neg = torch.finfo(torch.float32).min
        static = torch.zeros(Lq, fmt.V, device=dev)                       # 0 allowed, neg forbidden
        R = fmt.route_len
        static[:R, fmt.SEP:] = neg
        for i in range(R):
            if i < 6 or i % 3: static[i, fmt.PAD] = neg
        static[R, :] = neg; static[R, fmt.SEP] = 0
        static[R + 1:, :fmt.OFF] = neg
        out = torch.empty(n, Lq, dtype=torch.long, device=dev)
        cur = torch.full((n, 1), fmt.BOS, dtype=torch.long, device=dev)
        padded = torch.zeros(n, dtype=torch.bool, device=dev)
        P = 0 if prefix is None else prefix.shape[1]
        for i in range(Lq):
            h = s.tok(cur) + s.pos.weight[i]
            for li, blk in enumerate(s.blocks):
                q, k, v = blk.qkv(blk.l1(h)).split(d, 2)
                q, k, v = [t.view(n, 1, H, dh).transpose(1, 2) for t in (q, k, v)]
                kc[li, :, :, i] = k[:, :, 0]; vc[li, :, :, i] = v[:, :, 0]
                y = F.scaled_dot_product_attention(q, kc[li, :, :, :i + 1], vc[li, :, :, :i + 1])
                h = h + blk.o(y.transpose(1, 2).reshape(n, 1, d)); h = h + blk.mlp(blk.l2(h))
            if i < P:
                nxt = prefix[:, i]
            else:
                lg = s.out(s.ln(h[:, 0])) / T + static[i]
                if i < R: lg[padded, :fmt.PAD] = neg
                nxt = torch.multinomial(F.softmax(lg, -1), 1, generator=generator)[:, 0]
            out[:, i] = nxt
            if i < R: padded |= nxt == fmt.PAD
            cur = nxt[:, None]
        return out
