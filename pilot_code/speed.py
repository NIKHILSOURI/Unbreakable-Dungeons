"""Speed test of the skeleton-first pipeline with a KV cache (CPU, 2 threads)."""
import time, pickle, numpy as np, torch, torch.nn.functional as F
src = open("gpt_skel.py").read()
pre = src.split("data = torch.tensor")[0]

exec(pre)
model = GPT(); model.load_state_dict(torch.load("gpt_skel.pt")); model.eval()
@torch.no_grad()
def gen_kv(n, T=1.0):
    blocks = model.blocks; caches = [None] * len(blocks)
    x = torch.full((n, 1), V, dtype=torch.long); out = []; padded = torch.zeros(n, dtype=torch.bool)
    for i in range(Lseq):
        h = model.tok(x[:, -1:]) + model.pos(torch.tensor([i]))
        for li, blk in enumerate(blocks):
            B_, _, C_ = h.shape; q, k, v = blk.qkv(blk.l1(h)).split(C_, 2)
            q, k, v = [t.view(B_, 1, blk.h, C_ // blk.h).transpose(1, 2) for t in (q, k, v)]
            if caches[li] is not None: k = torch.cat([caches[li][0], k], 2); v = torch.cat([caches[li][1], v], 2)
            caches[li] = (k, v)
            y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B_, 1, C_)
            h = h + blk.o(y); h = h + blk.mlp(blk.l2(h))
        lg = model.out(model.ln(h))[:, -1] / T
        if i < 3 * NW:
            lg[:, SEP:] = -1e9
            if i < 6: lg[:, PAD] = -1e9
            if i % 3: lg[:, PAD] = -1e9
            lg[padded, :PAD] = -1e9
        elif i == 3 * NW: lg[:, :] = -1e9; lg[:, SEP] = 0
        else: lg[:, :OFF] = -1e9
        nxt = torch.multinomial(F.softmax(lg, -1), 1); x = torch.cat([x, nxt], 1)
        if i < 3 * NW: padded |= nxt[:, 0] == PAD
    return x[:, 1:].numpy()
torch.manual_seed(1)
t0 = time.time(); G = gen_kv(500); tg = time.time() - t0
print(f"token generation, 500 levels with KV cache: {tg:.1f}s  ({1000*tg/500:.1f} ms per level)", flush=True)
Lf = torch.tensor(L, dtype=torch.float32)
t0 = time.time(); ok = 0; tdec = tlock = tval = 0
for r in G[:200]:
    a = time.time()
    w = [tuple(int(v) for v in r[3*i:3*i+3]) for i in range(NW) if r[3*i] != PAD]
    path, _ = rebuild(w); s, t = path[0], path[-1]; s, t, _ = separate(s, t)
    raw = dec(unq((r[3*NW+1:] - OFF)[None])[0]); b_ = time.time(); tdec += b_ - a
    fin = lock(raw, path); c_ = time.time(); tlock += c_ - b_
    p = playable(fin, s, t)
    if not p: fin = repair(raw, s, t); p = playable(fin, s, t)
    ok += p; tval += time.time() - c_
n = 200
print(f"per level: decode {1000*tdec/n:.1f} ms | lock {1000*tlock/n:.1f} ms | validate (+repair if needed) {1000*tval/n:.1f} ms | playable {ok}/{n}", flush=True)
print(f"total per level on a laptop-class CPU: {1000*(tg/500 + (tdec+tlock+tval)/n):.1f} ms")
