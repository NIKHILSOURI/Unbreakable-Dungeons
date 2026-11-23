"""Training loop: fixed steps (never wall-clock), AdamW, warmup (+ optional cosine), optional clipping and bf16."""
import math, time
import torch
import torch.nn.functional as F


def train(model, data, steps, lr=1e-3, wd=0.05, batch=32, warmup=100, cosine=False, clip=None, bf16=False,
          seed=0, log=print, log_every=500, callback=None, start_step=0, opt=None):
    """data: (N, 1+L) long tensor on the model device. Returns (optimizer, last step)."""
    dev = next(model.parameters()).device
    g = torch.Generator(device=dev); g.manual_seed(seed)
    opt = opt or torch.optim.AdamW(model.parameters(), lr, weight_decay=wd)
    def lr_at(i):
        w = min(1.0, (i + 1) / warmup)
        return w * (0.5 * (1 + math.cos(math.pi * i / steps)) if cosine else 1.0)
    ntr = len(data); t0 = time.time()
    for step in range(start_step, steps):
        for pg in opt.param_groups: pg["lr"] = lr * lr_at(step)
        model.train(); b = data[torch.randint(0, ntr, (batch,), device=dev, generator=g)]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            logits = model(b[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        if clip: torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if (step + 1) % log_every == 0:
            log(f"  step {step + 1} loss {loss.item():.3f} ({time.time() - t0:.0f}s)")
        if callback is not None: callback(step + 1)
    return opt, steps


@torch.no_grad()
def val_loss(model, data, batch=256):
    model.eval(); tot = 0.0; n = 0
    for i in range(0, len(data), batch):
        b = data[i:i + batch]; lg = model(b[:, :-1])
        tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1), reduction="sum").item(); n += b[:, 1:].numel()
    return tot / n
