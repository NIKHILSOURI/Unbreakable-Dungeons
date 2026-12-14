"""Fit the designer transformer on procedural room profiles. E9 and study weights stay frozen."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ugen.controls import RoomTransformer, settings
from ugen.district import Design, ENVIRONMENTS, SHAPES, profile
from ugen.voxels import AIR


def examples(n, split, seed, device):
    rng = np.random.default_rng(seed)
    with np.load(ROOT / 'data' / f'chunklong_{split}.npz') as data:
        grids = data['G']
    if n > len(grids): raise ValueError(f'Only {len(grids)} {split} drafts')
    inputs, drafts, masks, heights = [], [], [], []
    for i in rng.permutation(len(grids))[:n]:
        d = Design(environment=rng.choice(ENVIRONMENTS), shape=rng.choice(SHAPES),
                   room=rng.integers(11), openness=rng.integers(11), symmetry=rng.integers(11),
                   rise=rng.integers(7), branches=rng.integers(11), winding=rng.integers(11),
                   hazards=rng.integers(5), locks=rng.integers(3))
        draft = (grids[i] == AIR).any(0)
        mask, height = profile(d, rng, draft)
        inputs.append(settings(d))
        for dst, src in zip((drafts, masks, heights), (draft, mask, height)):
            dst.append(src[6:27,6:27])
    return tuple(torch.as_tensor(np.array(x), dtype=torch.float32, device=device)
                 for x in (inputs, drafts, masks, heights))


@torch.no_grad()
def evaluate(model, data):
    controls, draft, mask, height = data
    def score(x, y):
        logits, pred = model(x, y)
        a, b = logits > 0, mask.bool()
        iou = (a & b).sum((1,2)) / (a | b).sum((1,2))
        return dict(floor_iou=iou.mean().item(), height_mae=(pred-height).abs()[b].mean().item())

    shifted = controls.roll(1, 0)
    scores = dict(matched=score(controls, draft), shift_controls=score(shifted, draft),
                  shift_drafts=score(controls, draft.roll(1, 0)), shift_one={})
    for j, key in enumerate(('environment', 'shape', 'room', 'openness', 'symmetry', 'rise',
                             'branches', 'winding', 'hazards', 'locks')):
        x = controls.clone()
        x[:,j] = shifted[:,j]
        scores['shift_one'][key] = score(x, draft)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--train', type=int, default=8192)
    ap.add_argument('--test', type=int, default=512)
    ap.add_argument('--steps', type=int, default=2400)
    ap.add_argument('--seed', type=int, default=20)
    ap.add_argument('--out', type=Path, default=ROOT/'results'/'e20_controls')
    ap.add_argument('--evaluate', action='store_true', help='Score the checkpoint in --out without saving')
    a = ap.parse_args()
    if min(a.train, a.test, a.steps) < 1 or a.test < 2: ap.error('Need training data, steps and two or more test drafts')
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    model = RoomTransformer().to(a.device)
    if a.evaluate:
        model.load_state_dict(torch.load(a.out/'model.pt', weights_only=True, map_location=a.device))
        print(json.dumps(evaluate(model.eval(), examples(a.test, 'test', a.seed+1, a.device)), indent=2))
        return
    train = examples(a.train, 'train', a.seed, a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=.0001)
    for step in range(1, a.steps + 1):
        idx = torch.randint(a.train, (48,), device=a.device)
        controls, draft, mask, height = [x[idx] for x in train]
        logits, pred = model(controls, draft)
        loss = F.binary_cross_entropy_with_logits(logits, mask) + (((pred-height)/5)**2 * mask).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 400 == 0: print(step, loss.item(), flush=True)
    scores = evaluate(model.eval(), examples(a.test, 'test', a.seed+1, a.device))
    print(scores)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), a.out/'model.pt')
    scores.update({k:v for k,v in vars(a).items() if k not in ('out', 'evaluate')})
    (a.out/'metrics.json').write_text(json.dumps(scores, indent=2)+'\n')


if __name__ == '__main__':
    main()
