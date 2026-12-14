"""First-person designer mode. One request returns one checked volume, including both walks."""
import base64, os, threading, time
from dataclasses import fields
from functools import lru_cache
import numpy as np
from ugen.district import Design, assemble, verify


def parse_design(q):
    defaults = Design()
    return Design(**{f.name: type(getattr(defaults, f.name))(q[f.name][0]) for f in fields(Design) if f.name in q})


class Details:
    """E9 draws a TT draft, E20 predicts room heights conditioned on it and the designer settings."""
    def __init__(self, root, checkpoint, controls):
        import torch
        from ugen.controls import RoomTransformer
        from ugen.model import LevelTransformer, SIZES
        from ugen.fullgraph import FullGraphSampler
        from ugen.tokens import Quantizer
        from ugen.tokens_v2 import SeqV2
        from ugen.qtt import TTBasis
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        fmt = self.fmt = SeqV2(NW=32, M=512)
        self.basis = TTBasis.load(os.path.join(root, 'data', 'basis_v2_R512_M512.pt'), self.dev)
        with np.load(os.path.join(root, 'data', 'quantizer_v2_M512.npz')) as q:
            self.qz = Quantizer.from_state(dict(M=512, NL=16, lo=q['lo'], hi=q['hi']))
        self.model = LevelTransformer(fmt.V, fmt.L, **SIZES['M']).to(self.dev)
        self.model.load_state_dict(torch.load(checkpoint, map_location=self.dev, weights_only=True))
        self.rooms = RoomTransformer().to(self.dev)
        self.rooms.load_state_dict(torch.load(controls, map_location=self.dev, weights_only=True))
        self.rooms.eval()
        self.samplers = {}
        self.sampler = FullGraphSampler

    def draw(self, d, k):
        import torch
        from ugen.tokens_v2 import FACE, DEPTH0
        n = (d.size // 32)**3
        batch = min(n, 16)
        if batch not in self.samplers: self.samplers[batch] = self.sampler(self.model, self.fmt, batch)
        sampler = self.samplers[batch]
        sample = sampler.sample if self.dev == 'cuda' else sampler.sample_eager
        rng = torch.Generator(device=self.dev).manual_seed((d.seed << 31) + k)
        result = []
        for j in range(0, n, batch):
            prefix = [[FACE['+x'], DEPTH0 + min(3, (k + (j+i)//((d.size//32)**2))//2), 5, 16, 0]
                      for i in range(batch)]
            s = self.fmt.det_start
            tokens = sample(prefix=torch.tensor(prefix, device=self.dev), generator=rng, stop=s+128)
            c = self.qz.dq_t(tokens[:, s:s+512] - self.fmt.OFF)
            result.append(self.basis.decode_t(c, 128).cpu().numpy())
        return self.rooms.plans(d, np.concatenate(result))


class Designer:
    def __init__(self, root, model, controls):
        self.controls = controls
        self.root, self.model, self.details = root, model, None
        self.lock = threading.Lock()

    def chunk(self, q):
        d = parse_design(q)
        k = int(q.get('k', ['0'])[0])
        if not 0 <= k < 2**31: raise ValueError('Invalid district')
        with self.lock:
            return self.build(d, k)

    @lru_cache(maxsize=4)
    def build(self, d, k):
        t = time.perf_counter()
        plans = None
        if d.source == 'tt':
            if self.details is None: self.details = Details(self.root, self.model, self.controls)
            plans = self.details.draw(d, k)
        g, obj, start, goal = assemble(d, k, plans)
        walk, other = verify(g, obj, start, goal)
        return dict(k=k, pos=[k, 0], start=start, exit=goal, depth=min(3, k//2), size=d.size,
                    environment=d.environment, source=d.source, walk=walk, alternate=other, hazard_off=[], **obj.to_dict(),
                    grid=base64.b64encode(g.tobytes()).decode(), from_disk=False, disk_ms=0,
                    gen_ms=round(1000 * (time.perf_counter()-t)))
