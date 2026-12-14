"""Larger worlds use the same key state, movement and replay as the original dungeons."""
from dataclasses import replace
import numpy as np
import pytest
from ugen.district import Design, assemble, verify
from ugen.objects import reachable
from ugen.voxels import AIR


@pytest.mark.parametrize('size,env,shape', [(32, 'cave', 'wide'), (64, 'keep', 'square'), (128, 'tower', 'long')])
def test_joined_district(size, env, shape):
    d = Design(source='rules', size=size, environment=env, shape=shape, rise=6, winding=10, openness=10, locks=2, hazards=4)
    g, obj, s, t = assemble(d, 0)
    assert g.shape == (size,)*3 and len(obj.keys) == len(obj.doors) == 2
    south, north = verify(g, obj, s, t)
    assert (5,13,5) in north and (5,13,5) not in south
    if size > 32:
        stairs = [{p for p in walk if p[0] % 32 == 0} for walk in (south, north)]
        assert len(stairs[0]) >= size//32-1 and stairs[0].isdisjoint(stairs[1])
    # The exit and the next entrance have exactly matching air columns on either side of the seam.
    other, _, new_start, _ = assemble(d, 1)
    assert t[:2] == new_start[:2]
    np.testing.assert_array_equal(g[:,:,-1] == AIR, other[:,:,0] == AIR)
    assert (g[:,:,-1] == AIR).sum() == 4


def test_gallery_separate_from_bending_passage():
    d = Design(source='rules', seed=4, size=64, environment='cave', shape='wide', room=7, openness=9, symmetry=10,
               rise=4, branches=10, winding=5, hazards=4, locks=2)
    g, obj, s, t = assemble(d, 1)
    verify(g, obj, s, t)
    assert len(obj.chests) == 8
    assert all(g[z-1,y,x] != AIR for z,y,x in obj.chests)
    assert all((z,y,x) in reachable(g,obj,s) for z,y,x in obj.keys)
    # Deliberately tunnel around the gate. The alternative route check alone would miss it.
    g[t[0]:t[0]+3,15,-8:-1] = AIR
    with pytest.raises(ValueError, match='Bypass'): verify(g, obj, s, t)


def test_controls_and_repeatability():
    d = Design(source='rules', seed=3, size=64, environment='cave', locks=0, hazards=0)
    g, obj, s, t = assemble(d, 0)
    assert not obj.doors and not obj.hazards
    np.testing.assert_array_equal(g, assemble(d, 0)[0])
    for field, v in dict(room=10, openness=0, rise=6, symmetry=10, winding=10, branches=10,
                         seed=6, shape='wide', environment='keep').items():
        assert not np.array_equal(g, assemble(replace(d, **{field:v}), 0)[0]), field
    with pytest.raises(ValueError): replace(d, size=512)
    with pytest.raises(ValueError): replace(d, locks=3)
    with pytest.raises(ValueError): assemble(replace(d, source='tt'), 0)
    plans = np.zeros((8,21,21),np.int8)
    generated = assemble(replace(d, source='tt'), 0, plans)
    assert not np.array_equal(g, generated[0])
    verify(*generated)


def test_backbone_and_loops():
    from ugen.district import links
    d = Design(size=128, branches=0)
    tree = list(links(4, d, 2))
    assert len(tree) == 4 * 15 and len(set(tree)) == len(tree)
    assert tree != list(links(4, d, 3))
    full = list(links(4, replace(d, branches=10), 2))
    assert len(full) == 4 * 24 and set(tree).issubset(full)


def test_control_checkpoint():
    import torch
    from pathlib import Path
    from ugen.controls import RoomTransformer
    from ugen.district import ENVIRONMENTS
    from demo.designer import parse_design
    assert parse_design({}).source == 'tt'
    model = RoomTransformer()
    path = Path(__file__).resolve().parents[1] / 'results/e20_controls/model.pt'
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    drafts = np.ones((1,32,32,32), np.int8)
    d = Design(size=32, locks=2, hazards=4)
    small = model.plans(replace(d, room=0), drafts)
    large = model.plans(replace(d, room=10), drafts)
    assert (large > 0).sum() > (small > 0).sum()
    drafts[0,5,20:25,10:22] = AIR
    assert not np.array_equal(small, model.plans(replace(d, room=0), drafts))
    rooms = []
    for env in ENVIRONMENTS:
        design = replace(d, environment=env)
        g, obj, start, goal = assemble(design, 0, model.plans(design, drafts))
        verify(g, obj, start, goal)
        rooms.append(g.tobytes())
    assert len(set(rooms)) == len(ENVIRONMENTS)
