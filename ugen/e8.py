"""E8 measures for one guaranteed level (spec 11.4): door necessity before/after, chests reachable, route multiplicity
(edge-disjoint start->goal paths in the walkable graph, capped at 3, and cycle rank E - V + C)."""
import numpy as np
import networkx as nx
from .validator import walkable, neighbours
from .voxels import HORIZ
from .objects import reachable


def walk_graph(g):
    G = nx.Graph()
    for c in zip(*np.nonzero(g == 0)):
        c = tuple(int(v) for v in c)
        if walkable(g, *c):
            G.add_node(c)
            for n in neighbours(g, c): G.add_edge(c, tuple(int(v) for v in n))
    return G


def e8_fields(g, o, rec):
    s, t = tuple(rec["start"]), tuple(rec["goal"])
    nb, na = rec.get("door_necessary_before", []), rec.get("door_necessary_after", [])
    R = reachable(g, o, s)
    G = walk_graph(g); paths = 0
    if s != t and s in G and t in G:  # Dream-Cubed: a route can end on its start cell
        H = nx.DiGraph()
        for a, b in G.edges(): H.add_edge(a, b, capacity=1); H.add_edge(b, a, capacity=1)
        paths = min(3, int(nx.maximum_flow_value(H, s, t)))
    cyc = G.number_of_edges() - G.number_of_nodes() + nx.number_connected_components(G) if len(G) else 0
    return dict(n_doors=len(na), doors_nec_before=int(sum(nb)), doors_nec_after=int(sum(na)),
                n_chests=len(o.chests),          # a chest blocks its own cell: reachable = the player can stand next to it
                chests_reachable=int(sum(1 for c in o.chests if c in R or any((c[0], c[1] + dy, c[2] + dx) in R for dy, dx in HORIZ))),
                doors_dropped=int(rec.get("doors_dropped", 0)), hazards=len(o.hazards), disjoint_paths=paths, cycle_rank=int(cyc))
