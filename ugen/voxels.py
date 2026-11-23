"""Constants shared by every module. Coordinates are always (z, y, x) with z pointing up."""
AIR, SOLID, STAIR = 0, 1, 2
K = 3                      # structure classes seen by the tensor train
D = 32                     # default grid size
HORIZ = ((1, 0), (-1, 0), (0, 1), (0, -1))   # fixed neighbour order (dy, dx); ties in BFS break by this order
DZ = (0, 1, -1)


def bits(D):
    """log2(D); D must be a power of two."""
    B = D.bit_length() - 1
    assert 1 << B == D, "D must be a power of two"
    return B
