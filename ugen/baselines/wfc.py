"""Non-periodic overlapping Wave Function Collapse on categorical voxel grids."""

from collections import deque
from functools import lru_cache
from heapq import heappop, heappush
from itertools import product

import numpy as np

from ..voxels import AIR, SOLID, STAIR


OFFSETS = tuple(product(range(2), repeat=3))
POWERS = np.array([3**i for i in range(8)], dtype=np.int16)


def pattern_counts(grids):
    """Count patterns without materializing the sliding windows."""
    counts = np.zeros(3**8, dtype=np.int64)
    for start in range(0, len(grids), 32):
        chunk = grids[start:start + 32]
        z, y, x = (size - 1 for size in chunk.shape[1:])
        codes = np.zeros((len(chunk), z, y, x), dtype=np.int16)
        for (dz, dy, dx), power in zip(OFFSETS, POWERS):
            codes += power * chunk[:, dz:dz + z, dy:dy + y, dx:dx + x]
        counts += np.bincount(codes.ravel(), minlength=len(counts))
    return counts


@lru_cache(maxsize=4)
def _neighbors(size):
    neighbors = []
    for point in product(range(size), repeat=3):
        adjacent = []
        index = sum(v * size ** (2 - i) for i, v in enumerate(point))
        for axis in range(3):
            stride = size ** (2 - axis)
            for sign in (-1, 1):
                if 0 <= point[axis] + sign < size:
                    direction = 2 * axis + int(sign > 0)
                    adjacent.append((direction, index + sign * stride))
        neighbors.append(tuple(adjacent))
    return tuple(neighbors)


class OverlappingWFC:
    def __init__(self, counts, solid_weight=1.0):
        codes = np.flatnonzero(counts)
        if not len(codes) or solid_weight <= 0:
            raise ValueError("WFC requires observed patterns and a positive solid weight")
        self.patterns = ((codes[:, None] // POWERS) % 3).astype(np.int8)
        weights = counts[codes].astype(float)
        weights[np.all(self.patterns == SOLID, axis=1)] *= solid_weight
        self.weights = weights.tolist()
        self.all_patterns = (1 << len(codes)) - 1
        self.voxels = [[0, 0, 0] for _ in OFFSETS]
        faces = [{} for _ in range(6)]
        face_offsets = [
            [i for i, point in enumerate(OFFSETS) if point[axis] == side]
            for axis in range(3) for side in (0, 1)
        ]
        self.supports = []
        for i, p in enumerate(self.patterns):
            bit = 1 << i
            for j, kind in enumerate(p):
                self.voxels[j][kind] |= bit
            for face, offsets in zip(faces, face_offsets):
                key = tuple(p[offsets])
                face[key] = face.get(key, 0) | bit
        for direction, face in enumerate(faces):
            opposite = faces[direction ^ 1]
            self.supports.append(tuple(
                (bits, opposite[key]) for key, bits in face.items() if key in opposite
            ))
        # The same small set of domains recurs across neighboring anchors and attempts.
        self._allowed_cache = [{} for _ in range(6)]

    def _allowed(self, direction, domain):
        cache = self._allowed_cache[direction]
        if domain in cache:
            return cache[domain]
        allowed = 0
        for source, target in self.supports[direction]:
            if domain & source:
                allowed |= target
        if len(cache) < 8192:
            cache[domain] = allowed
        return allowed

    def _draw(self, domain, rng):
        if domain == self.all_patterns:
            indices = range(len(self.weights))
        else:
            indices = []
            while domain:
                bit = domain & -domain
                indices.append(bit.bit_length() - 1)
                domain ^= bit
        threshold = rng.random() * sum(self.weights[i] for i in indices)
        for index in indices:
            threshold -= self.weights[index]
            if threshold < 0:
                break
        return 1 << index

    def sample(self, size, rng, requirements=None, max_checks=8_000_000):
        """Return (grid, status). A contradiction or work limit consumes one attempt."""
        if size < 2:
            raise ValueError("WFC output must be at least 2 voxels per axis")
        side = size - 1
        neighbors = _neighbors(side)
        domains = [self.all_patterns] * len(neighbors)
        for (z, y, x), kind in (requirements or {}).items():
            for i, (dz, dy, dx) in enumerate(OFFSETS):
                a, b, c = z - dz, y - dy, x - dx
                if 0 <= a < side and 0 <= b < side and 0 <= c < side:
                    masks = self.voxels[i]
                    allowed = masks[AIR] if kind == AIR else masks[SOLID] | masks[STAIR]
                    index = (a * side + b) * side + c
                    domains[index] &= allowed
                    if not domains[index]:
                        return None, "contradiction"

        order = rng.permutation(len(domains)).tolist()
        priority = [0] * len(domains)
        for rank, index in enumerate(order):
            priority[index] = rank
        full_count = self.all_patterns.bit_count()
        heap = [
            (domain.bit_count(), priority[i], i) for i, domain in enumerate(domains)
            if 1 < domain.bit_count() < full_count
        ]
        heap.sort()
        queue = deque(range(len(domains)))
        queued = [True] * len(domains)
        fallback_index = 0
        checks = 0

        while True:
            while queue:
                index = queue.popleft()
                queued[index] = False
                domain = domains[index]
                for direction, neighbor in neighbors[index]:
                    checks += 1
                    if checks > max_checks:
                        return None, "work_limit"
                    old = domains[neighbor]
                    narrowed = old & self._allowed(direction, domain)
                    if narrowed == old:
                        continue
                    if not narrowed:
                        return None, "contradiction"
                    domains[neighbor] = narrowed
                    count = narrowed.bit_count()
                    if count > 1:
                        heappush(heap, (count, priority[neighbor], neighbor))
                    if not queued[neighbor]:
                        queue.append(neighbor)
                        queued[neighbor] = True

            while heap:
                count, _, index = heappop(heap)
                if count == domains[index].bit_count():
                    break
            else:
                while fallback_index < len(order) and domains[order[fallback_index]].bit_count() == 1:
                    fallback_index += 1
                if fallback_index == len(order):
                    break
                index = order[fallback_index]

            domains[index] = self._draw(domains[index], rng)
            queue.append(index)
            queued[index] = True

        chosen = np.fromiter((domain.bit_length() - 1 for domain in domains), dtype=np.intp)
        patterns = self.patterns[chosen].reshape(side, side, side, -1)
        grid = np.empty((size, size, size), dtype=np.int8)
        for i, (z, y, x) in enumerate(OFFSETS):
            grid[z:z + side, y:y + side, x:x + side] = patterns[..., i]
        return grid, "generated"


@lru_cache(maxsize=8)
def _worker_model(counts, weight):
    return OverlappingWFC(np.frombuffer(counts, dtype=np.int64), weight)


def sample_task(job):
    counts, weight, seed, requirements, max_checks = job
    return _worker_model(counts, weight).sample(32, np.random.default_rng(seed), requirements, max_checks)


def evaluate_single_job(payload):
    """Evaluate one N=1 route locally; allow independent routes to run concurrently."""
    from .benchmark import Draft, route_result
    key, job, waypoints, objects, *budget = payload
    def propose(begin, end):
        assert (begin, end) == (0, 1)
        grid, status = sample_task(job)
        return [Draft(grid, status)]
    # The parent owns the training-copy index; it fills the two copy flags.
    result, samples = route_result(propose, waypoints, objects, 1, set(),
                                   join_attempts=budget[0] if budget else None)
    return key, result, samples
