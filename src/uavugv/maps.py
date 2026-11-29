"""Random obstacle maps and grid utilities."""

from __future__ import annotations

from collections import deque

import numpy as np

# Action index -> (drow, dcol): N, S, E, W, stay
MOVES = np.array([(-1, 0), (1, 0), (0, 1), (0, -1), (0, 0)], dtype=np.int64)
STAY = 4


def in_bounds(size: int, r: int, c: int) -> bool:
    return 0 <= r < size and 0 <= c < size


def bfs_reachable(free: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """Boolean mask of free cells 4-connected to ``start``."""
    n = free.shape[0]
    seen = np.zeros_like(free, dtype=bool)
    seen[start] = True
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in MOVES[:4]:
            nr, nc = r + dr, c + dc
            if in_bounds(n, nr, nc) and free[nr, nc] and not seen[nr, nc]:
                seen[nr, nc] = True
                q.append((nr, nc))
    return seen


def generate_map(
    size: int, density: float, rng: np.random.Generator, n_starts: int = 2
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return (obstacles, start_cells).

    Obstacles are placed at random; only the largest 4-connected free region is
    kept (other free cells become obstacles) so the whole free space is
    reachable. ``n_starts`` distinct free start cells are returned (UAV first,
    then UGV).
    """
    obstacles = rng.random((size, size)) < density
    free = ~obstacles
    unassigned = free.copy()
    best = np.zeros_like(free)
    while unassigned.any():
        comp = bfs_reachable(free, tuple(np.argwhere(unassigned)[0]))
        unassigned &= ~comp
        if comp.sum() > best.sum():
            best = comp
    free_idx = np.argwhere(best)
    picks = rng.choice(len(free_idx), size=n_starts, replace=False)
    return ~best, [tuple(int(x) for x in free_idx[i]) for i in picks]


def sense(size: int, pos: tuple[int, int], radius: int) -> tuple[slice, slice]:
    """Slices of the square sensor footprint around ``pos`` clipped to the grid."""
    r, c = pos
    return (
        slice(max(0, r - radius), min(size, r + radius + 1)),
        slice(max(0, c - radius), min(size, c + radius + 1)),
    )


def bfs_first_step(
    passable: np.ndarray, start: tuple[int, int], target: np.ndarray
) -> int | None:
    """Action (0-3) of the first step on a shortest path from ``start`` to any
    cell where ``target`` is True, moving only through ``passable`` cells.
    Returns None if no target is reachable."""
    n = passable.shape[0]
    if target[start]:
        return None
    first = {start: -1}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for a, (dr, dc) in enumerate(MOVES[:4]):
            nr, nc = r + dr, c + dc
            nxt = (nr, nc)
            if not in_bounds(n, nr, nc) or nxt in first or not passable[nr, nc]:
                continue
            first[nxt] = a if first[(r, c)] == -1 else first[(r, c)]
            if target[nr, nc]:
                return first[nxt]
            q.append(nxt)
    return None


def frontier_mask(known_free: np.ndarray, unknown: np.ndarray) -> np.ndarray:
    """Known-free cells adjacent (4-neighbourhood) to an unknown cell."""
    pad = np.pad(unknown, 1, constant_values=False)
    adj = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
    return known_free & adj
