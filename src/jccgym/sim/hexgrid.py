"""Hex geometry of the combat board.

A player's own board has 4 rows of 7 hexes. Own hexes are numbered ``row * 7 + col`` with row 0
the front row (next to the enemy) and row 3 the back row.

In combat the two boards face each other on an 8 x 7 grid. Combat rows 0-3 belong to team 0
(row 3 is its front row) and rows 4-7 to team 1 (row 4 is its front row). Team 1's board is the
180-degree rotation of its own layout, so both players see their left as their left. Rows are
offset like a brick wall; even combat rows are shifted half a hex to the right.
"""

from __future__ import annotations

ROWS_PER_SIDE = 4
COLS = 7
OWN_HEXES = ROWS_PER_SIDE * COLS  # 28
ROWS = 2 * ROWS_PER_SIDE
HEXES = ROWS * COLS  # 56


def rc(h: int) -> tuple[int, int]:
    return divmod(h, COLS)


def to_combat(own_hex: int, team: int) -> int:
    """Map a hex of a player's own board to the shared combat board."""
    row, col = divmod(own_hex, COLS)
    if team == 0:
        return (ROWS_PER_SIDE - 1 - row) * COLS + col
    return (ROWS_PER_SIDE + row) * COLS + (COLS - 1 - col)


def own_row(combat_hex: int, team: int) -> int:
    """Row on the owner's board (0 = front) of a combat hex on that team's half or beyond."""
    row = combat_hex // COLS
    return ROWS_PER_SIDE - 1 - row if team == 0 else row - ROWS_PER_SIDE


def _axial(h: int) -> tuple[int, int]:
    """Axial coordinates for the even-r layout (even rows shifted right)."""
    row, col = divmod(h, COLS)
    return col - (row + (row & 1)) // 2, row


def _dist(a: int, b: int) -> int:
    aq, ar = _axial(a)
    bq, br = _axial(b)
    dq, dr = aq - bq, ar - br
    return max(abs(dq), abs(dr), abs(dq + dr))


DIST: list[list[int]] = [[_dist(a, b) for b in range(HEXES)] for a in range(HEXES)]
NEIGHBORS: list[tuple[int, ...]] = [tuple(b for b in range(HEXES) if DIST[a][b] == 1) for a in range(HEXES)]
# RINGS[h][r] = hexes at distance exactly r; WITHIN[h][r] = hexes at distance <= r (including h)
RINGS: list[list[tuple[int, ...]]] = [
    [tuple(b for b in range(HEXES) if DIST[a][b] == r) for r in range(ROWS + COLS)] for a in range(HEXES)
]
WITHIN: list[list[tuple[int, ...]]] = [
    [tuple(b for b in range(HEXES) if DIST[a][b] <= r) for r in range(ROWS + COLS)] for a in range(HEXES)
]


def _xy(h: int) -> tuple[float, float]:
    """Centre of a hex in units of one hex width (rows are sqrt(3)/2 apart)."""
    row, col = divmod(h, COLS)
    return col + (0.5 if row & 1 == 0 else 0.0), row * 0.8660254


XY: list[tuple[float, float]] = [_xy(h) for h in range(HEXES)]


def line(src: int, dst: int, length: int | None = None, width: float = 0.5) -> list[int]:
    """Hexes on the ray from ``src`` through ``dst``, nearest first, excluding ``src``.

    ``length`` limits the reach in hexes (default: to the edge of the board). ``width`` is the
    half-width of the ray in hex widths; 0.5 gives a line about one hex wide.
    """
    sx, sy = XY[src]
    dx, dy = XY[dst][0] - sx, XY[dst][1] - sy
    norm = (dx * dx + dy * dy) ** 0.5
    if norm == 0:
        return []
    dx, dy = dx / norm, dy / norm
    reach = (length if length is not None else ROWS + COLS) + 0.3
    out = []
    for h in range(HEXES):
        if h == src:
            continue
        px, py = XY[h][0] - sx, XY[h][1] - sy
        along = px * dx + py * dy
        if along <= 0 or along > reach:
            continue
        if abs(px * dy - py * dx) <= width:
            out.append((along, h))
    return [h for _, h in sorted(out)]


def cone(src: int, dst: int, depth: int, half_angle_cos: float = 0.7) -> list[int]:
    """Hexes within ``depth`` of ``src`` inside a cone that opens toward ``dst``."""
    sx, sy = XY[src]
    dx, dy = XY[dst][0] - sx, XY[dst][1] - sy
    norm = (dx * dx + dy * dy) ** 0.5
    if norm == 0:
        return []
    dx, dy = dx / norm, dy / norm
    out = []
    for h in WITHIN[src][depth]:
        if h == src:
            continue
        px, py = XY[h][0] - sx, XY[h][1] - sy
        pn = (px * px + py * py) ** 0.5
        if (px * dx + py * dy) / pn >= half_angle_cos:
            out.append(h)
    return out
