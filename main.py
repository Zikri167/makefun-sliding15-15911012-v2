import base64
import os
import zlib

# Six readings of three tile partitions.  Each reading lists, per group,
# the five tiles in slot order and the index of its residual table.
# Odd readings are the transposed views of the partition before them.
_READINGS = (
    (((1, 2, 5, 6, 9), 0), ((3, 4, 7, 8, 12), 1), ((10, 11, 13, 14, 15), 2)),
    (((1, 5, 2, 6, 3), 0), ((9, 13, 10, 14, 15), 1), ((7, 11, 4, 8, 12), 2)),
    (((1, 2, 3, 4, 7), 3), ((5, 6, 8, 9, 10), 4), ((11, 12, 13, 14, 15), 5)),
    (((1, 5, 9, 13, 10), 3), ((2, 6, 14, 3, 7), 4), ((11, 15, 4, 8, 12), 5)),
    (((1, 5, 9, 13, 14), 6), ((2, 6, 10, 12, 15), 7), ((3, 4, 7, 8, 11), 8)),
    (((1, 2, 3, 4, 8), 6), ((5, 6, 7, 15, 12), 7), ((9, 13, 10, 14, 11), 8)),
)
_TRANSPOSED = (False, True, False, True, False, True)


def _load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "table.txt")
    with open(path, "rb") as fh:
        raw = zlib.decompress(base64.b64decode(fh.read()))
    step = 1048576
    return tuple(raw[i * step:(i + 1) * step] for i in range(9))


_TABLES = _load_tables()

# Manhattan distance of every tile in every cell, and transposed cells.
_MD = tuple(
    tuple(abs(c // 4 - (t - 1) // 4) + abs(c % 4 - (t - 1) % 4) for c in range(16))
    for t in range(16)
)
_TCELL = tuple((c % 4) * 4 + c // 4 for c in range(16))

# Per tile and reading: (position multiplier, chunk multiplier,
# group bit offset inside the packed position, residual table).
_TILE_INFO = [None] * 16
for _t in range(1, 16):
    _infos = []
    for _r in range(6):
        for _g in range(3):
            _tiles, _tab = _READINGS[_r][_g]
            if _t in _tiles:
                _cshift = (4 - _tiles.index(_t)) * 4
                _goff = _g * 20
                _infos.append((1 << (_goff + _cshift), 1 << _cshift,
                               _goff, _TABLES[_tab]))
                break
    _TILE_INFO[_t] = tuple(_infos)

# Fully precomputed transitions.  _TRANS[blank] holds one entry per
# neighbour cell (up, down, left, right): the neighbour, its nibble
# shift in the packed board, the reading-0 position delta per tile
# (used for the closed check before any other work), and per tile a
# flat tuple with every delta the unrolled child loop needs.
_TRANS = []
for _blank in range(16):
    _row, _col = divmod(_blank, 4)
    _neighbours = []
    if _row > 0:
        _neighbours.append(_blank - 4)
    if _row < 3:
        _neighbours.append(_blank + 4)
    if _col > 0:
        _neighbours.append(_blank - 1)
    if _col < 3:
        _neighbours.append(_blank + 1)
    _entries = []
    for _nb in _neighbours:
        _dcell = _blank - _nb
        _dtcell = _TCELL[_blank] - _TCELL[_nb]
        _dpos0 = [0] * 16
        _per_tile = [None] * 16
        for _t in range(1, 16):
            _infos = _TILE_INFO[_t]
            _dpos0[_t] = _dcell * _infos[0][0]
            _flat = [_dcell * _infos[0][1], _infos[0][2], _infos[0][3]]
            for _r in range(1, 6):
                _delta = _dtcell if _TRANSPOSED[_r] else _dcell
                _pmult, _cmult, _goff, _table = _infos[_r]
                _flat.append(_delta * _pmult)
                _flat.append(_delta * _cmult)
                _flat.append(_goff)
                _flat.append(_table)
            _flat.append((_t << (4 * _blank)) - (_t << (4 * _nb)))
            _flat.append(_MD[_t][_blank] - _MD[_t][_nb])
            _per_tile[_t] = tuple(_flat)
        _entries.append((_nb, 4 * _nb, tuple(_dpos0), tuple(_per_tile)))
    _TRANS.append(tuple(_entries))
_TRANS = tuple(_TRANS)
del _TILE_INFO


def _initial_state(board):
    where = [0] * 16
    packed = 0
    mdtot = 0
    for cell, tile in enumerate(board):
        where[tile] = cell
        packed |= tile << (4 * cell)
        if tile:
            mdtot += _MD[tile][cell]
    positions = []
    residuals = []
    for r in range(6):
        pos = 0
        rsum = 0
        for g in range(3):
            tiles, tab = _READINGS[r][g]
            chunk = 0
            for slot, tile in enumerate(tiles):
                cell = where[tile]
                if _TRANSPOSED[r]:
                    cell = _TCELL[cell]
                chunk |= cell << ((4 - slot) * 4)
            pos |= chunk << (g * 20)
            rsum += _TABLES[tab][chunk]
        positions.append(pos)
        residuals.append(rsum)
    return packed, where[0], mdtot, positions, residuals


def solve(board):
    packed, blank, mdtot, positions, residuals = _initial_state(board)
    if mdtot == 0:
        return 0
    p0, p1, p2, p3, p4, p5 = positions
    s0, s1, s2, s3, s4, s5 = residuals
    best = s0
    if s1 > best:
        best = s1
    if s2 > best:
        best = s2
    if s3 > best:
        best = s3
    if s4 > best:
        best = s4
    if s5 > best:
        best = s5
    h0 = mdtot + best + best
    # Buckets indexed by f, created only for f values actually used;
    # each bucket holds one stack per g.
    buckets = [None] * (h0 + 64)
    max_g = [-1] * (h0 + 64)
    start = (packed, blank, -1, mdtot,
             p0, p1, p2, p3, p4, p5, s0, s1, s2, s3, s4, s5)
    buckets[h0] = [None] * (h0 + 1)
    buckets[h0][0] = [start]
    max_g[h0] = 0
    closed = {p0: 0}
    closed_get = closed.get
    trans = _TRANS
    cur_f = h0
    cur_g = 0

    while True:
        # Pop from the lowest f, largest g there, last inserted first.
        while True:
            if cur_f >= len(buckets):
                buckets.extend([None] * 64)
                max_g.extend([-1] * 64)
            by_g = buckets[cur_f]
            if by_g is not None:
                if cur_g > max_g[cur_f]:
                    cur_g = max_g[cur_f]
                while cur_g >= 0 and not by_g[cur_g]:
                    cur_g -= 1
                if cur_g >= 0:
                    node = by_g[cur_g].pop()
                    break
            cur_f += 1
            cur_g = 1 << 30
        g = cur_g
        (packed, blank, prev, mdtot,
         p0, p1, p2, p3, p4, p5, s0, s1, s2, s3, s4, s5) = node
        if closed_get(p0, -1) < g:
            continue
        f_node = cur_f
        g_child = g + 1
        for nb, nb_shift, dpos0s, per_tile in trans[blank]:
            if nb == prev:
                continue
            tile = (packed >> nb_shift) & 15
            q0 = p0 + dpos0s[tile]
            if closed_get(q0, 1 << 30) <= g_child:
                continue
            (dc0, go0, tb0,
             dp1, dc1, go1, tb1,
             dp2, dc2, go2, tb2,
             dp3, dc3, go3, tb3,
             dp4, dc4, go4, tb4,
             dp5, dc5, go5, tb5,
             board_delta, md_delta) = per_tile[tile]
            oc0 = (p0 >> go0) & 1048575
            r0 = s0 - tb0[oc0] + tb0[oc0 + dc0]
            oc1 = (p1 >> go1) & 1048575
            r1 = s1 - tb1[oc1] + tb1[oc1 + dc1]
            oc2 = (p2 >> go2) & 1048575
            r2 = s2 - tb2[oc2] + tb2[oc2 + dc2]
            oc3 = (p3 >> go3) & 1048575
            r3 = s3 - tb3[oc3] + tb3[oc3 + dc3]
            oc4 = (p4 >> go4) & 1048575
            r4 = s4 - tb4[oc4] + tb4[oc4 + dc4]
            oc5 = (p5 >> go5) & 1048575
            r5 = s5 - tb5[oc5] + tb5[oc5 + dc5]
            md_child = mdtot + md_delta
            best = r0
            if r1 > best:
                best = r1
            if r2 > best:
                best = r2
            if r3 > best:
                best = r3
            if r4 > best:
                best = r4
            if r5 > best:
                best = r5
            h_child = md_child + best + best
            f_child = g_child + h_child
            if h_child == 0 and f_child == f_node:
                return g_child
            closed[q0] = g_child
            child = (packed + board_delta, nb, blank, md_child,
                     q0, p1 + dp1, p2 + dp2, p3 + dp3, p4 + dp4, p5 + dp5,
                     r0, r1, r2, r3, r4, r5)
            if f_child >= len(buckets):
                grow = f_child - len(buckets) + 64
                buckets.extend([None] * grow)
                max_g.extend([-1] * grow)
            by_g = buckets[f_child]
            if by_g is None:
                # g never exceeds f, so this size covers every stack.
                by_g = [None] * (f_child + 1)
                buckets[f_child] = by_g
            stack = by_g[g_child]
            if stack is None:
                by_g[g_child] = [child]
            else:
                stack.append(child)
            if g_child > max_g[f_child]:
                max_g[f_child] = g_child
            if f_child < cur_f:
                cur_f = f_child
                cur_g = max_g[cur_f]
            elif f_child == cur_f and g_child > cur_g:
                cur_g = g_child


def main():
    names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    name = names[0]
    with open(os.path.join("/input", name), "rb") as fh:
        values = [int(x) for x in fh.read().split()]
    answers = []
    for i in range(0, len(values), 16):
        answers.append(str(solve(values[i:i + 16])))
    os.makedirs("/output", exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join("/output", out_name), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
