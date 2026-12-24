"""Closed contours in continuous column and row coordinates."""
import numpy as np

EPS = 1e-6  # pixels
ROUNDING_MM = np.sqrt(3) * .005 + 1e-9


def plane_pixels(delta, basis, inverse):
    """Column and row of points on a plane, given its pixel steps in mm and their pseudoinverse."""
    xy = delta @ inverse
    # Each patient coordinate can move 0.005 mm on rounding.
    # Snap only vertices within that 3-D error bound of a voxel centre.
    nearest = np.rint(xy)
    close = np.linalg.norm((xy - nearest) @ basis, axis=1) <= ROUNDING_MM
    xy[close] = nearest[close]
    return xy


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _inside(point, starts, ends):
    edges = ends - starts
    delta = point - starts
    lengths = np.sum(edges**2, axis=1)
    t = np.divide(np.sum(edges * delta, axis=1), lengths,
                  out=np.zeros_like(lengths), where=lengths > 0)
    if np.any(np.linalg.norm(delta - np.clip(t, 0, 1)[:, None] * edges, axis=1) <= EPS):
        return False
    crossing = (starts[:, 1] > point[1]) != (ends[:, 1] > point[1])
    return np.count_nonzero((_cross(edges, delta) * edges[:, 1] > 0) & crossing) % 2 == 1


def _next(poly):
    return np.concatenate((poly[1:], poly[:1]))


def _spread(counts):
    """Repeat each index by its count, with the running number of each repeat."""
    index = np.repeat(np.arange(len(counts)), counts)
    return index, np.arange(len(index)) - np.repeat(np.cumsum(counts) - counts, counts)


def _intersects(starts, ends, compare):
    """Contacts, crossings and collinear overlaps between the pairs of closed segments to compare."""
    low, high = np.minimum(starts, ends), np.maximum(starts, ends)
    # Pair each segment with the later ones that start below its upper end.
    order = np.argsort(low[:, 1])
    stop = np.searchsorted(low[order, 1], high[order, 1] + EPS, side="right")
    i, j = _spread(stop - np.arange(len(order)) - 1)
    i, j = order[i], order[i + 1 + j]
    possible = compare(i, j) & (low[i, 0] <= high[j, 0] + EPS) & (low[j, 0] <= high[i, 0] + EPS)
    if not possible.any():
        return False
    i, j = i[possible], j[possible]

    def straddles(x, y, p, q):
        u, v = _cross(y-x, p-x), _cross(y-x, q-x)
        return (np.minimum(u, v) <= EPS) & (np.maximum(u, v) >= -EPS)

    return np.any(straddles(starts[i], ends[i], starts[j], ends[j]) &
                  straddles(starts[j], ends[j], starts[i], ends[i]))


def _simple(poly):
    def apart(i, j):
        gap = np.abs(i - j)
        return (gap > 1) & (gap < len(poly) - 1)

    return len(poly) < 4 or not _intersects(poly, _next(poly), apart)


def _interior(poly):
    """Midpoint of an open span between consecutive vertex levels."""
    levels = np.unique(poly[:, 1])
    if len(levels) < 2:
        return None
    i = np.argmax(np.diff(levels))
    y = (levels[i] + levels[i+1]) / 2
    ends = np.roll(poly, -1, axis=0)
    active = (poly[:, 1] > y) != (ends[:, 1] > y)
    a, b = poly[active], ends[active]
    spans = np.sort(a[:, 0] + (y-a[:, 1]) * (b[:, 0]-a[:, 0]) /
                    (b[:, 1]-a[:, 1])).reshape(-1, 2)
    left, right = spans[np.argmax(spans[:, 1] - spans[:, 0])]
    if right > left:
        return np.array([(left + right) / 2, y])


def _contains(outer, inner):
    if not ((outer.min(0) < inner.min(0) - EPS).all() and
            (outer.max(0) > inner.max(0) + EPS).all()):
        return False
    point, n = _interior(inner), len(outer)
    ends = _next(outer)
    return (point is not None and _inside(point, outer, ends) and
            not _intersects(np.concatenate((outer, inner)), np.concatenate((ends, _next(inner))),
                            lambda i, j: (i < n) != (j < n)))


def _pieces(polygons):
    for poly in polygons:
        if len(poly) > 1:
            keep = np.any(poly != np.concatenate((poly[-1:], poly[:-1])), axis=1)
            poly = poly[keep] if keep.any() else poly[:1]
        # A three-pixel bend encoded A-B-C-B retraces two unit segments.
        # It has no interior. Preserve those segments like a two-point line.
        if len(poly) == 4 and np.array_equal(poly[0], poly[2]):
            poly = np.roll(poly, 1, axis=0)
        if len(poly) == 4 and np.array_equal(poly[1], poly[3]):
            steps = np.abs(np.diff(poly[:3], axis=0))
            if (np.allclose(steps, np.rint(steps), rtol=0, atol=EPS)
                    and np.all(np.abs(steps.max(axis=1) - 1) <= EPS)):
                yield poly[:2]
                yield poly[1:3]
                continue
        yield poly


def _unique(polygons):
    seen = set()
    for poly in _pieces(polygons):
        if not _simple(poly):
            raise ValueError("self-intersecting polygon")
        # The same cycle may start at any vertex and run in either direction.
        points = list(map(tuple, poly))
        i = points.index(min(points))
        key = tuple(points[i:] + points[:i])
        key = min(key, key[:1] + key[:0:-1])
        if key not in seen:
            seen.add(key)
            yield poly


def _depths(polygons):
    low = np.array([p.min(0) for p in polygons])
    high = np.array([p.max(0) for p in polygons])
    for i, poly in enumerate(polygons):
        possible = (low < low[i] - EPS).all(1) & (high > high[i] + EPS).all(1)
        possible[i] = False
        yield sum(_contains(polygons[j], poly) for j in np.flatnonzero(possible))


def _fill(plane, polygon, value=None):
    """Set the centres inside one polygon to value, or switch them without a value."""
    # Half-open scanline crossings count shared vertices only once.
    ends = _next(polygon)
    low, high = (np.clip(np.ceil(corner), 0, plane.shape).astype(int) for corner in (polygon.min(0), polygon.max(0)))
    width, height = high - low
    first, last = (np.clip(np.ceil(f(polygon[:, 1], ends[:, 1])), low[1], high[1]).astype(int)
                   for f in (np.minimum, np.maximum))
    edge, y = _spread(last - first)
    y += first[edge]
    a, b = polygon[edge], ends[edge]
    x = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    x = np.clip(np.ceil(x), low[0], high[0]).astype(int)
    # Every crossing switches the centres to its right.
    crossings = np.bincount((y - low[1]) * (width + 1) + x - low[0], minlength=(width + 1) * height)
    inside = (np.cumsum(crossings.reshape(height, width + 1), axis=1)[:, :-1] % 2 == 1).T
    area = plane[low[0]:high[0], low[1]:high[1]]
    if value is None:
        area ^= inside
    else:
        area[inside] = value


def _outline(plane, polygons, spacing):
    """Add centres within the physical rounding tolerance of a segment, including its endpoints.

    This also covers the writer's single points and zero-area lines.
    """
    tolerance = ROUNDING_MM if spacing is not None else EPS
    scale = np.asarray(spacing if spacing is not None else (1., 1.))
    a, b = np.concatenate(polygons), np.concatenate([_next(p) for p in polygons])
    # Walk each segment along its longer axis, u. At most a few centres on v lie near it there.
    steep = np.abs(b - a) @ [-1, 1] > 0
    axes = np.stack((steep, ~steep), axis=1).astype(int)
    a, b = (np.take_along_axis(p, axes, axis=1) for p in (a, b))
    scale, shape = scale[axes], np.asarray(plane.shape)[axes]
    pad = tolerance / scale
    first = np.maximum(0, np.ceil(np.minimum(a, b) - pad)[:, 0]).astype(int)
    last = np.minimum(shape[:, 0], np.floor(np.maximum(a, b) + pad)[:, 0] + 1).astype(int)
    edge, u = _spread(np.maximum(last - first, 0))
    u += first[edge]
    d = b - a
    t = np.divide(u - a[edge, 0], d[edge, 0], out=np.zeros(len(u)), where=d[edge, 0] != 0)
    v = a[edge, 1] + np.clip(t, 0, 1) * d[edge, 1]
    reach = pad.sum(1)[edge] + EPS
    first = np.maximum(0, np.ceil(v - reach)).astype(int)
    last = np.minimum(shape[edge, 1], np.floor(v + reach) + 1).astype(int)
    step, v = _spread(np.maximum(last - first, 0))
    v += first[step]
    edge, u = edge[step], u[step]
    x, y = ((np.stack((u, v), axis=1) - a[edge]) * scale[edge]).T
    dx, dy = (d[edge] * scale[edge]).T
    length2 = dx*dx + dy*dy
    t = np.clip(np.divide(x*dx + y*dy, length2, out=np.zeros(len(x)), where=length2 > 0), 0, 1)
    near = np.hypot(x-t*dx, y-t*dy) <= tolerance
    u, v, steep = u[near], v[near], steep[edge[near]]
    plane[np.where(steep, v, u), np.where(steep, u, v)] = True


def rasterize(plane, polygons, xor, spacing=None):
    polygons = list(_unique(polygons))
    if xor:
        for polygon in polygons:
            _fill(plane, polygon)
    else:
        # Resolve holes per outer component before union, otherwise a hole
        # in one component erases overlapping tissue from another.
        depths = list(_depths(polygons))
        nested = sorted((i for i, d in enumerate(depths) if d), key=depths.__getitem__)
        for i, root in enumerate(polygons):
            if depths[i]:
                continue
            component = np.zeros_like(plane) if nested else plane
            _fill(component, root, True)
            for j in nested:
                if _contains(root, polygons[j]):
                    _fill(component, polygons[j], depths[j] % 2 == 0)
            if nested:
                plane |= component
    _outline(plane, polygons, spacing)
