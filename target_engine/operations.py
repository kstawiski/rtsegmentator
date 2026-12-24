"""Pure Boolean operations in [column, row, acquired slice] order."""
from functools import reduce

import cv2
import numpy as np
from scipy import ndimage

from .geometry import STACK_TOLERANCE_MM, UnsupportedGrid


def _footprint(offsets, negative, positive):
    # Each component uses the radius on its own side of the source centre.
    radii = np.where(offsets < 0, negative, positive)
    with np.errstate(over="ignore"):
        scaled = np.divide(offsets, radii, out=np.zeros_like(offsets), where=radii > 0)
        scaled[(radii == 0) & (np.abs(offsets) > 1e-10)] = np.inf
        return (np.square(scaled).sum(axis=-1) <= 1 + 1e-12).astype(np.uint8)


def expand(mask, grid, *, margin_mm=None, **margins):
    """Dilate using actual centre displacements from each occupied source plane."""
    positions = grid.stack_positions
    column, row = grid.columns[0], grid.rows[0]
    if margin_mm is None:
        negative = [margins[d + "_mm"] for d in ("right", "anterior", "inferior")]
        positive = [margins[d + "_mm"] for d in ("left", "posterior", "superior")]
        radius = max(negative + positive)
    else:
        negative = positive = [margin_mm] * 3
        radius = margin_mm
    if not radius or not mask.any() or mask.all():
        return mask.copy()

    # An orthogonal in-plane Euclidean distance transform avoids allocating a
    # volume-sized float array. Index neighbouring planes by their true gaps.
    spacing = np.linalg.norm([column, row], axis=1)
    lateral = grid.origins - grid.origins[0] - positions[:, None] * grid.normals[0]
    isotropic = (negative == positive == [radius] * 3 and abs(column @ row) < 1e-12
                 and np.max(np.abs(lateral)) < 1e-10)
    if not isotropic:
        # Dual basis bounds include every offset even for rounded DICOM cosines.
        dual = np.linalg.pinv(np.stack([column, row], axis=1))
        # Two accepted origins can deviate in opposite directions.
        reach = radius + 2 * STACK_TOLERANCE_MM
        limits = np.minimum(np.array(mask.shape[:2]) - 1,
                            np.ceil(reach * np.linalg.norm(dual, axis=1))).astype(int)
        i, j = np.ogrid[-limits[0]:limits[0]+1, -limits[1]:limits[1]+1]
        offsets = i[..., None] * column + j[..., None] * row

    result = np.zeros(mask.shape, dtype=bool, order="F")
    for k in np.flatnonzero(mask.any(axis=(0, 1))):
        source = mask[:, :, k]
        if isotropic:
            distances = ndimage.distance_transform_edt(~source, sampling=spacing)
        else:
            pixels = np.ascontiguousarray(source, dtype=np.uint8)
        for dest in np.flatnonzero(np.abs(positions - positions[k]) <= radius + 1e-10):
            if isotropic:
                result[:, :, dest] |= np.hypot(distances, positions[dest] - positions[k]) <= radius + 1e-10
            else:
                delta = grid.origins[dest] - grid.origins[k]
                # OpenCV samples source at destination + kernel offset.
                kernel = _footprint(delta - offsets, negative, positive)
                if kernel.any():
                    result[:, :, dest] |= cv2.dilate(pixels, kernel, borderType=cv2.BORDER_CONSTANT,
                                                     borderValue=0).astype(bool)
    return result


def contract(mask, grid, *, margin_mm=None, left_mm=0, right_mm=0,
             anterior_mm=0, posterior_mm=0, superior_mm=0, inferior_mm=0):
    # Expansion measures from background to candidate, reversing the direction.
    return ~expand(~mask, grid, margin_mm=margin_mm, left_mm=right_mm, right_mm=left_mm,
                   anterior_mm=posterior_mm, posterior_mm=anterior_mm,
                   superior_mm=inferior_mm, inferior_mm=superior_mm)


def slicewise_hull(mask, grid):
    if np.any(np.argmax(np.abs(grid.normals), axis=1) != 2):
        raise UnsupportedGrid("hull requires axial slices")
    result = np.zeros_like(mask)
    for k in np.flatnonzero(mask.any(axis=(0, 1))):
        points = np.argwhere(mask[:, :, k]).astype(np.int32)
        hull = cv2.convexHull(points).reshape(-1, 2).astype(np.int64)
        if len(hull) == 1:
            result[hull[0, 0], hull[0, 1], k] = True
            continue
        # Test centres against integer half-planes. A drawing routine can
        # round a sloping edge outwards by half a pixel.
        lo, hi = hull.min(0), hull.max(0)
        x, y = np.ogrid[lo[0]:hi[0]+1, lo[1]:hi[1]+1]
        inside = np.ones(hi - lo + 1, dtype=bool)
        for (a, b), (dx, dy) in zip(hull, np.roll(hull, -1, axis=0) - hull):
            inside &= dx * (y - b) >= dy * (x - a)
        result[lo[0]:hi[0]+1, lo[1]:hi[1]+1, k] = inside
    return result


def _largest(mask, grid):
    labels, number = ndimage.label(mask)
    if not number:
        return mask.copy()
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    largest = sizes == sizes.max()
    if largest.sum() == 1:
        return labels == largest.argmax()

    # Resolve ties by the first centre in LPS order, independent of storage flips.
    best = None
    for k in range(mask.shape[2]):
        plane = labels[:, :, k]
        i, j = np.nonzero(largest[plane])
        if not len(i):
            continue
        xyz = grid.origins[k] + i[:, None] * grid.columns[k] + j[:, None] * grid.rows[k]
        xyz = np.round(xyz, 6)
        index = np.lexsort(xyz.T[::-1])[0]
        candidate = (*xyz[index], plane[i[index], j[index]])
        if best is None or candidate < best:
            best = candidate
    return labels == best[-1]


def apply(op, masks, grid, parameters):
    first = masks[0]
    if op in ("union", "preserve", "slicewise_hull"):
        merged = reduce(np.logical_or, masks)
        return slicewise_hull(merged, grid) if op == "slicewise_hull" else merged
    if op == "intersection":
        return reduce(np.logical_and, masks)
    if op == "subtract":
        return first & ~reduce(np.logical_or, masks[1:])
    if op == "expand":
        return expand(first, grid, **parameters)
    if op == "contract":
        return contract(first, grid, **parameters)
    if op == "wall":
        return first & ~contract(first, grid, margin_mm=parameters["thickness_mm"])
    if op == "limit_extent":
        return grid.clip(first, masks[1], **parameters)
    if op == "split_side":
        return grid.clip(first, masks[1], parameters["side"], "centroid")
    if op == "fill_holes":
        if parameters["mode"] == "3d":
            return ndimage.binary_fill_holes(first)
        return np.stack([ndimage.binary_fill_holes(plane) for plane in first.transpose(2, 0, 1)], axis=2)
    if op == "keep_largest_component":
        return _largest(first, grid)
    if op == "keep_components_touching":
        labels, number = ndimage.label(first)
        keep = np.zeros(number + 1, dtype=bool)
        keep[labels[ndimage.binary_dilation(masks[1])]] = True
        keep[0] = False
        return keep[labels]
    raise ValueError(f"unknown operation {op}")
