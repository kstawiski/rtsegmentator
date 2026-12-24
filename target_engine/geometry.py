"""Geometry of acquired voxel centres in patient LPS millimetres."""
from functools import cached_property

import numpy as np

from rtstruct_geometry import single_plane_step, slice_geometry


STACK_TOLERANCE_MM = .01


class UnsupportedGrid(ValueError):
    """This operation cannot represent the acquired grid."""


DIRECTIONS = {"left": (0, 1), "right": (0, -1), "posterior": (1, 1),
              "anterior": (1, -1), "superior": (2, 1), "inferior": (2, -1)}


class Grid:
    def __init__(self, slices):
        self.slices = slices
        self.shape = (int(slices[0].Columns), int(slices[0].Rows), len(slices))
        self.origins, self.columns, self.rows = map(np.array, zip(*(slice_geometry(s) for s in slices)))
        cross = np.cross(self.columns, self.rows)
        self.areas = np.linalg.norm(cross, axis=1)
        self.normals = cross / self.areas[:, None]

    @cached_property
    def stack_positions(self):
        """Signed plane positions, including a decreasing stack if provided."""
        for vectors in (self.columns, self.rows):
            if not np.allclose(vectors, vectors[0], atol=1e-8, rtol=0):
                raise UnsupportedGrid("varying in-plane geometry")
        relative = self.origins - self.origins[0]
        normal = self.normals[0]
        positions = relative @ normal
        if np.any(np.linalg.norm(relative - positions[:, None] * normal, axis=1) > STACK_TOLERANCE_MM + 1e-10):
            raise UnsupportedGrid("tilted stack")
        gaps = np.diff(positions)
        if gaps.size and (not (np.all(gaps > 0) or np.all(gaps < 0)) or np.ptp(gaps) > STACK_TOLERANCE_MM + 1e-10):
            raise UnsupportedGrid("non-uniform slice spacing")
        return positions

    def volume_cm3(self, mask):
        """Integrate plane areas to adjacent midplanes along each local normal."""
        if not mask.any():
            return 0.
        if len(self.slices) == 1:
            thickness = single_plane_step(self.slices[0])
            if thickness is None:
                return None
        else:
            delta = np.diff(self.origins, axis=0)
            previous = np.vstack((delta[0], delta))
            following = np.vstack((delta, delta[-1]))
            thickness = (np.abs((previous * self.normals).sum(1)) +
                         np.abs((following * self.normals).sum(1))) / 2
        return float(np.sum(mask.sum((0, 1)) * self.areas * thickness) / 1000)

    def coordinate(self, k, axis):
        i, j = np.ogrid[:self.shape[0], :self.shape[1]]
        return (self.origins[k, axis] + i * self.columns[k, axis] + j * self.rows[k, axis])

    def clip(self, mask, reference, direction, landmark, offset_mm=0):
        axis, sign = DIRECTIONS[direction]
        if not reference.any():
            raise ValueError("empty reference plane")
        if landmark == "centroid":
            total = sum(self.coordinate(k, axis)[plane].sum()
                        for k, plane in enumerate(reference.transpose(2, 0, 1)) if plane.any())
            location = total / np.count_nonzero(reference)
        else:
            sense = DIRECTIONS[landmark][1]
            location = sense * max((sense * self.coordinate(k, axis)[plane]).max()
                                   for k, plane in enumerate(reference.transpose(2, 0, 1)) if plane.any())
        result = mask.copy()
        for k in range(mask.shape[2]):
            result[:, :, k] &= sign * (self.coordinate(k, axis) - location) >= offset_mm - 1e-9
        return result
