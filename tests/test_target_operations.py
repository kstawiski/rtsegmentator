"""Synthetic geometry and morphology with independent centre-based expectations."""
from types import SimpleNamespace

import numpy as np
import pytest

from target_engine.geometry import Grid, UnsupportedGrid
from target_engine.operations import apply, contract, expand


def synthetic_grid(iop=(1, 0, 0, 0, 1, 0), gaps=None, tilt=0):
    col, row = np.array(iop).reshape(2, 3)
    normal = np.cross(col, row)
    z = np.arange(-4, 5) * 2.5 if gaps is None else gaps
    return Grid([SimpleNamespace(Columns=15, Rows=13, ImageOrientationPatient=iop,
                                 ImagePositionPatient=normal * h + tilt * col * h,
                                 PixelSpacing=[1.5, .75]) for h in z])


@pytest.mark.parametrize("iop", [(1, 0, 0, 0, 1, 0), (.8, 0, .6, 0, 1, 0)])
@pytest.mark.parametrize("isotropic", [True, False])
def test_synthetic_ellipsoid(iop, isotropic):
    grid = synthetic_grid(iop)
    seed = np.zeros(grid.shape, bool)
    seed[7, 6, 4] = True
    params = (dict(margin_mm=3.75) if isotropic else
              dict(left_mm=3, right_mm=1.5, posterior_mm=4.5, anterior_mm=3,
                   superior_mm=5, inferior_mm=2.5))
    expected = np.zeros_like(seed)
    col, row = np.array(iop).reshape(2, 3)
    for i, j, k in np.ndindex(seed.shape):
        x, y, z = .75*(i-7)*col + 1.5*(j-6)*row + 2.5*(k-4)*np.cross(col, row)
        if isotropic:
            value = (x*x+y*y+z*z) / 3.75**2
        else:
            value = (x/(3 if x >= 0 else 1.5))**2 + (y/(4.5 if y >= 0 else 3))**2
            value += (z/(5 if z >= 0 else 2.5))**2
        expected[i, j, k] = value <= 1 + 1e-12
    np.testing.assert_array_equal(expand(seed, grid, **params), expected)
    np.testing.assert_array_equal(contract(~seed, grid, **params), ~np.flip(expected))
    assert seed.sum() == 1


def test_synthetic_spacing():
    for grid in (synthetic_grid(gaps=[0, 2, 4.011]), synthetic_grid(tilt=.1)):
        with pytest.raises(UnsupportedGrid):
            expand(np.ones(grid.shape, bool), grid, margin_mm=3)
    grid = synthetic_grid(gaps=[0, 2, 4.005])
    mask = np.zeros(grid.shape, bool)
    mask[3, 3, 1] = True
    assert expand(mask, grid, margin_mm=2)[3, 3].tolist() == [True, True, False]
    assert grid.volume_cm3(mask) == pytest.approx(2.0025*1.5*.75/1000)


def test_synthetic_planes_and_zero_radii():
    grid = synthetic_grid()
    mask = np.ones(grid.shape, bool)
    ref = np.zeros_like(mask)
    ref[7, 6, 4:6] = True
    side = apply("split_side", [mask, ref], grid, {"side": "left"})
    assert side[7:].all() and not side[:7].any()
    clip = grid.clip(mask, ref, "inferior", "superior", 2.5)
    assert clip[:, :, :5].all() and not clip[:, :, 5:].any()
    result = expand(ref, grid, left_mm=1.5, right_mm=0, superior_mm=0,
                    inferior_mm=0, anterior_mm=0, posterior_mm=0)
    assert result.sum() == 6 and result[7:10, 6, 4:6].all()
    assert contract(mask, grid, margin_mm=2).all()


def test_synthetic_morphology():
    grid = synthetic_grid()
    seed = np.zeros(grid.shape, bool)
    seed[2:8, 2:9, 3:6] = True
    wall = apply("wall", [seed], grid, {"thickness_mm": 1.5})
    expected = seed.copy()
    expected[4:6, 3:8, 3:6] = False
    np.testing.assert_array_equal(wall, expected)
    solid = seed.copy()
    seed[4, 4, 3:6] = False
    np.testing.assert_array_equal(apply("fill_holes", [seed], grid, {"mode": "slice"}), solid)
    np.testing.assert_array_equal(apply("fill_holes", [seed], grid, {"mode": "3d"}), seed)
    seed[4, 4, 3] = seed[4, 4, 5] = True
    np.testing.assert_array_equal(apply("fill_holes", [seed], grid, {"mode": "3d"}), solid)
    other = np.zeros_like(seed)
    other[10, 3, 4] = True
    both = seed | other
    np.testing.assert_array_equal(apply("keep_largest_component", [both], grid, {}), seed)
    np.testing.assert_array_equal(apply("keep_components_touching", [both, np.roll(other, 1, 0)],
                                        grid, {}), other)
    assert not apply("intersection", [seed, other], grid, {}).any()


def test_synthetic_hull():
    grid = synthetic_grid()
    a = np.zeros(grid.shape, bool)
    b = np.zeros_like(a)
    a[1, 1, 2:5] = True
    a[5, 1, 2:4] = True
    b[1, 4, 2] = True
    hull = apply("slicewise_hull", [a, b], grid, {})
    assert hull[2, 3, 2] and not hull[3, 3, 2]
    assert hull[:, :, 3].sum() == 5 and hull[:, :, 4].sum() == 1
    with pytest.raises(UnsupportedGrid):
        apply("slicewise_hull", [a], synthetic_grid((1, 0, 0, 0, 0, 1)), {})


@pytest.mark.parametrize("iop, reverse", [
    ((1, 0, 0, 0, 1, 0), False), ((-1, 0, 0, 0, 1, 0), False),
    ((-1, 0, 0, 0, -1, 0), False), ((1, 0, 0, 0, 1, 0), True)])
def test_synthetic_contract_faces(iop, reverse):
    grid = synthetic_grid(iop, gaps=np.arange(9) * (-2.5 if reverse else 2.5))
    box = np.zeros(grid.shape, bool)
    box[2:-2, 2:-2, 1:-1] = True
    xyz = np.stack([np.stack([grid.coordinate(k, a) for a in range(3)], -1)
                    for k in range(9)], axis=2)
    names = ["left_mm", "posterior_mm", "superior_mm", "right_mm", "anterior_mm", "inferior_mm"]
    for n, name in enumerate(names):
        axis = n % 3
        radius = (1.5, 3, 5)[axis]
        params = {name: radius}
        position = xyz[..., axis] * (1 if n < 3 else -1)
        expected = box & (position <= position[box].max() - radius)
        np.testing.assert_array_equal(contract(box, grid, **params), expected)

    radii = np.array([2.25, 3, 5, .75, 1.5, 2.5])
    expected = box.copy()
    background = xyz[~box]
    for index in zip(*np.nonzero(box)):
        delta = background - xyz[index]
        scaled = delta / np.where(delta > 0, radii[:3], radii[3:])
        expected[index] = np.all(np.sum(scaled**2, axis=1) > 1 + 1e-12)
    np.testing.assert_array_equal(contract(box, grid, **dict(zip(names, radii))), expected)


@pytest.mark.parametrize("angle", [15, 30])
@pytest.mark.parametrize("count", [10, 50])
def test_synthetic_rounded_stack(angle, count):
    theta = np.radians(angle)
    iop = np.array([np.cos(theta), 0, np.sin(theta), 0, 1, 0])
    exact = synthetic_grid(iop, gaps=np.arange(count)*2.5)
    rounded = Grid([SimpleNamespace(Columns=15, Rows=13, PixelSpacing=[1.5, .75],
                                    ImageOrientationPatient=iop.round(6),
                                    ImagePositionPatient=origin.round(6)) for origin in exact.origins])
    mask = np.zeros(exact.shape, bool)
    mask[7, 6, count//2] = True
    original = expand(mask, exact, margin_mm=5.2)
    actual = expand(mask, rounded, margin_mm=5.2)
    assert np.count_nonzero(original ^ actual) <= 1


def test_synthetic_lateral_shift():
    grid = synthetic_grid(gaps=[0, 2, 4])
    grid.origins[1:, 0] = [.01, -.01]
    seed = np.zeros(grid.shape, bool)
    seed[7, 6, 1] = True
    for params in (dict(margin_mm=2.135), dict(left_mm=2.135, right_mm=2.135,
                   anterior_mm=1, posterior_mm=1, superior_mm=2.135, inferior_mm=2.135)):
        result = expand(seed, grid, **params)
        assert result[8, 6, 2] and not result[6, 6, 2]
    with pytest.raises(UnsupportedGrid, match="tilted"):
        expand(seed, synthetic_grid(gaps=[0, 2, 4], tilt=.0026), margin_mm=3)


@pytest.mark.parametrize("flip", [False, True])
def test_synthetic_rotated_tie(flip):
    iop = np.array([.6, .8, 0, -.8, .6, 0])
    origin = [.1, .1, 0]
    mask = np.zeros((15, 15, 1), bool)
    mask[4, 3, 0] = mask[8, 6, 0] = True
    if flip:
        origin = origin + 14*iop[:3] + 14*iop[3:]
        iop = -iop
        mask = mask[::-1, ::-1]
    grid = Grid([SimpleNamespace(Columns=15, Rows=15, PixelSpacing=[1, 1],
                                 ImageOrientationPatient=iop, ImagePositionPatient=origin)])
    kept = apply("keep_largest_component", [mask], grid, {})
    assert kept.sum() == 1
    centre = [grid.coordinate(0, a)[kept[:, :, 0]].item() for a in range(3)]
    np.testing.assert_allclose(centre, [.1, 5.1, 0])


@pytest.mark.parametrize("thickness", [0, 1.5, 3.25])
def test_synthetic_wall_volume(thickness):
    grid = synthetic_grid()
    mask = np.zeros(grid.shape, bool)
    mask[:9, 2:11, :] = True
    mask[4, 5, 4] = False
    spacing = [.75, 1.5, 2.5]
    background = np.argwhere(~mask) * spacing
    expected = np.zeros_like(mask)
    for index in np.argwhere(mask):
        distance = np.linalg.norm(background - index*spacing, axis=1)
        expected[tuple(index)] = np.any(distance <= thickness)
    actual = apply("wall", [mask], grid, {"thickness_mm": thickness})
    np.testing.assert_array_equal(actual, expected)


def test_synthetic_volume_cm3():
    single = synthetic_grid(gaps=[0])
    mask = np.zeros(single.shape, bool)
    mask[1:4, 1:5, 0] = True
    assert single.volume_cm3(mask) is None
    single.slices[0].SliceThickness = 3.5
    assert single.volume_cm3(mask) == pytest.approx(12*.75*1.5*3.5/1000)
    for grid in (synthetic_grid(gaps=[6, 4, 2, 0]),
                 synthetic_grid((.8, 0, .6, 0, 1, 0), gaps=[0, 2, 4, 6])):
        mask = np.zeros(grid.shape, bool)
        mask[1:4, 1:5, :3] = True
        mask[4, 5, 3] = True
        assert grid.volume_cm3(mask) == pytest.approx(37*.75*1.5*2/1000)


def test_invalid_stack_positions():
    grid = synthetic_grid()
    grid.slices[2].PixelSpacing = [1.4, .75]
    with pytest.raises(UnsupportedGrid, match="varying in-plane"):
        expand(np.ones(grid.shape, bool), Grid(grid.slices), margin_mm=1)
    grid = synthetic_grid(gaps=[0, 2, 1])
    with pytest.raises(UnsupportedGrid, match="non-uniform"):
        expand(np.ones(grid.shape, bool), grid, margin_mm=1)
