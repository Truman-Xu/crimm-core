"""Small geometric building blocks, vectorized over the leading axes."""

import numpy as np


def unit(vectors) -> np.ndarray:
    """Vectors scaled to length 1; a zero vector stays zero."""
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, length, out=np.zeros_like(vectors), where=length > 1e-9)


def perpendicular(vectors) -> np.ndarray:
    """A unit vector at right angles to each vector."""
    axis = np.eye(3)[np.argmin(np.abs(vectors), axis=-1)]
    return unit(np.cross(vectors, axis))


def place(a, b, c, distance, angle, dihedral) -> np.ndarray:
    """The point d with |cd| = distance, angle b-c-d and dihedral a-b-c-d, in degrees.

    If a, b and c lie on a line the dihedral is measured from an arbitrary plane.
    """
    a, b, c = (np.asarray(p, float) for p in (a, b, c))
    angle, dihedral = np.radians(angle), np.radians(dihedral)
    along = unit(c - b)
    normal = np.cross(b - a, along)
    flat = np.linalg.norm(normal, axis=-1, keepdims=True) < 1e-6
    normal = np.where(flat, perpendicular(along), unit(normal))
    inward = np.cross(normal, along)

    def scaled(factor, vector):
        return np.asarray(factor)[..., None] * vector

    return c + scaled(distance, 1) * (
        -scaled(np.cos(angle), along)
        + scaled(np.sin(angle) * np.cos(dihedral), inward)
        + scaled(np.sin(angle) * np.sin(dihedral), normal)
    )


def dihedral(a, b, c, d) -> np.ndarray:
    """The dihedral angle a-b-c-d in degrees, from -180 to 180."""
    axis = unit(c - b)
    u, v = np.cross(b - a, axis), np.cross(axis, d - c)
    return np.degrees(np.arctan2(np.sum(np.cross(u, v) * axis, -1), np.sum(u * v, -1)))


def handedness(center, i, j, k) -> np.ndarray:
    """The signed volume spanned by three neighbours of an atom; it changes sign on
    reflection and is 0 if they lie in a plane with the atom."""
    return np.sum(np.cross(i - center, j - center) * (k - center), axis=-1)


def rotation_about(axis, degrees) -> np.ndarray:
    """The matrix that rotates column vectors about an axis through the origin."""
    x, y, z = unit(np.asarray(axis, float))
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    t = np.radians(degrees)
    return np.eye(3) + np.sin(t) * cross + (1 - np.cos(t)) * cross @ cross


def superpose(moving, fixed, weights) -> tuple[np.ndarray, np.ndarray]:
    """The rotation R and translation t that best bring `moving` onto `fixed`, for use as
    `moving @ R.T + t`."""
    weights = weights / weights.sum()
    from_, to = weights @ moving, weights @ fixed
    u, _, vt = np.linalg.svd((moving - from_).T @ ((fixed - to) * weights[:, None]))
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
    rotation = (u @ flip @ vt).T
    return rotation, to - rotation @ from_


def spread(points) -> float:
    """How far points are from lying on one line, in Angstrom."""
    if len(points) < 3:
        return 0.0
    return float(np.linalg.svd(points - points.mean(0), compute_uv=False)[1])
