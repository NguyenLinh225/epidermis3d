"""The differentiation axis: height above a fitted basal surface."""
import numpy as np


def _design(y, x, order):
    return np.stack([y**i * x**j for i in range(order + 1) for j in range(order + 1 - i)], -1)


class BasalSurface:
    """Smooth polynomial surface z(y, x), um, under the lowest layer of nuclei.

    The surface is fitted to the undersides of nuclei. Nuclei that sit above it
    (suprabasal) are progressively ignored, so only the lowest layer defines it.
    `apical` says where the tissue surface is: "low" when plane 0 is apical.
    """

    def __init__(self, order=2, apical="low", tol=2.0, n_iter=30):
        self.order, self.tol, self.n_iter = order, tol, n_iter
        self.sign = {"low": 1.0, "high": -1.0}[apical]

    def fit(self, y, x, z_under):
        y, x = np.asarray(y, float), np.asarray(x, float)
        d = self.sign * np.asarray(z_under, float)      # larger = deeper
        self.scale = max(np.ptp(y), np.ptp(x), 1.0)
        self.origin = (y.mean(), x.mean())
        A = self._A(y, x)
        keep = np.ones(len(d), bool)
        for _ in range(self.n_iter):
            coef, *_ = np.linalg.lstsq(A[keep], d[keep], rcond=None)
            new = d - A @ coef > -self.tol              # drop what lies above
            if new.sum() < 2 * A.shape[1]:
                raise ValueError("Too few basal nuclei to fit the surface.")
            if (new == keep).all():
                break
            keep = new
        self.coef, self.support = coef, keep
        self.rmse = float(np.sqrt(np.mean((d - A @ coef)[keep] ** 2)))
        return self

    def _A(self, y, x):
        return _design((y - self.origin[0]) / self.scale, (x - self.origin[1]) / self.scale,
                       self.order)

    def depth(self, y, x):
        """z of the surface, um, in stack coordinates."""
        return self.sign * (self._A(np.asarray(y, float), np.asarray(x, float)) @ self.coef)

    def height(self, z, y, x):
        """Distance above the surface along its local normal, um (negative = dermal side)."""
        y, x = np.asarray(y, float), np.asarray(x, float)
        e = 0.5
        gy = (self.depth(y + e, x) - self.depth(y - e, x)) / (2 * e)
        gx = (self.depth(y, x + e) - self.depth(y, x - e)) / (2 * e)
        return self.sign * (self.depth(y, x) - z) / np.sqrt(1 + gy**2 + gx**2)


def collagen_depth(img, voxel, tile=4.0, apical="low"):
    """Depth (um) at which dermal collagen (second harmonic) starts, tile by tile.

    In each `tile` um square the mean signal is followed from the tissue surface
    down; the interface is where it first reaches half of its rise and stays there.
    Returns tile centres y, x and depth z. Independent of the nuclei, so it can
    be used to check `BasalSurface`.
    """
    dz, dy, dx = voxel
    ny, nx = int(tile / dy), int(tile / dx)
    vol = img if apical == "low" else img[::-1]
    nz, h, w = vol.shape
    H, W = h // ny, w // nx
    prof = vol[:, :H * ny, :W * nx].reshape(nz, H, ny, W, nx).mean((2, 4))
    base = np.median(prof[:nz // 3], 0)
    half = base + 0.5 * (prof.max(0) - base)
    above = prof >= half
    peak = prof.argmax(0)
    z = np.full((H, W), np.nan)
    for i in range(H):
        for j in range(W):
            k = peak[i, j]
            while k > 0 and above[k - 1, i, j]:
                k -= 1
            if k > 0:
                a, b = prof[k - 1, i, j], prof[k, i, j]
                z[i, j] = k - 1 + (half[i, j] - a) / (b - a)
    if apical == "high":
        z = nz - 1 - z
    yy, xx = np.mgrid[:H, :W]
    ok = np.isfinite(z)
    return ((yy + 0.5) * ny * dy)[ok], ((xx + 0.5) * nx * dx)[ok], (z * dz)[ok]
