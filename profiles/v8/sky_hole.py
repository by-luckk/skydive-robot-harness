"""Find a selected large opening in a blue rack from the head RGB."""

import numpy as np

from sky_calibration import HEIGHT, WIDTH, pixel_to_xy, xy_to_pixel


def _openings(plate, click):
    """Trace non-plate islands with a four-neighbor boundary on the top face."""
    yy, xx = np.indices(plate.shape)
    near = (xx + 0.5 - click[0]) ** 2 + (yy + 0.5 - click[1]) ** 2 <= 7**2
    seen = np.zeros_like(plate)
    for y, x in zip(*np.nonzero(near & ~plate), strict=True):
        if seen[y, x]:
            continue
        stack = [(x, y)]
        seen[y, x] = True
        area, exterior, edges = 0, False, []
        while stack:
            i, j = stack.pop()
            area += 1
            if i in (0, plate.shape[1] - 1) or j in (0, plate.shape[0] - 1):
                exterior = True
                continue
            for k, l in ((i - 1, j), (i + 1, j), (i, j + 1), (i, j - 1)):
                if plate[l, k]:
                    edges.append(((i + k + 1) / 2, (j + l + 1) / 2))
                elif not seen[l, k]:
                    seen[l, k] = True
                    stack.append((k, l))
        # Require more support than the little interstitial pinholes.
        if not exterior and area >= 56:
            yield np.asarray(edges)


def hole(rgb, u, v, h):
    """Return (x, y) in table mm for a large visible hole at pixel (u, v).

    Pass native 640x480 uint8 head RGB and an estimate of the blue top face's
    height above the table in mm. The plate must be horizontal and the entire
    mouth visible. The fit does not measure depth or detect occupancy.
    """
    image = np.asarray(rgb)
    if (
        image.shape != (HEIGHT, WIDTH, 3)
        or image.dtype != np.uint8
        or not (0 <= u < WIDTH and 0 <= v < HEIGHT and 0 <= h <= 380)
    ):
        raise ValueError("Invalid RGB image, pixel or plane")
    x, y = int(u), int(v)
    origin = np.array([max(0, x - 20), max(0, y - 20)])
    crop = image[origin[1] : y + 21, origin[0] : x + 21].astype(np.int16)
    r, g, b = crop.transpose(2, 0, 1)
    blue = (b - r > 40) & (g - r > 20) & (b > 175)
    if blue.sum() < 60:
        raise ValueError("No blue rack")
    # A dark blue band inside the aperture is the far inner wall. Including
    # this band in the void fits the *top* lip instead of the lower exit,
    # which is displaced in the oblique view.
    plate = blue & (g > 0.85 * np.percentile(g[blue], 75))
    candidates = []
    for edge in _openings(plate, [u, v] - origin):
        # A circle in the horizontal plane projects to an ellipse. Rectify
        # the edge itself before fitting a circle and checking roundness.
        xy = np.array([pixel_to_xy(a, b, h) for a, b in edge + origin])
        center = xy.mean(axis=0)
        delta = xy - center
        update, _, rank, _ = np.linalg.lstsq(
            2 * delta, np.sum(delta**2, axis=1), rcond=None
        )
        if rank < 2:
            continue
        center += update
        distances = np.linalg.norm(xy - center, axis=1)
        if distances.std() > 0.12 * distances.mean():
            continue
        error = np.linalg.norm(np.subtract(xy_to_pixel(*center, h), [u, v]))
        if error < 7:
            candidates.append((error, tuple(map(float, center))))
    if not candidates:
        raise ValueError("No fully visible large opening near this pixel")
    return min(candidates)[1]
