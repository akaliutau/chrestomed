"""BBBC039 fluorescence fields: the 16-bit TIFF stretched to 8 bits, with rings around the counted nuclei.

The field is read as floating point and stretched linearly between its 1st and 99.95th percentile to
0..255, cut to 8 bits and made RGB. Each ring is every pixel whose squared distance from a centre is
between 6² and 9², set to the ring colour without smoothing. The centres (`[row, column]`) are given
in `args`: interior points of manually outlined nuclei, at least 38 pixels apart. The result is a PNG
of the size of the field.
"""

import numpy as np
from PIL import Image

from . import opened, png, recipe

RING = (0, 255, 80)


@recipe("bbbc039_rings")
def rings(items, args):
    field = np.asarray(opened(items[0]), dtype=float)
    low, high = np.percentile(field, [1, 99.95])
    stretched = Image.fromarray(np.clip((field - low) * 255 / (high - low), 0, 255).astype("uint8")).convert("RGB")
    rows, columns = np.indices(field.shape)
    pixels = np.asarray(stretched).copy()
    for y, x in args["centers"]:
        distance = (rows - y) ** 2 + (columns - x) ** 2
        pixels[(6 ** 2 <= distance) & (distance <= 9 ** 2)] = RING
    return png(Image.fromarray(pixels))
