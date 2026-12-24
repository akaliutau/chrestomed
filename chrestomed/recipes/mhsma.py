"""MHSMA sperm images, which the hosting copy stores as nested lists of pixel values.

The item is the pixel values of one image as unsigned bytes, row by row (the `parquet` reader writes
a list cell this way with `"as": "uint8"`). `args["shape"]` is the shape of the stored array,
`[height, width]`. The array becomes a greyscale image, which is prepared like every other source
(`shrunk`) and saved as JPEG at quality 92.
"""

import numpy as np
from PIL import Image

from . import jpeg, recipe, shrunk


@recipe("mhsma_pixels")
def pixels(items, args):
    array = np.frombuffer(items[0], dtype=np.uint8).reshape(args["shape"])
    return jpeg(shrunk(Image.fromarray(array)))
