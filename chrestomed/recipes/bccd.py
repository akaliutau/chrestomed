"""BCCD blood smear images with one cell marked by a box.

The image is reduced like every other source (`shrunk`). `args["bbox"]` is the cell's box as the
export annotates it, `[x, y, width, height]` in pixels of the original image. It is scaled by the
reduced width over the original width, each value is rounded, and the box is drawn on the reduced
image as a green rectangle two pixels wide. The result is saved as JPEG at quality 92.
"""

from PIL import ImageDraw

from . import jpeg, opened, recipe, shrunk

GREEN = (0, 255, 0)


@recipe("bccd_boxed")
def boxed(items, args):
    original = opened(items[0])
    image = shrunk(original)
    scale = image.width / original.width
    x, y, w, h = (round(value * scale) for value in args["bbox"])
    ImageDraw.Draw(image).rectangle([x, y, x + w, y + h], outline=GREEN, width=2)
    return jpeg(image)
