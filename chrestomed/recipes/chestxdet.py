"""ChestX-Det: a chest film with one annotated finding marked on it.

The film is reduced as in `shrink_jpeg`. Its annotation record is a JSON object with `boxes` (corner
coordinates) and `polygons` (point lists), both on the 1024-pixel grid of the film; they are scaled
by the width of the reduced film over 1024. The finding at position `index` of the record is drawn
on the reduced film, which is then encoded once as JPEG at quality 92.

    chestxdet_box      a green rectangle, 2 pixels wide, on the box rounded to whole pixels
    chestxdet_region   the polygon filled with red at opacity 110 of 255

Items: the film, its annotation record. Arguments: `index`. The unmarked film is `shrink_jpeg`.
"""

import json

from PIL import Image, ImageDraw

from . import jpeg, opened, recipe, shrunk

GREEN, RED = (0, 255, 0), (255, 0, 0)


def box_of(corners, scale):
    """`[x, y, width, height]` in pixels of the reduced film."""
    x1, y1, x2, y2 = corners
    return [round(x1 * scale), round(y1 * scale), round((x2 - x1) * scale), round((y2 - y1) * scale)]


def polygon_of(points, scale):
    return [(px * scale, py * scale) for px, py in points]


def film(items):
    image = shrunk(opened(items[0]))
    return image, json.loads(items[1]), image.width / 1024


@recipe("chestxdet_box")
def chestxdet_box(items, args):
    image, record, scale = film(items)
    x, y, w, h = box_of(record["boxes"][args["index"]], scale)
    ImageDraw.Draw(image).rectangle([x, y, x + w, y + h], outline=GREEN, width=2)
    return jpeg(image)


@recipe("chestxdet_region")
def chestxdet_region(items, args):
    image, record, scale = film(items)
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).polygon(polygon_of(record["polygons"][args["index"]], scale), fill=RED + (110,))
    return jpeg(Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB"))
