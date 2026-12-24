"""Endoscapes frames: a reduced frame with an overlay of annotated regions, encoded twice.

The original items are a frame (JPEG, 854 by 480) and the annotation file of its split, in which the
regions named by `objects` are run-length masks of the size of the frame. Both encodings are part of
the result. Pass one reduces the frame to 512 pixels on its longer side with LANCZOS and stores it
as JPEG at quality 92. Pass two decodes that JPEG, paints the union of the masks, reduced to the
size of the image with BOX, in `colour`, and stores the image again as JPEG at quality 92. `style`
sets how the union is painted:

    solid         the region in full colour
    translucent   the region at 54% opacity
    outline       the 5-pixel dilation of the region minus its 5-pixel erosion, in full colour

    endoscapes_overlay   items: frame, annotation file   args: objects, style, colour
"""

import json

import numpy as np
from PIL import Image, ImageFilter

from . import jpeg, opened, recipe, shrunk
from .coco_rle import union


@recipe("endoscapes_overlay")
def overlay(items, args):
    canvas = opened(jpeg(shrunk(opened(items[0])))).convert("RGB")
    regions = {a["id"]: a["segmentation"] for a in json.loads(items[1])["annotations"] if "segmentation" in a}
    alpha = Image.fromarray(union([regions[i] for i in args["objects"]]) * 255).resize(canvas.size, Image.Resampling.BOX)
    if args["style"] == "outline":
        grown = np.asarray(alpha.filter(ImageFilter.MaxFilter(5)))
        worn = np.asarray(alpha.filter(ImageFilter.MinFilter(5)))
        alpha = Image.fromarray(grown - worn)
    elif args["style"] == "translucent":
        alpha = alpha.point(lambda v: round(.54 * v))
    elif args["style"] != "solid":
        raise ValueError(f"unknown style {args['style']}")
    canvas.paste(tuple(args["colour"]), (0, 0, *canvas.size), alpha)
    return jpeg(canvas)
