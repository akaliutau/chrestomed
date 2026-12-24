"""CholecInstanceSeg frames: one instrument outlined on the frame, then reduced.

The original items are a frame (PNG, 854 by 480) and the annotation of one instrument, a JSON object
with a run-length mask of the size of the frame. The outline is drawn on the frame at its own size:
the 9-pixel dilation of the mask minus its 9-pixel erosion, painted in `colour` without smoothing.
The marked frame is then reduced to fit 512 by 512 with LANCZOS and stored once as JPEG at quality 94.

    cis_outline   items: frame, annotation   args: colour
"""

import json

import numpy as np
from PIL import Image, ImageFilter

from . import jpeg, opened, recipe, thumb
from .coco_rle import mask


@recipe("cis_outline")
def outline(items, args):
    frame = opened(items[0]).convert("RGB")
    solid = Image.fromarray(255 * mask(json.loads(items[1])["segmentation"]))
    grown = np.asarray(solid.filter(ImageFilter.MaxFilter(9)))
    worn = np.asarray(solid.filter(ImageFilter.MinFilter(9)))
    frame.paste(tuple(args["colour"]), (0, 0, *frame.size), Image.fromarray(grown - worn))
    return jpeg(thumb(frame), 94)
