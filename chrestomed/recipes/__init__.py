"""Preparations: how a prepared image is made from its original items.

A recipe is a function `(items, args) -> bytes`: `items` are the bytes of the original items of one
row of `data/origins/<key>.jsonl.gz`, in the order listed there, and `args` are that row's arguments.
The result must have the SHA-256 that names the prepared image, so every recipe repeats the original
preparation exactly, including the order of its steps. Encoded bytes depend on the image library:
use the Pillow version pinned in `requirements.txt`.

The recipes here are shared by most sources. A source with a preparation of its own (a drawn box, an
outline, an intensity stretch) has a module in this folder that registers its recipes, and its
readers if its files have a format of their own.
"""

import importlib
import io
import pkgutil

from PIL import Image

SIDE = 512
RECIPES = {}


def recipe(name):
    def register(fn):
        RECIPES[name] = fn
        return fn
    return register


def opened(data):
    return Image.open(io.BytesIO(data))


def shrunk(image):
    """RGB, reduced with LANCZOS so that the longer side is 512 pixels; smaller images keep their size."""
    image = image.convert("RGB")
    scale = SIDE / max(image.size)
    if scale < 1:
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)
    return image


def thumb(image):
    """RGB, reduced in place by `Image.thumbnail` to fit 512 by 512."""
    canvas = image.convert("RGB")
    canvas.thumbnail((SIDE, SIDE), Image.Resampling.LANCZOS)
    return canvas


def jpeg(image, quality=92):
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=quality)
    return out.getvalue()


def png(image):
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


@recipe("copy")
def copy(items, args):
    """The file as distributed."""
    return items[0]


@recipe("shrink_jpeg")
def shrink_jpeg(items, args):
    """`shrunk`, then JPEG at `quality` (default 92). `passes: 2` decodes the result and encodes it again."""
    quality = args.get("quality", 92)
    data = jpeg(shrunk(opened(items[0])), quality)
    for _ in range(args.get("passes", 1) - 1):
        data = jpeg(shrunk(opened(data)), quality)
    return data


@recipe("thumb_jpeg")
def thumb_jpeg(items, args):
    return jpeg(thumb(opened(items[0])), args["quality"])


@recipe("thumb_png")
def thumb_png(items, args):
    return png(thumb(opened(items[0])))


for module in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{module.name}")
