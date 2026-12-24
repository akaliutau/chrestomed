"""Dresden Surgical Anatomy Dataset: a frame on a square black canvas, plain or with its organ outlined.

A frame is prepared in two passes, and both encodings are part of the result. Pass one reduces the
frame to 512 pixels on its longer side with LANCZOS and stores it as JPEG at quality 92; the organ
mask is reduced to the same size with NEAREST. Pass two decodes that JPEG, centres it on a black
square canvas and encodes it again as JPEG at quality 92. For the outlined image the border of the
mask (its 5-pixel dilation minus its 5-pixel erosion) is painted red on the canvas before the second
encoding.

    dsad_frame     items: frame          the frame on its canvas
    dsad_outline   items: frame, mask    the same with the border of the organ mask in red
"""

from PIL import Image, ImageChops, ImageFilter

from . import SIDE, jpeg, opened, recipe

RED = (255, 0, 0)


def reduced(image, resample):
    scale = SIDE / max(image.size)
    return image.resize((round(image.width * scale), round(image.height * scale)), resample)


def squared(image, fill):
    """The image centred on a square canvas."""
    side = max(image.size)
    canvas = Image.new(image.mode, (side, side), fill)
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas


def canvas(frame):
    """Pass one, then the decoded JPEG of pass one on its black square."""
    first = jpeg(reduced(opened(frame).convert("RGB"), Image.LANCZOS))
    return squared(opened(first).convert("RGB"), (0, 0, 0))


def border(mask, width):
    """Pixels on the border of a binary mask, as a mask."""
    return ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(width)), mask.filter(ImageFilter.MinFilter(width)))


@recipe("dsad_frame")
def dsad_frame(items, args):
    return jpeg(canvas(items[0]))


@recipe("dsad_outline")
def dsad_outline(items, args):
    image = canvas(items[0])
    mask = squared(reduced(opened(items[1]).convert("L"), Image.NEAREST), 0).point(lambda v: 255 if v else 0)
    return jpeg(Image.composite(Image.new("RGB", image.size, RED), image, border(mask, 5)))
