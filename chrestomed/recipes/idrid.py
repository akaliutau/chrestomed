"""IDRiD fundus photographs with the lesions of one type marked from their segmentation mask.

A row has two items: the photograph and the mask of one lesion type (`args["lesion"]` names it).
The photograph is reduced like every other source (`shrunk`). The mask is made binary (any non-zero
pixel), reduced to the size of the photograph with a box filter and made binary again, so a lesion
of a few pixels survives the reduction. `idrid_shaded` blends red into the photograph at 45% inside
the mask. `idrid_outlined` paints the border of the mask in solid red; the border is the mask's
3-pixel maximum minus its 3-pixel minimum. The result is saved as JPEG at quality 92.
"""

from PIL import Image, ImageChops, ImageFilter

from . import jpeg, opened, recipe, shrunk

RED = (255, 0, 0)


def binary(mask):
    return mask.point(lambda value: 255 if value else 0)


def parts(items):
    """The reduced photograph and the lesion mask at its size."""
    image = shrunk(opened(items[0]))
    return image, binary(binary(opened(items[1]).convert("L")).resize(image.size, Image.BOX))


def outline(mask, width=3):
    """Pixels on the border of a binary mask, as a mask."""
    return ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(width)), mask.filter(ImageFilter.MinFilter(width)))


def painted(image, mask, alpha):
    """The image with red laid over the mask's pixels at the given opacity."""
    return Image.composite(Image.blend(image, Image.new("RGB", image.size, RED), alpha), image, mask)


@recipe("idrid_shaded")
def shaded(items, args):
    image, mask = parts(items)
    return jpeg(painted(image, mask, 0.45))


@recipe("idrid_outlined")
def outlined(items, args):
    image, mask = parts(items)
    return jpeg(painted(image, outline(mask), 1.0))
