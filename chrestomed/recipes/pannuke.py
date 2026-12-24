"""PanNuke: one 256 by 256 field of a fold, with a ring around one nucleus.

The publisher distributes a fold as two NumPy arrays of 64-bit floats inside a zip archive: `images.npy`
(field, row, column, colour) and `masks.npy` (field, row, column, cell-type channel), in which every
nucleus of a channel has its own number. The original items of a prepared image are the row of its
field in the image array and one channel of the same row in the mask array, as raw little-endian
bytes; the reader `npy_in_zip` takes them out of the archive.

The field is cut to 0..255 and made 8-bit. The ring is the 7-pixel dilation of the nucleus numbered
`label` minus the nucleus itself, about 3 pixels wide outside its border, set to `colour` without
smoothing. The result is a PNG.

    pannuke_ring   items: field, mask channel   args: label, colour
"""

import zipfile

import numpy as np
from PIL import Image, ImageFilter

from ..containers import reader
from . import png, recipe

FIELD = (256, 256)


@reader("npy_in_zip")
def npy_in_zip(handle, locs):
    """`{"member": array file, "row": index on the first axis, "channel": optional index on the last axis}`.

    A member is deflated, so it is read as a stream up to the last row that is wanted.
    """
    by_member = {}
    for loc in locs:
        by_member.setdefault(loc["member"], {}).setdefault(loc["row"], []).append(loc)
    with zipfile.ZipFile(handle) as archive:
        for member, wanted in sorted(by_member.items()):
            with archive.open(member) as stream:
                header = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
                shape, fortran, dtype = header[np.lib.format.read_magic(stream)](stream)
                if fortran or dtype.hasobject:
                    raise ValueError(f"{member}: unsupported array layout")
                size = int(np.prod(shape[1:])) * dtype.itemsize
                for row in range(max(wanted) + 1):
                    data = stream.read(size)
                    for loc in wanted.get(row, ()):
                        if loc.get("channel") is None:
                            yield loc, data
                        else:
                            yield loc, np.frombuffer(data, dtype).reshape(shape[1:])[..., loc["channel"]].tobytes()


@recipe("pannuke_ring")
def ring(items, args):
    pixels = np.frombuffer(items[0], dtype="<f8").reshape(*FIELD, 3).clip(0, 255).astype("uint8")
    nucleus = np.frombuffer(items[1], dtype="<f8").reshape(FIELD) == args["label"]
    grown = np.asarray(Image.fromarray(nucleus.astype("uint8") * 255).filter(ImageFilter.MaxFilter(7))) > 0
    pixels[grown & ~nucleus] = args["colour"]
    return png(Image.fromarray(pixels))
