"""PitVQA: frames inside an archive that is itself a member of the publisher's archive.

The publisher's file holds `images.zip` as a deflated member, so a frame cannot be read at a position
of the file. The reader `zip_in_zip` reads the inner archive once as a stream, entry by entry from
its local headers, and takes the wanted entries out. A frame (PNG, 224 by 224) is prepared with the
shared recipe `thumb_jpeg` at quality 94.
"""

import struct
import zipfile
import zlib

from ..containers import reader

# local file header: signature, flags, method, CRC-32, packed size, size, name length, extra length
HEADER = struct.Struct("<4s2xHH4xIIIHH")


def entries(stream, names):
    """`(name, bytes)` of the named entries of a zip archive that is read forward only."""
    left = set(names)
    while left:
        head = stream.read(HEADER.size)
        if len(head) < HEADER.size or head[:4] != b"PK\x03\x04":
            break  # the directory of the archive follows its last entry
        _, flags, method, crc, packed, size, name_length, extra_length = HEADER.unpack(head)
        name = stream.read(name_length).decode("utf-8" if flags & 0x800 else "cp437")
        stream.read(extra_length)
        if flags & 0x8 or method not in (0, 8) or 0xFFFFFFFF in (packed, size):
            raise ValueError(f"{name}: an entry without its size in the local header cannot be read forward")
        data = stream.read(packed)
        if name in left:
            left.discard(name)
            data = zlib.decompress(data, -15) if method == 8 else data
            if len(data) != size or zlib.crc32(data) != crc:
                raise ValueError(f"{name}: damaged entry")
            yield name, data
    if left:
        raise KeyError(f"{len(left)} entries are not in the inner archive, for example {sorted(left)[0]}")


@reader("zip_in_zip")
def zip_in_zip(handle, locs):
    """`{"outer": member that is a zip archive, "member": name inside it}`."""
    wanted = {}
    for loc in locs:
        wanted.setdefault(loc["outer"], {}).setdefault(loc["member"], []).append(loc)
    with zipfile.ZipFile(handle) as archive:
        for outer, members in sorted(wanted.items()):
            with archive.open(outer) as stream:
                for name, data in entries(stream, members):
                    for loc in members[name]:
                        yield loc, data
