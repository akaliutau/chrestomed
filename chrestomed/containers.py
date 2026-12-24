"""Readers that take one original item out of a file of a source copy.

An item is addressed by a locator: `{"kind": ..., "file": ..., ...}`. Every reader takes an open
binary file (local, or a remote one that reads by byte range) and the locators that point into it,
and yields `(locator, bytes)`. A source with a format of its own registers a reader next to its
recipe with `@reader("<kind>")`.

    file     the whole file
    zip      {"member": name} of a zip archive
    tar      {"member": name} of a tar archive, read in one pass
    parquet  {"row": index in the file, "column": name, "field": optional key of a struct cell}
    arrow    the same for an Arrow stream or file
    window   {"offset": first byte, "length": bytes}

A cell that is not bytes is written out with `"as"`: `uint8` turns nested lists into raw bytes.
"""

import http.client
import io
import tarfile
import time
import urllib.error
import urllib.request
import zipfile

READERS = {}


def reader(kind):
    def register(fn):
        READERS[kind] = fn
        return fn
    return register


def cell(value, loc):
    """The bytes of one table cell."""
    if loc.get("field") is not None:
        value = value[loc["field"]]
    if loc.get("as") == "uint8":
        import numpy as np

        return np.asarray(value, dtype=np.uint8).tobytes()
    if isinstance(value, str):
        return value.encode()
    return bytes(value)


@reader("file")
def whole(handle, locs):
    data = handle.read()
    for loc in locs:
        yield loc, data


@reader("window")
def window(handle, locs):
    for loc in sorted(locs, key=lambda x: x["offset"]):
        handle.seek(loc["offset"])
        yield loc, handle.read(loc["length"])


@reader("zip")
def zipped(handle, locs):
    with zipfile.ZipFile(handle) as archive:
        for loc in sorted(locs, key=lambda x: archive.getinfo(x["member"]).header_offset):
            yield loc, archive.read(loc["member"])


@reader("tar")
def tarred(handle, locs):
    wanted = {}
    for loc in locs:
        wanted.setdefault(loc["member"], []).append(loc)
    with tarfile.open(fileobj=handle, mode="r|*") as archive:
        for item in archive:
            if item.name in wanted:
                data = archive.extractfile(item).read()
                for loc in wanted.pop(item.name):
                    yield loc, data
            if not wanted:
                break


@reader("parquet")
def parquet(handle, locs):
    import pyarrow.parquet as pq

    table = pq.ParquetFile(handle)
    starts, total = [], 0
    for g in range(table.metadata.num_row_groups):
        starts.append(total)
        total += table.metadata.row_group(g).num_rows
    by_group = {}
    for loc in locs:
        g = max(i for i, s in enumerate(starts) if s <= loc["row"])
        by_group.setdefault((g, loc["column"]), []).append(loc)
    for (g, column), group in sorted(by_group.items()):
        rows = {}
        for loc in group:
            rows.setdefault(loc["row"] - starts[g], []).append(loc)
        seen = 0
        for batch in table.iter_batches(batch_size=64, row_groups=[g], columns=[column]):
            for offset in [r for r in rows if seen <= r < seen + batch.num_rows]:
                value = batch.column(0)[offset - seen].as_py()
                for loc in rows[offset]:
                    yield loc, cell(value, loc)
            seen += batch.num_rows
            if seen > max(rows):
                break


@reader("arrow")
def arrow(handle, locs):
    import pyarrow as pa

    data = handle.read()
    try:
        table = pa.ipc.open_stream(io.BytesIO(data)).read_all()
    except pa.ArrowInvalid:
        table = pa.ipc.open_file(io.BytesIO(data)).read_all()
    for loc in locs:
        yield loc, cell(table.column(loc["column"])[loc["row"]].as_py(), loc)


class RangeFile(io.RawIOBase):
    """A remote file that is read by HTTP byte range, in blocks that are kept.

    An address may redirect to a signed one that expires. The redirect target is used while the host
    accepts it and is resolved again from the first address when the host refuses it. The size comes
    from the answer to a one-byte range, because some hosts do not answer a size query. One read is
    one request, however many blocks it spans, and reads that run forward fetch further ahead.
    """

    REFUSED = (400, 401, 403, 404, 410)
    BUSY = (408, 429, 500, 502, 503, 504)

    def __init__(self, url, block=1 << 18, keep=64, ahead=32):
        self.origin, self.url, self.block, self.keep, self.ahead = url, url, block, keep, ahead
        self.pos, self.blocks, self.next, self.run = 0, {}, None, 1
        self.size = int(self.ranged(0, 0)[1].rsplit("/", 1)[1])

    def ask(self, address, first, last):
        request = urllib.request.Request(address, headers={"Range": f"bytes={first}-{last}", "User-Agent": "chrestomed"})
        with urllib.request.urlopen(request, timeout=120) as reply:
            if reply.status != 206 or not reply.headers["Content-Range"]:
                raise ValueError(f"{self.origin} does not serve byte ranges: fetch this source without --remote")
            data = reply.read()
            if len(data) != last - first + 1:
                raise ConnectionError("short answer")
            return reply.url, data, reply.headers["Content-Range"]

    def ranged(self, first, last, tries=5):
        """The bytes first..last and the Content-Range header of the answer."""
        for attempt in range(tries):
            for address in dict.fromkeys((self.url, self.origin)):
                try:
                    self.url, data, header = self.ask(address, first, last)
                    return data, header
                except urllib.error.HTTPError as error:
                    if error.code in self.REFUSED and address != self.origin:
                        continue  # the kept address has expired: resolve the first one again
                    if error.code not in self.BUSY or attempt == tries - 1:
                        raise
                except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError):
                    if attempt == tries - 1:
                        raise
                break
            time.sleep(2 ** attempt)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def load(self, first, last):
        """Fetch the blocks first..last that are not kept, in one request."""
        absent = [index for index in range(first, last + 1) if index not in self.blocks]
        if not absent:
            return
        low, high = absent[0], absent[-1]
        self.run = min(self.run * 2, self.ahead) if low == self.next else 1
        high = min(max(high, low + self.run - 1), (self.size - 1) // self.block)
        data = self.ranged(low * self.block, min(self.size, (high + 1) * self.block) - 1)[0]
        for index in range(low, high + 1):
            self.blocks[index] = data[(index - low) * self.block:(index - low + 1) * self.block]
        self.next = high + 1

    def read(self, size=-1):
        end = self.size if size is None or size < 0 else min(self.size, self.pos + size)
        if end <= self.pos:
            return b""
        first, last = self.pos // self.block, (end - 1) // self.block
        self.load(first, last)
        inside = self.pos - first * self.block
        data = b"".join(self.blocks[index] for index in range(first, last + 1))[inside:inside + end - self.pos]
        self.pos = end
        while len(self.blocks) > self.keep:
            self.blocks.pop(next(iter(self.blocks)))
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)
