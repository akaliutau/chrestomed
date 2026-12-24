"""Masks in the compressed run-length form of COCO annotation files.

A `segmentation` of that form is `{"size": [rows, columns], "counts": text}`. The text holds the
lengths of alternating runs of 0 and 1 down the columns of the mask, each as a little-endian number
in groups of five bits, and from the fourth run on as the difference from the run two places before.
`mask` decodes it as the reference implementation does, with no dependency beyond NumPy.
"""

import numpy as np


def mask(segmentation):
    """The mask as an array of 0 and 1 with shape (rows, columns)."""
    height, width = segmentation["size"]
    text, runs, position = segmentation["counts"].encode(), [], 0
    while position < len(text):
        value, shift, more = 0, 0, True
        while more:
            group = text[position] - 48
            value |= (group & 0x1F) << shift
            more = bool(group & 0x20)
            position += 1
            shift += 5
            if not more and group & 0x10:
                value |= -1 << shift
        if len(runs) > 2:
            value += runs[-2]
        runs.append(value)
    return np.repeat(np.arange(len(runs), dtype=np.uint8) % 2, runs).reshape(width, height).T


def union(segmentations):
    """The union of several masks of one size."""
    total = mask(segmentations[0])
    for segmentation in segmentations[1:]:
        total = total | mask(segmentation)
    return total
