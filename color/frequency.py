"""RGB frequency helpers for image arrays."""

import numpy as np


def most_frequent_rgb(image_array):
    pixels = image_array.reshape(-1, image_array.shape[-1])
    unique_pixels, counts = np.unique(pixels, axis=0, return_counts=True)
    most_frequent_index = np.argmax(counts)
    return unique_pixels[most_frequent_index], counts[most_frequent_index]


def most_frequent_rgb_fast(image_array):
    flattened = image_array.reshape(-1, 3).astype(np.int64)
    rgb_ints = flattened[:, 0] * (256 ** 2) + flattened[:, 1] * 256 + flattened[:, 2]
    counts = np.bincount(rgb_ints)
    most_frequent_index = np.argmax(counts)
    r = (most_frequent_index // (256 ** 2)) % 256
    g = (most_frequent_index // 256) % 256
    b = most_frequent_index % 256
    return int(r), int(g), int(b)
