"""Fill rectangular regions in an image array."""


def mask_area(image_array, coords, color):
    for coord in coords:
        x1, y1, x2, y2 = coord
        image_array[y1:y2, x1:x2] = color
    return image_array
