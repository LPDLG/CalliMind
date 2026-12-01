"""Conversion between nested and flat box coordinates."""


def coord_transform(box, return_4=True):
    if return_4:
        return [box[0][0], box[0][1], box[1][0], box[1][1]]
    return [[box[0], box[1]], [box[2], box[3]]]
