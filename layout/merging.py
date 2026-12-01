"""Merge vertically adjacent boxes with sufficient horizontal overlap."""

from geometry.intervals import distance_or_intersection, intersection_length


def union(p1, p2):
    [x1, y1], [x2, y2] = p1
    [x3, y3], [x4, y4] = p2
    return [[min(x1, x3), min(y1, y3)], [max(x2, x4), max(y2, y4)]]


def merge_boxes(boxes, thresx=0.7, thresy=2):
    boxes = sorted(boxes, key=lambda box: (box[0][1] + box[1][1]) / 2)
    for _ in range(10):
        previous_count = len(boxes)
        i = 0
        while i < len(boxes):
            j = 0
            while j < len(boxes):
                if i == j:
                    j += 1
                    continue
                mainbox, other = boxes[i], boxes[j]
                width = min(mainbox[1][0] - mainbox[0][0], other[1][0] - other[0][0])
                mean_height = ((mainbox[1][1] - mainbox[0][1]) +
                               (other[1][1] - other[0][1])) / 2
                if width <= 0 or mean_height <= 0:
                    j += 1
                    continue
                x_overlap = intersection_length(
                    mainbox[0][0], mainbox[1][0], other[0][0], other[1][0]
                ) / width
                y_distance = distance_or_intersection(
                    mainbox[0][1], mainbox[1][1], other[0][1], other[1][1]
                ) / mean_height
                if x_overlap > thresx and y_distance < thresy:
                    boxes[i] = union(mainbox, other)
                    boxes.pop(j)
                    if j < i:
                        i -= 1
                    continue
                j += 1
            i += 1
        if len(boxes) == previous_count:
            break
    return boxes
