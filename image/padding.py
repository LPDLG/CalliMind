"""Resize an image and center it on a white canvas."""

from PIL import Image, ImageOps


def resize_and_pad(image, input_size):
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    width, height = image.size
    if width <= 0 or height <= 0 or input_size <= 0:
        raise ValueError('image and target dimensions must be positive')
    scale_factor = min(input_size / width, input_size / height)
    new_width = max(1, round(width * scale_factor))
    new_height = max(1, round(height * scale_factor))
    image = image.resize((new_width, new_height))
    return ImageOps.expand(image, border=(
        (input_size - new_width) // 2,
        (input_size - new_height) // 2,
        (input_size - new_width + 1) // 2,
        (input_size - new_height + 1) // 2,
    ), fill=(255, 255, 255))
