"""Image loading helpers for PIL and OpenCV inputs."""

import cv2
import numpy as np
import torch
from PIL import Image

from .cv_transforms import build_transform_cv
from .tiling import dynamic_preprocess
from .transforms import build_transform


def load_image(image_file, input_size=448, max_num=12):
    image = Image.open(image_file).convert('RGB') if isinstance(image_file, str) else image_file
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size,
                                use_thumbnail=True, max_num=max_num)
    return torch.stack([transform(image) for image in images])


def load_image_cv(image_file, input_size=448):
    if isinstance(image_file, str):
        image = cv2.cvtColor(cv2.imread(image_file), cv2.COLOR_BGR2RGB)
    elif isinstance(image_file, Image.Image):
        image = np.array(image_file)
    else:
        image = image_file
    return build_transform_cv(input_size=input_size)(image)
