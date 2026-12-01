"""RGB image normalization for OpenCV-style arrays."""

import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform_cv(input_size):
    return T.Compose([
        T.ToTensor(),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
