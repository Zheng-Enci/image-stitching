import cv2, toml
import torch
import numpy


def change_imread_image_to_tensor(imread_image: cv2.imread) -> torch.tensor:
    imread_image = imread_image.astype(dtype = numpy.float32)
    imread_image = (imread_image / 127.5) - 1.0
    imread_image = numpy.transpose(imread_image, [2, 0, 1])
    imread_image_tensor = torch.tensor(imread_image).unsqueeze(0)

    return imread_image_tensor

def get_config() -> dict:
    with open('config.toml', 'r') as config_file:
        config = toml.load(config_file)
    return config

if __name__ == '__main__':
    pass