"""Config-driven image/mask transforms (resize, augment, normalise)."""

import random
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


class Transforms:
    def __init__(self, config: dict, train: bool):
        pre = config["preprocessing"]
        aug = config["augmentation"]
        self.img_size = pre["img_size"]
        self.mean = pre["imagenet_mean"]
        self.std = pre["imagenet_std"]
        self.train = train
        self.flip_prob = aug["flip_prob"]
        self.rotate_prob = aug["rotate_prob"]
        self.rotate_deg = aug["rotate_deg"]

    def __call__(self, sample: dict) -> dict:
        size = (self.img_size, self.img_size)
        image = TF.resize(sample["image"], size)
        mask = TF.resize(sample["label"], size, interpolation=InterpolationMode.NEAREST)

        if self.train:
            if random.random() < self.flip_prob:
                image, mask = TF.hflip(image), TF.hflip(mask)
            if random.random() < self.flip_prob:
                image, mask = TF.vflip(image), TF.vflip(mask)
            if random.random() < self.rotate_prob:
                angle = random.uniform(-self.rotate_deg, self.rotate_deg)
                image = TF.rotate(image, angle)
                mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)

        image = TF.to_tensor(image)
        mask = TF.to_tensor(mask)
        image = TF.normalize(image, self.mean, self.std)
        sample["image"] = image
        sample["label"] = (mask > 0.5).float()
        return sample