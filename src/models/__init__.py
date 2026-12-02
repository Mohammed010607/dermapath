"""Model factory: builds the right segmentation model from its config name."""

from src.models.unet import UNet


class ModelFactory:
    @staticmethod
    def create(name: str, in_channels: int = 3, out_channels: int = 1, img_size: int = 224):
        name = name.lower()
        if name == "unet":
            return UNet(in_channels=in_channels, out_channels=out_channels)

        if name == "transunet":
            from src.models.transunet import build_transunet
            return build_transunet(img_size=img_size, num_classes=out_channels)

        if name == "swin_unet":
            from src.models.swin_unet import build_swin_unet
            return build_swin_unet(img_size=img_size, num_classes=out_channels)

        raise ValueError(
            f"Unknown model name: {name!r}. Expected one of: unet, transunet, swin_unet."
        )