"This code reads ISIC images as well as mask pairs"

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

class ISICDataset(Dataset):
    def __init__(self, root: str, split: str, transform = None):
        self.image_dir = Path(root) / split / "images"
        self.mask_dir = Path(root) / split / "masks"
        self.ids = sorted(p.stem for p in self.image_dir.glob("*.png"))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict:
        image_id = self.ids[index]
        image = Image.open(self.image_dir / f"{image_id}.png").convert("RGB")
        mask_file = self.mask_dir / f"{image_id}_segmentation.png"
        if not mask_file.exists():
            mask_file = self.mask_dir / f"{image_id}.png"
        mask = Image.open(mask_file).convert("L")
        sample = {"image": image, "label": mask, "id": image_id}
        if self.transform is not None:
            sample = self.transform(sample)
        return sample