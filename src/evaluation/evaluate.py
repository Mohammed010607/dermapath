import csv
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from src.utils.config import load_config
from src.utils.seeding import set_seed
from src.utils.device import get_device
from src.datasets.isic import ISICDataset
from src.datasets.transforms import eval_transform
from src.models.unet import UNet
from src.evaluation.metrics import compute_metrics, METRIC_FUNCTIONS

DATA_ROOT = "data"
CHECKPOINT_PATH = "checkpoints/unet/best.pt"
RESULTS_DIR = "results"
SPLIT = "val"

@torch.no_grad()
def evaluate():
    config = load_config("configs/base.yaml")
    set_seed(config["seed"])
    device = get_device()
    print(f"Using device: {device}")

    dataset = ISICDataset(DATA_ROOT, SPLIT, transform=eval_transform)
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=False)
    # --- rebuild the model and load the trained weights ---
    model = UNet(in_channels=3, out_channels=1).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()
    # --- run over every image, summing each metric ---
    totals = {name: 0.0 for name in METRIC_FUNCTIONS}
    n_images = 0
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        logits = model(images)
        scores = compute_metrics(logits, labels)        
        for name, value in scores.items():
            totals[name] += value.sum().item()           
        n_images += images.shape[0]
    # --- average and report ---
    averages = {name: totals[name] / n_images for name in totals}
    for name, value in averages.items():
        print(f"{name:16s}: {value:.4f}")
    # --- write the results table ---
    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    out_path = Path(RESULTS_DIR) / "summary_table.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + list(averages.keys()))
        writer.writerow(["unet"] + [f"{v:.4f}" for v in averages.values()])
    print(f"Saved {out_path}")


if __name__ == "__main__":
    evaluate()
