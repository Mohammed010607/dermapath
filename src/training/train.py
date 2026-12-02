import csv
import time
from pathlib import Path
import torch
from torch.amp import autocast, GradScaler
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from src.utils.config import ConfigLoader
from src.utils.seeding import set_seed
from src.utils.device import get_device
from src.datasets.isic import ISICDataset
from src.datasets.transforms import Transforms
from src.models import ModelFactory
from src.training.losses import DiceBCELoss
from src.evaluation.metrics import dice_coefficient


class Trainer:
    def __init__(self, config_path: str, seed: int | None = None):
        self.config = ConfigLoader.load(config_path)
        self.seed = seed if seed is not None else self.config["seed"]
        set_seed(self.seed)
        self.device = get_device()
        tcfg = self.config["training"]
        self.epochs = tcfg["epochs"]
        self.amp = tcfg["amp"] and self.device.type == "cuda"

        # --- data ---
        root = self.config["data"]["root"]
        workers = self.config["data"]["num_workers"]
        batch = tcfg["batch_size"]
        train_ds = ISICDataset(root, "train", transform=Transforms(self.config, train=True))
        val_ds = ISICDataset(root, "val", transform=Transforms(self.config, train=False))
        self.train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=workers)
        self.val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=workers)

        # --- model (+ pretrained for the transformers) ---
        mcfg = self.config["model"]
        self.model = ModelFactory.create(
            mcfg["name"], mcfg["in_channels"], mcfg["out_channels"],
            self.config["preprocessing"]["img_size"],
        ).to(self.device)
        self._load_pretrained()

        # --- loss, optimiser, schedule, amp ---
        self.criterion = DiceBCELoss()
        self.optimizer = Adam(self.model.parameters(), lr=tcfg["learning_rate"],
                              weight_decay=tcfg["weight_decay"])
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.epochs)
        self.scaler = GradScaler("cuda", enabled=self.amp)

        # --- early stopping + logging (namespaced by seed) ---
        self.patience = tcfg["early_stopping"]["patience"]
        self.ckpt_dir = Path("checkpoints") / mcfg["name"] / f"seed{self.seed}"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        results = Path("results"); results.mkdir(parents=True, exist_ok=True)
        self.log_path = results / f"{mcfg['name']}_seed{self.seed}_metrics.csv"

    def _load_pretrained(self):
        mcfg = self.config["model"]
        path = mcfg.get("pretrained")
        if not path:
            return
        path = Path(path)
        if not path.exists():
            print(f"pretrained not found ({path}); using random init")
            return
        if mcfg["name"].lower() == "transunet":
            import numpy as np
            self.model.load_from(np.load(str(path)))
        elif mcfg["name"].lower() == "swin_unet":
            from src.models.swin_unet import load_swin_pretrained
            load_swin_pretrained(self.model, path)
        print(f"loaded pretrained weights: {path}")

    def train_one_epoch(self):
        self.model.train()
        running = 0.0
        for batch in self.train_loader:
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)
            self.optimizer.zero_grad()
            with autocast("cuda", enabled=self.amp):
                loss = self.criterion(self.model(images), labels)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            running += loss.item()
        return running / len(self.train_loader)

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        running_loss = running_dice = 0.0
        for batch in self.val_loader:
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)
            with autocast("cuda", enabled=self.amp):
                logits = self.model(images)
                loss = self.criterion(logits, labels)
            running_loss += loss.item()
            running_dice += dice_coefficient(logits, labels).mean().item()
        n = len(self.val_loader)
        return running_loss / n, running_dice / n

    def fit(self):
        print(f"Training {self.config['model']['name']} (seed {self.seed}) on {self.device}, up to {self.epochs} epochs")
        best_dice, no_improve = 0.0, 0
        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "val_dsc", "lr", "epoch_time_s"])
            for epoch in range(1, self.epochs + 1):
                t0 = time.time()
                train_loss = self.train_one_epoch()
                val_loss, val_dice = self.validate()
                lr = self.optimizer.param_groups[0]["lr"]
                self.scheduler.step()
                dt = time.time() - t0
                writer.writerow([epoch, f"{train_loss:.4f}", f"{val_loss:.4f}",
                                 f"{val_dice:.4f}", f"{lr:.2e}", f"{dt:.1f}"])
                f.flush()
                print(f"Epoch {epoch:3d}/{self.epochs} | train {train_loss:.4f} | "
                      f"val {val_loss:.4f} | val_dsc {val_dice:.4f} | lr {lr:.2e} | {dt:.1f}s")
                if val_dice > best_dice:
                    best_dice, no_improve = val_dice, 0
                    torch.save(self.model.state_dict(), self.ckpt_dir / "best.pt")
                    print(f"  -> new best val_dsc {best_dice:.4f}; saved")
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        print(f"Early stopping: no improvement for {self.patience} epochs.")
                        break
        print(f"Done. Best val Dice: {best_dice:.4f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    Trainer(args.config, seed=args.seed).fit()