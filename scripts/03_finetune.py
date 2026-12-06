import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parent.parent
KRONOS_DIR = PROJECT_DIR / "Kronos"
FINETUNE_CSV_DIR = KRONOS_DIR / "finetune_csv"

sys.path.insert(0, str(KRONOS_DIR))
sys.path.insert(0, str(FINETUNE_CSV_DIR))

from model import Kronos, KronosTokenizer
from config_loader import CustomFinetuneConfig
from finetune_base_model import CustomKlineDataset


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(config: CustomFinetuneConfig) -> torch.device:
    device_cfg = config.loader.get_device_config()
    if device_cfg.get("use_cuda", False) and torch.cuda.is_available():
        return torch.device(f"cuda:{device_cfg.get('device_id', 0)}")
    if device_cfg.get("use_mps", True) and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_dataloaders(config: CustomFinetuneConfig):
    train_dataset = CustomKlineDataset(
        data_path=config.data_path,
        data_type="train",
        lookback_window=config.lookback_window,
        predict_window=config.predict_window,
        clip=config.clip,
        seed=config.seed,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
    )
    val_dataset = CustomKlineDataset(
        data_path=config.data_path,
        data_type="val",
        lookback_window=config.lookback_window,
        predict_window=config.predict_window,
        clip=config.clip,
        seed=config.seed + 1,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=False,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=False,
        drop_last=False,
    )
    return train_loader, val_loader, train_dataset, val_dataset


@torch.no_grad()
def evaluate_tokenizer(tokenizer, val_loader, device):
    tokenizer.eval()
    total_mse = 0.0
    total_mse_pre = 0.0
    total_samples = 0
    for batch_x, _ in val_loader:
        batch_x = batch_x.to(device)
        zs, _, _, _ = tokenizer(batch_x)
        z_pre, z = zs
        mse_all = F.mse_loss(z, batch_x).item()
        mse_pre = F.mse_loss(z_pre, batch_x).item()
        n = batch_x.size(0)
        total_mse += mse_all * n
        total_mse_pre += mse_pre * n
        total_samples += n
    return total_mse / total_samples, total_mse_pre / total_samples


def finetune_tokenizer(config: CustomFinetuneConfig, device: torch.device):
    print("\n" + "=" * 60)
    print("Phase 1: Fine-tuning KronosTokenizer")
    print("=" * 60)

    train_loader, val_loader, train_dataset, val_dataset = build_dataloaders(config)
    tokenizer = KronosTokenizer.from_pretrained(config.pretrained_tokenizer_path).to(device)

    init_val_mse, init_val_mse_pre = evaluate_tokenizer(tokenizer, val_loader, device)
    print(f"[Epoch 0 / Baseline] Val Recon MSE (all): {init_val_mse:.6f}, (pre): {init_val_mse_pre:.6f}")

    optimizer = torch.optim.AdamW(
        tokenizer.parameters(),
        lr=config.tokenizer_learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
        weight_decay=config.adam_weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.tokenizer_learning_rate,
        steps_per_epoch=len(train_loader),
        epochs=config.tokenizer_epochs,
        pct_start=0.05,
        div_factor=10,
    )

    save_dir = Path(config.tokenizer_save_path) / "best_model"
    save_dir.mkdir(parents=True, exist_ok=True)

    # Save baseline if no epoch improves upon it
    best_val_loss = init_val_mse
    tokenizer.save_pretrained(str(save_dir))
    best_epoch = 0

    history = [{
        "epoch": 0,
        "train_loss": None,
        "val_recon_mse": init_val_mse,
        "val_recon_mse_pre": init_val_mse_pre,
        "lr": 0.0,
        "epoch_time_s": 0.0,
    }]

    for epoch in range(config.tokenizer_epochs):
        t0 = time.time()
        tokenizer.train()
        train_dataset.set_epoch_seed(epoch * 10000)
        val_dataset.set_epoch_seed(0)

        running_loss = 0.0
        for batch_idx, (batch_x, _) in enumerate(train_loader):
            batch_x = batch_x.to(device)
            zs, bsq_loss, _, _ = tokenizer(batch_x)
            z_pre, z = zs
            recon_loss = F.mse_loss(z_pre, batch_x) + F.mse_loss(z, batch_x)
            loss = (recon_loss + bsq_loss) / 2.0

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tokenizer.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)
        val_mse, val_mse_pre = evaluate_tokenizer(tokenizer, val_loader, device)
        dt = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"[Tokenizer Epoch {epoch+1:02d}/{config.tokenizer_epochs}] "
            f"Train Loss: {avg_train_loss:.6f} | Val MSE: {val_mse:.6f} (pre: {val_mse_pre:.6f}) | "
            f"Time: {dt:.1f}s"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_recon_mse": val_mse,
            "val_recon_mse_pre": val_mse_pre,
            "lr": lr_now,
            "epoch_time_s": dt,
        })

        if val_mse < best_val_loss:
            best_val_loss = val_mse
            best_epoch = epoch + 1
            tokenizer.save_pretrained(str(save_dir))
            print(f"  -> Saved new best tokenizer (epoch {best_epoch}, val_mse={best_val_loss:.6f})")

    return {
        "best_epoch": best_epoch,
        "baseline_val_mse": init_val_mse,
        "best_val_mse": best_val_loss,
        "save_dir": str(save_dir),
        "history": history,
    }


@torch.no_grad()
def evaluate_predictor(model, tokenizer, val_loader, device):
    model.eval()
    tokenizer.eval()
    total_loss = 0.0
    total_s1 = 0.0
    total_s2 = 0.0
    n_batches = 0
    for batch_x, batch_x_stamp in val_loader:
        batch_x = batch_x.to(device)
        batch_x_stamp = batch_x_stamp.to(device)
        s1, s2 = tokenizer.encode(batch_x, half=True)
        logits = model(s1[:, :-1], s2[:, :-1], batch_x_stamp[:, :-1, :])
        loss, s1_loss, s2_loss = model.head.compute_loss(logits[0], logits[1], s1[:, 1:], s2[:, 1:])
        total_loss += loss.item()
        total_s1 += s1_loss.item()
        total_s2 += s2_loss.item()
        n_batches += 1
    return total_loss / n_batches, total_s1 / n_batches, total_s2 / n_batches


def finetune_predictor(config: CustomFinetuneConfig, device: torch.device):
    print("\n" + "=" * 60)
    print("Phase 2: Fine-tuning Kronos-small Predictor")
    print("=" * 60)

    train_loader, val_loader, train_dataset, val_dataset = build_dataloaders(config)
    tokenizer = KronosTokenizer.from_pretrained(config.finetuned_tokenizer_path).to(device)
    tokenizer.eval()
    for p in tokenizer.parameters():
        p.requires_grad = False

    model = Kronos.from_pretrained(config.pretrained_predictor_path).to(device)

    init_val_loss, init_s1, init_s2 = evaluate_predictor(model, tokenizer, val_loader, device)
    print(f"[Epoch 0 / Baseline] Val Loss: {init_val_loss:.6f} (s1: {init_s1:.4f}, s2: {init_s2:.4f})")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.predictor_learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
        weight_decay=config.adam_weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.predictor_learning_rate,
        steps_per_epoch=len(train_loader),
        epochs=config.basemodel_epochs,
        pct_start=0.05,
        div_factor=10,
    )

    save_dir = Path(config.basemodel_save_path) / "best_model"
    save_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = init_val_loss
    model.save_pretrained(str(save_dir))
    best_epoch = 0

    history = [{
        "epoch": 0,
        "train_loss": None,
        "val_loss": init_val_loss,
        "val_s1_loss": init_s1,
        "val_s2_loss": init_s2,
        "lr": 0.0,
        "epoch_time_s": 0.0,
    }]

    for epoch in range(config.basemodel_epochs):
        t0 = time.time()
        model.train()
        train_dataset.set_epoch_seed(epoch * 10000)
        val_dataset.set_epoch_seed(0)

        running_loss = 0.0
        for batch_idx, (batch_x, batch_x_stamp) in enumerate(train_loader):
            batch_x = batch_x.to(device)
            batch_x_stamp = batch_x_stamp.to(device)

            with torch.no_grad():
                s1, s2 = tokenizer.encode(batch_x, half=True)

            logits = model(s1[:, :-1], s2[:, :-1], batch_x_stamp[:, :-1, :])
            loss, _, _ = model.head.compute_loss(logits[0], logits[1], s1[:, 1:], s2[:, 1:])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)
        val_loss, val_s1, val_s2 = evaluate_predictor(model, tokenizer, val_loader, device)
        dt = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"[Predictor Epoch {epoch+1:02d}/{config.basemodel_epochs}] "
            f"Train Loss: {avg_train_loss:.6f} | Val Loss: {val_loss:.6f} (s1: {val_s1:.4f}, s2: {val_s2:.4f}) | "
            f"Time: {dt:.1f}s"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": val_loss,
            "val_s1_loss": val_s1,
            "val_s2_loss": val_s2,
            "lr": lr_now,
            "epoch_time_s": dt,
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            model.save_pretrained(str(save_dir))
            print(f"  -> Saved new best predictor (epoch {best_epoch}, val_loss={best_val_loss:.6f})")

    return {
        "best_epoch": best_epoch,
        "baseline_val_loss": init_val_loss,
        "best_val_loss": best_val_loss,
        "save_dir": str(save_dir),
        "history": history,
    }


def resolve_config_paths(config: CustomFinetuneConfig) -> CustomFinetuneConfig:
    """Resolve relative YAML paths against PROJECT_DIR so the script works from any working directory."""
    path_attrs = [
        "data_path",
        "pretrained_tokenizer_path",
        "pretrained_predictor_path",
        "base_save_path",
        "finetuned_tokenizer_path",
        "tokenizer_save_path",
        "tokenizer_best_model_path",
        "basemodel_save_path",
        "basemodel_best_model_path",
    ]
    for attr in path_attrs:
        val = getattr(config, attr, None)
        if isinstance(val, str) and val and not Path(val).is_absolute():
            setattr(config, attr, str((PROJECT_DIR / val).resolve()))
    return config


def main():
    config_path = str(PROJECT_DIR / "configs" / "aapl_1d_finetune.yaml")
    config = resolve_config_paths(CustomFinetuneConfig(config_path))
    set_seed(config.seed)
    device = select_device(config)
    print(f"Using device: {device}")
    config.print_config_summary()

    t_start = time.time()
    tok_summary = finetune_tokenizer(config, device)
    pred_summary = finetune_predictor(config, device)
    total_time = time.time() - t_start

    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "device": str(device),
        "total_training_time_s": total_time,
        "tokenizer": tok_summary,
        "predictor": pred_summary,
    }
    summary_path = results_dir / "training_history.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nTraining complete in {total_time:.1f}s. History saved to {summary_path}")


if __name__ == "__main__":
    main()
