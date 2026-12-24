"""Evaluate the best checkpoint and export multispectral segmentation results."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import torch

from train import create_logger, load_config, make_loader, run_epoch, select_device
from utils.experiment import build_experiment_model, experiment_dir
from utils.losses import build_loss
from utils.seed import seed_everything
from utils.visualize import PredictionWriter


def evaluate(config, checkpoint_path=None, split=None):
    split = split or config["evaluation"]["split"]
    checkpoint_path = Path(
        checkpoint_path or config["evaluation"]["checkpoint"] or experiment_dir(config) / "checkpoints" / "best.pth"
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = {**config, "model": checkpoint.get("config", {}).get("model", config["model"])}
    output = experiment_dir(config)
    seed_everything(config["training"]["seed"], config["training"]["deterministic"])
    device = select_device(config["training"]["device"])
    model = build_experiment_model(config, from_checkpoint=True).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    criterion = build_loss(config["loss"], config["dataset"]["out_channels"], config["dataset"]["ignore_index"]).to(
        device
    )
    loader = make_loader(config, split, device)
    run_name = f"{split}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    result_dir = output / "predictions" / run_name
    result_dir.mkdir(parents=True, exist_ok=False)
    logger = create_logger(output / "logs" / "evaluate.log")
    logger.info(
        "Evaluating %s on %d/%d %s samples using %s, checkpoint epoch %d",
        config["model"]["name"],
        len(loader.dataset),
        loader.dataset.official_split_size,
        split,
        device,
        checkpoint["epoch"],
    )
    prediction_writer = None
    if config["evaluation"]["save_predictions"]:
        prediction_writer = PredictionWriter(
            loader.dataset, result_dir, config["evaluation"], config["dataset"]["class_names"]
        )
    result = run_epoch(
        model, loader, criterion, device, config, description=f"Evaluate {split}", prediction_writer=prediction_writer
    )
    for row, name in zip(result["per_class"], config["dataset"]["class_names"]):
        row["class_name"] = name
    report = {
        "split": split,
        "model": config["model"]["name"],
        "samples": len(loader.dataset),
        "official_split_samples": loader.dataset.official_split_size,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": checkpoint["epoch"],
        "macro_absent_class_policy": config["metrics"]["absent_class_policy"],
        "ignore_index": config["dataset"]["ignore_index"],
        "loss_config": config["loss"],
        "saved_samples": prediction_writer.saved if prediction_writer else [],
        **result,
    }
    with (result_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    with (result_dir / "per_class.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["per_class"][0]))
        writer.writeheader()
        writer.writerows(result["per_class"])
    logger.info(
        "Loss %.6f | mIoU %.6f | mF1 %.6f | macro precision %.6f | macro recall %.6f",
        result["loss"],
        result["miou"],
        result["mf1"],
        result["precision"],
        result["recall"],
    )
    logger.info("Results saved to %s", result_dir)
    return result_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--model", help="Override model.name")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"))
    args = parser.parse_args()
    evaluate(load_config(args.config, args.model), args.checkpoint, args.split)


if __name__ == "__main__":
    main()
