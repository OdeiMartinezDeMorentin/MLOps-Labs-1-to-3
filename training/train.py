"""Transfer learning training script with MLflow tracking on Oxford-IIIT Pet."""

import os
from pathlib import Path
import random
from typing import Any, Optional

import click
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from mlflow.models import infer_signature
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SUPPORTED_MODELS = (
    "mobilenet_v2",
    "mobilenet_v3_small",
    "resnet18",
    "efficientnet_b0",
)


class ImageNetNormalize(nn.Module):
    """Normalization layer embedded in the model to avoid training-serving skew."""

    def __init__(
        self,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
    ) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize tensor expected in [0, 1]."""
        return (x - self.mean) / self.std


def set_seed(seed: int) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def configure_mlflow() -> tuple[str, str]:
    """Configure MLflow tracking/registry URIs and experiment from environment."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)

    registry_uri = os.environ.get("MLFLOW_REGISTRY_URI")
    if registry_uri:
        mlflow.set_registry_uri(registry_uri)

    experiment_name = os.environ.get("MLFLOW_EXPERIMENT_NAME", "oxford-pets-classifier")
    mlflow.set_experiment(experiment_name)
    model_name = os.environ.get("MLFLOW_MODEL_NAME", "oxford_pets_classifier")
    return experiment_name, model_name


def build_model(architecture: str, num_classes: int, seed: int) -> nn.Module:
    """Build a pretrained backbone with frozen weights and a new classifier head."""
    set_seed(seed)
    if architecture == "mobilenet_v2":
        backbone = models.mobilenet_v2(weights="IMAGENET1K_V1")
        for param in backbone.features.parameters():
            param.requires_grad = False
        in_features = backbone.classifier[1].in_features
        backbone.classifier[1] = nn.Linear(in_features, num_classes)
    elif architecture == "mobilenet_v3_small":
        backbone = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
        for param in backbone.features.parameters():
            param.requires_grad = False
        in_features = backbone.classifier[3].in_features
        backbone.classifier[3] = nn.Linear(in_features, num_classes)
    elif architecture == "resnet18":
        backbone = models.resnet18(weights="IMAGENET1K_V1")
        for param in backbone.parameters():
            param.requires_grad = False
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, num_classes)
    elif architecture == "efficientnet_b0":
        backbone = models.efficientnet_b0(weights="IMAGENET1K_V1")
        for param in backbone.features.parameters():
            param.requires_grad = False
        in_features = backbone.classifier[1].in_features
        backbone.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(
            f"Unsupported architecture '{architecture}'. Choose from {SUPPORTED_MODELS}."
        )

    return nn.Sequential(ImageNetNormalize(), backbone)


def get_eval_transform() -> transforms.Compose:
    """Return deterministic resize + [0, 1] tensor transform (normalization is in model)."""
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]
    )


def get_dataloaders(
    data_dir: str,
    batch_size: int,
    val_split: float = 0.2,
    seed: int = 42,
    num_workers: int = 4,
) -> tuple[DataLoader, DataLoader, list[str]]:
    """Load Oxford-IIIT Pet trainval split and divide into reproducible train/val loaders."""
    transform = get_eval_transform()
    full_dataset = datasets.OxfordIIITPet(
        root=data_dir,
        split="trainval",
        target_types="category",
        transform=transform,
        download=True,
    )
    classes = list(full_dataset.classes)

    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        full_dataset, [train_size, val_size], generator=generator
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, classes


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Compute average loss and accuracy on a DataLoader."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def save_training_curves(history: dict[str, list[float]], output_path: Path) -> Path:
    """Plot and save loss and accuracy curves to a PNG file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.set_title("Loss per Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="Train Accuracy")
    ax2.plot(epochs, history["val_acc"], label="Val Accuracy")
    ax2.set_title("Accuracy per Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def train_one_run(
    architecture: str,
    lr: float,
    batch_size: int,
    epochs: int,
    seed: int = 42,
    val_split: float = 0.2,
    data_dir: str = "data",
    run_name: Optional[str] = None,
    register: bool = True,
    nested: bool = False,
    trial: Optional[Any] = None,
) -> dict[str, Any]:
    """Train a transfer learning model and log everything to MLflow."""
    _, model_name = configure_mlflow()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, classes = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        val_split=val_split,
        seed=seed,
    )
    model = build_model(architecture, num_classes=len(classes), seed=seed).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )

    if run_name is None:
        run_name = f"{architecture}_lr{lr:.0e}_bs{batch_size}_ep{epochs}"

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_acc = 0.0

    with mlflow.start_run(run_name=run_name, nested=nested) as active_run:
        mlflow.log_params(
            {
                "architecture": architecture,
                "learning_rate": lr,
                "batch_size": batch_size,
                "epochs": epochs,
                "seed": seed,
                "val_split": val_split,
                "dataset": "OxfordIIITPet",
                "num_classes": len(classes),
                "optimizer": "Adam",
                "device": str(device),
            }
        )
        mlflow.log_dict({"classes": classes}, "classes.json")

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            for images, labels in train_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * images.size(0)
                correct += (outputs.argmax(dim=1) == labels).sum().item()
                total += labels.size(0)

            train_loss = running_loss / total
            train_acc = correct / total
            val_loss, val_acc = _evaluate(model, val_loader, criterion, device)
            best_val_acc = max(best_val_acc, val_acc)

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_acc,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                },
                step=epoch,
            )
            click.echo(
                f"[{run_name}] Epoch {epoch}/{epochs} - "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

            if trial is not None:
                import optuna

                trial.report(val_acc, step=epoch)
                if trial.should_prune():
                    mlflow.set_tag("trial_status", "pruned")
                    raise optuna.TrialPruned()

        mlflow.log_metric("best_val_accuracy", best_val_acc)
        curve_path = save_training_curves(
            history, Path("plots") / f"{run_name}_curves.png"
        )
        mlflow.log_artifact(str(curve_path), artifact_path="plots")

        if register:
            model_cpu = model.to("cpu").eval()
            input_example = np.zeros((1, 3, 224, 224), dtype=np.float32)
            with torch.no_grad():
                example_output = model_cpu(torch.from_numpy(input_example)).numpy()
            signature = infer_signature(input_example, example_output)
            mlflow.pytorch.log_model(
                pytorch_model=model_cpu,
                artifact_path="model",
                registered_model_name=model_name,
                signature=signature,
                input_example=input_example,
                serialization_format="pickle",
            )
            mlflow.set_tag("registered", "true")

        return {
            "run_id": active_run.info.run_id,
            "val_accuracy": history["val_acc"][-1],
            "best_val_accuracy": best_val_acc,
        }


@click.command()
@click.option(
    "--architecture",
    type=click.Choice(SUPPORTED_MODELS),
    default="mobilenet_v2",
    show_default=True,
)
@click.option("--lr", type=float, default=1e-3, show_default=True)
@click.option("--batch-size", type=int, default=32, show_default=True)
@click.option("--epochs", type=int, default=3, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--data-dir", type=str, default="data", show_default=True)
@click.option("--register/--no-register", default=True, show_default=True)
def main(
    architecture: str,
    lr: float,
    batch_size: int,
    epochs: int,
    seed: int,
    data_dir: str,
    register: bool,
) -> None:
    """Train a single transfer learning run and log it to MLflow."""
    result = train_one_run(
        architecture=architecture,
        lr=lr,
        batch_size=batch_size,
        epochs=epochs,
        seed=seed,
        data_dir=data_dir,
        register=register,
    )
    click.echo(
        f"Finished run {result['run_id']} with val_acc={result['val_accuracy']:.4f}"
    )


if __name__ == "__main__":  # pragma: no cover
    main()  # pylint: disable=no-value-for-parameter
