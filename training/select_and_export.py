"""Select the best registered MLflow model, evaluate on test, and export to ONNX."""

import json
from pathlib import Path
import time

import click
import mlflow
from mlflow import MlflowClient
import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from training.train import configure_mlflow, get_eval_transform


def evaluate_test_set(
    model: torch.nn.Module, data_dir: str, batch_size: int = 64
) -> float:
    """Evaluate the selected model once on the official Oxford-IIIT Pet test split."""
    test_dataset = datasets.OxfordIIITPet(
        root=data_dir,
        split="test",
        target_types="category",
        transform=get_eval_transform(),
        download=True,
    )
    loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total


@click.command()
@click.option("--data-dir", type=str, default="data", show_default=True)
@click.option("--output-dir", type=str, default="model", show_default=True)
def main(data_dir: str, output_dir: str) -> None:
    """Select the best registered version, evaluate on test, export ONNX and metadata."""
    _, model_name = configure_mlflow()
    client = MlflowClient()

    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise RuntimeError(f"No registered model versions found for '{model_name}'.")

    best_version = None
    best_val_acc = -1.0
    best_metrics: dict[str, float] = {}

    for mv in versions:
        run = client.get_run(mv.run_id)
        metrics = run.data.metrics
        val_acc = metrics.get("val_accuracy", metrics.get("best_val_accuracy", -1.0))
        click.echo(
            f"Found version={mv.version} run_id={mv.run_id} val_accuracy={val_acc:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_version = mv
            best_metrics = dict(metrics)

    if best_version is None:
        raise RuntimeError("Could not select a best model version.")

    click.echo(
        f"Selected version {best_version.version} (val_accuracy={best_val_acc:.4f})"
    )

    model = mlflow.pytorch.load_model(f"runs:/{best_version.run_id}/model")
    model = model.to("cpu")
    model.eval()

    test_acc = evaluate_test_set(model, data_dir=data_dir)
    click.echo(f"Official test_accuracy={test_acc:.4f}")
    client.log_metric(best_version.run_id, "test_accuracy", test_acc)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"

    dummy_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy_input,),
        str(onnx_path),
        opset_version=18,
        external_data=False,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    # Validate numerical equivalence between PyTorch and ONNX Runtime
    with torch.no_grad():
        pt_output = model(dummy_input).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_output = session.run(None, {input_name: dummy_input.numpy()})[0]
    np.testing.assert_allclose(pt_output, ort_output, rtol=1e-3, atol=1e-4)
    click.echo(
        "ONNX numerical equivalence verified with numpy.testing.assert_allclose."
    )

    # Measure production metrics (size & single-image latency)
    onnx_size_mb = onnx_path.stat().st_size / (1024 * 1024)
    t0 = time.perf_counter()
    for _ in range(10):
        session.run(None, {input_name: dummy_input.numpy()})
    latency_ms = ((time.perf_counter() - t0) / 10) * 1000
    client.log_metric(best_version.run_id, "onnx_size_mb", onnx_size_mb)
    client.log_metric(best_version.run_id, "onnx_latency_ms", latency_ms)

    # Download class labels artifact and save locally
    local_classes_file = mlflow.artifacts.download_artifacts(
        run_id=best_version.run_id, artifact_path="classes.json"
    )
    with open(local_classes_file, "r", encoding="utf-8") as src:
        classes_payload = json.load(src)
    classes_path = out_dir / "classes.json"
    with open(classes_path, "w", encoding="utf-8") as dst:
        json.dump(classes_payload, dst, indent=2)

    # Assign champion alias and write metadata.json
    client.set_registered_model_alias(model_name, "champion", best_version.version)

    metadata = {
        "registered_model": model_name,
        "alias": "champion",
        "version": str(best_version.version),
        "run_id": best_version.run_id,
        "metrics": {
            "val_accuracy": best_val_acc,
            "test_accuracy": test_acc,
            "onnx_size_mb": round(onnx_size_mb, 3),
            "onnx_latency_ms": round(latency_ms, 3),
            "train_accuracy": best_metrics.get("train_accuracy"),
        },
    }
    metadata_path = out_dir / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as meta_f:
        json.dump(metadata, meta_f, indent=2)

    click.echo(f"Exported model, classes, and metadata to {out_dir}/")


if __name__ == "__main__":  # pragma: no cover
    main()  # pylint: disable=no-value-for-parameter
