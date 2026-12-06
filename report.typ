#set page(paper: "a4", margin: 2.2cm)
#set text(font: "New Computer Modern", size: 11pt, lang: "en")
#set heading(numbering: "1.")

#align(center)[
  #text(size: 18pt, weight: "bold")[MLOps Project Report: Labs 1, 2, and 3] \
  #v(0.3em)
  #text(size: 11pt)[Odei Martinez de Morentin]
]

#v(1em)

= Links and Deployment

- GitHub Repository: #link("https://github.com/OdeiMartinezDeMorentin/MLOps-Labs-1-to-3")
- Git Tags: lab1, lab2, lab3
- Deployed API (Modal): #link("https://odeimardemor--image-classifier-api-serve.us-east.modal.run")
- Deployed GUI (Modal): #link("https://odeimardemor--image-classifier-gui-ui.us-east.modal.run")
- Remote MLflow Server (Databricks): #link("https://dbc-547c3955-feaf.cloud.databricks.com/ml/experiments/2781003439728016")

= Testing Logic

The project has automated tests for all components using pytest, all of whom remain insaid of the /tests directory:

- Logic (test_logic.py): Tests image resizing, grayscale conversion, rotation, loading/saving in memory, and the ONNX classifier (preprocessing shape, value range [0, 1], valid class output, and error handling). It also checks that model.onnx, classes.json, and metadata.json exist.
- CLI (test_cli.py): Uses Click CliRunner to test all commands (classes, predict, resize, grayscale, rotate) and error cases like missing or corrupted files.
- API (test_api.py): Uses FastAPI TestClient as a context manager (with TestClient(app) as client) so the lifespan runs and loads the ONNX model once at startup. It tests /, /health, /classes, /predict, /resize, /grayscale, and /rotate.
- GUI (test_gui.py): Mocks requests.post to test how the Gradio interface sends images to /predict and handles API errors, timeouts, and missing files.

Before every deployment, the CI/CD pipeline runs black --check, pylint (using .pylintrc to ignore training libraries), and pytest with a minimum coverage of 90% (currently 100% across 66 tests). It also builds the Docker image and runs a smoke test against /health.

= Experiments Conducted and Logged Artifacts

We trained image classifiers on the Oxford-IIIT Pet dataset (37 dog and cat breeds) using transfer learning. The official trainval partition was split 80/20 into training and validation sets, and the official test partition was kept separate for the final evaluation. We fixed the random seeds (42) for Python, NumPy, and PyTorch before creating each model so that the initial weights of the new classifier head and the data splits were reproducible.

All images were resized to 224x224 and scaled to [0, 1]. Instead of normalizing images in the data loader and again in the API, we placed the ImageNet normalization as the first nn.Module layer inside nn.Sequential. Because this layer is exported inside the ONNX model, the production API only needs to resize and scale the image, which prevents training-serving skew.

During transfer learning, we froze the pretrained feature extractor (IMAGENET1K_V1 weights) and replaced only the final linear layer with 37 outputs. We used Cross-Entropy loss and the Adam optimizer, updating only the unfrozen classifier parameters. First, we ran a baseline experiment with mobilenet_v2 (lr=0.001, batch_size=32, 3 epochs), which reached val_accuracy = 0.8682. After that, we ran an Optuna search comparing mobilenet_v2, mobilenet_v3_small, and resnet18 with different learning rates and batch sizes.

In every MLflow run, we logged the following information:
- Parameters: architecture, learning rate, batch size, epochs, random seed, validation split, dataset name, number of classes, optimizer, and device (cuda).
- Metrics: train_loss, train_accuracy, val_loss, and val_accuracy at every epoch (step=epoch), plus best_val_accuracy. Logging per epoch lets us see learning progress in the MLflow UI.
- Artifacts (and why we chose them):
  - classes.json: A PyTorch or ONNX model only outputs numeric class indices (0 to 36). We logged the list of breed names so the export script can download it and the API can return real breed names.
  - Loss and accuracy curves (plots/\*.png): We saved a two-panel PNG chart for each run. This makes it easy to spot overfitting visually (for example, when training accuracy keeps rising while validation accuracy stops improving).
  - PyTorch model (model): Logged with serialization_format="pickle" (so eval() works cleanly when reloading) and with an input_example and signature (required by Databricks Unity Catalog).
  - Optuna trials table (optuna/\*.csv): In the parent study run, we logged study.trials_dataframe() as a CSV file to keep a full record of all completed and pruned trials.

= Hyperparameter Search with Optuna

We ran an Optuna study (6 trials, 3 epochs each) to maximize validation accuracy:
- Sampler: TPESampler(seed=42) for reproducible search.
- Pruner: MedianPruner (n_startup_trials=2, n_warmup_steps=1) to stop bad trials early.
- Search space: architecture in [mobilenet_v2, mobilenet_v3_small, resnet18], learning rate in [1e-4, 5e-3] (log scale), and batch_size in [32, 64].

Results:
- Total trials: 6 (4 completed, 2 pruned: trial 2 with mobilenet_v2 and trial 3 with resnet18 were pruned after epoch 1).
- Best trial: Trial 5 (mobilenet_v2, lr=0.00409, batch_size=32) with val_accuracy = 0.8668.
- We retrained this best configuration for 5 epochs in a nested run and registered it as Version 2 (val_accuracy = 0.8342 at epoch 5, showing some overfitting after epoch 3).

= Analysis in MLflow UI and Selected Model

// TODO: Add screenshots from Databricks MLflow UI here
#align(center)[
  #rect(stroke: (dash: "dashed"), inset: 12pt)[
    _Insert screenshots from Databricks MLflow UI here (comparison of runs, loss/accuracy curves, and registered model versions)._
  ]
]

We compared the two registered versions of workspace.default.oxford_pets_classifier:
- Version 1 (baseline mobilenet_v2, lr=0.001, batch_size=32, 3 epochs): val_accuracy = 0.8682.
- Version 2 (Optuna retrained mobilenet_v2, lr=0.00409, batch_size=32, 5 epochs): val_accuracy = 0.8342.

We selected Version 1 as the champion because it achieved higher validation accuracy and generalized better. We evaluated it once on the official test partition and obtained test_accuracy = 0.8694 (86.94%). Then we exported it to ONNX (opset 18, single file, 8.64 MB) and verified numerical equivalence with numpy.testing.assert_allclose. The average CPU inference latency is 6.20 ms.

= Deployment Architecture (CPU)

Both the FastAPI backend and the Gradio GUI are deployed as separate services on Modal. We kept CPU execution (CPUExecutionProvider) because MobileNetV2 takes only ~6 ms per image on CPU and does not require a paid GPU. PyTorch and MLflow are separated into the train dependency group, so the production Docker image only contains onnxruntime and stays small.