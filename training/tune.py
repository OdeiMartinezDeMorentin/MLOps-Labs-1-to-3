"""Hyperparameter optimization with Optuna and nested MLflow runs."""

from pathlib import Path

import click
import mlflow
import optuna

from training.train import configure_mlflow, train_one_run


@click.command()
@click.option("--n-trials", type=int, default=6, show_default=True)
@click.option("--epochs", type=int, default=3, show_default=True)
@click.option("--best-epochs", type=int, default=5, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--data-dir", type=str, default="data", show_default=True)
def main(
    n_trials: int,
    epochs: int,
    best_epochs: int,
    seed: int,
    data_dir: str,
) -> None:
    """Run an Optuna study logged as nested MLflow runs and register the best model."""
    configure_mlflow()

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        study_name=f"oxford_pets_optuna_seed{seed}",
    )

    with mlflow.start_run(run_name=f"optuna_study_seed{seed}"):
        mlflow.log_params(
            {
                "search_architectures": "mobilenet_v2,mobilenet_v3_small,resnet18",
                "search_lr_range": "1e-4..5e-3 (log)",
                "search_batch_sizes": "32,64",
                "sampler": "TPESampler",
                "pruner": "MedianPruner",
                "n_trials": n_trials,
                "trial_epochs": epochs,
                "best_epochs": best_epochs,
                "seed": seed,
            }
        )

        def objective(trial: optuna.Trial) -> float:
            architecture = trial.suggest_categorical(
                "architecture", ["mobilenet_v2", "mobilenet_v3_small", "resnet18"]
            )
            lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
            batch_size = trial.suggest_categorical("batch_size", [32, 64])

            result = train_one_run(
                architecture=architecture,
                lr=lr,
                batch_size=batch_size,
                epochs=epochs,
                seed=seed,
                data_dir=data_dir,
                run_name=f"trial_{trial.number}_{architecture}",
                register=False,
                nested=True,
                trial=trial,
            )
            return float(result["val_accuracy"])

        study.optimize(objective, n_trials=n_trials)

        trials_df = study.trials_dataframe()
        results_dir = Path("results")
        results_dir.mkdir(parents=True, exist_ok=True)
        trials_csv = results_dir / f"optuna_trials_seed{seed}.csv"
        trials_df.to_csv(trials_csv, index=False)
        mlflow.log_artifact(str(trials_csv), artifact_path="optuna")

        pruned_count = len(
            [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
        )
        complete_count = len(
            [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        )
        mlflow.log_metrics(
            {
                "best_trial_val_accuracy": float(study.best_value),
                "n_complete_trials": float(complete_count),
                "n_pruned_trials": float(pruned_count),
            }
        )
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})

        click.echo(
            f"Best trial params: {study.best_params} (val_acc={study.best_value:.4f})"
        )
        click.echo("Retraining best configuration with more epochs and registering...")

        best_result = train_one_run(
            architecture=study.best_params["architecture"],
            lr=study.best_params["lr"],
            batch_size=study.best_params["batch_size"],
            epochs=best_epochs,
            seed=seed,
            data_dir=data_dir,
            run_name=f"best_{study.best_params['architecture']}_ep{best_epochs}",
            register=True,
            nested=True,
        )
        mlflow.log_metric("best_retrained_val_accuracy", best_result["val_accuracy"])
        click.echo(
            f"Registered best model run={best_result['run_id']} "
            f"val_acc={best_result['val_accuracy']:.4f}"
        )


if __name__ == "__main__":  # pragma: no cover
    main()  # pylint: disable=no-value-for-parameter
