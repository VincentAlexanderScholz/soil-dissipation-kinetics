# MIT License

# Copyright (c) 2026 Vincent-Alexander Scholz

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


from __future__ import annotations

import logging
import sys
import warnings
from collections.abc import Iterable
from pathlib import Path

import optuna
import rich_click as click
import torch
from lightning.pytorch import Trainer
from loguru import logger
from optuna.samplers import TPESampler

from kin.data import setup_datamodule
from kin.models import LitTimeCourseGIN, setup_callbacks, setup_loggers, setup_model_tc
from kin.utils import get_meta_data_dict, set_seed

torch.set_float32_matmul_precision("high")


warnings.filterwarnings("ignore", ".*dataloader.*")

# def setup_model(trial: optuna.Trial, kinetics: str, node_dim: int) -> LitTimeCourseGIN:
#     return LitTimeCourseGIN(
#         kinetics=kinetics,
#         node_dim=node_dim,
#         hidden_channels=trial.suggest_int("hidden_channels", 16, 128),
#         hidden_dim=trial.suggest_int("hidden_dim", 32, 1024),
#         hidden_dim_conv_mlp=trial.suggest_int("hidden_dim_conv_mlp", 32, 256),
#         batch_norm=True,
#         n_conv=trial.suggest_int("n_conv", 1, 4),
#         n_lin=trial.suggest_int("n_lin", 1, 4),
#         activation=trial.suggest_categorical(
#             "activation",
#             ["ReLU", "ELU", "LeakyReLU"],
#         ),
#         learning_rate=trial.suggest_float("learning_rate", 1e-5, 1e-2),
#         weight_decay=trial.suggest_float("weight_decay", 1e-4, 1e-1),
#     )


def prepare_objective(
    dm_dir: Path,
    exp_dir: Path,
    raw_data_path: Path,
    used_metadata: Iterable[str],
    kinetics: str,
    max_epochs: int,
    use_best: bool = False,
    **kwargs,
):
    def objective(trial: optuna.Trial):
        set_seed(42)

        exp_dir.mkdir(parents=True, exist_ok=True)

        dm_params = {
            "datamodule_path": dm_dir,
            "raw_data_path": raw_data_path,
            "used_metadata": used_metadata,
            "batch_size": None,
            "hybridization": True,
        }

        dm = setup_datamodule(**dm_params)
        for batch in dm.train_dataloader():
            node_dim = batch.x.shape[1]
            break

        # model = setup_model(trial=trial, kinetics=kinetics, node_dim=node_dim)
        model = setup_model_tc(trial=trial, kinetics=kinetics, node_dim=node_dim)

        tb_logger, csv_logger = setup_loggers(exp_dir=exp_dir)

        model_checkpoint_loss, learning_rate_monitor = setup_callbacks(
            exp_dir=exp_dir,
            csv_logger_version=csv_logger.version,
        )

        default_root_dir = Path(exp_dir) / f"version_{csv_logger.version}"

        trainer = Trainer(
            default_root_dir=default_root_dir,
            limit_train_batches=1.0,
            max_epochs=max_epochs,
            callbacks=[model_checkpoint_loss, learning_rate_monitor],
            log_every_n_steps=1,
            logger=(csv_logger, tb_logger),
            enable_progress_bar=False,
        )
        try:
            trainer.fit(model, dm.train_dataloader(), dm.val_dataloader())
        except Exception as e:
            msg = f"Training failed with exception {e}"
            logger.warning(msg)
            raise optuna.TrialPruned()

        results = trainer.validate(
            model=model,
            dataloaders=[dm.val_dataloader()],
            verbose=False,
        )[0]
        val_mse_last = results["val_mse"]
        val_mae_last = results["val_mae"]
        val_r2_last = results["val_r2"]

        trial.set_user_attr("val_mse_last", val_mse_last)
        trial.set_user_attr("val_mae_last", val_mae_last)
        trial.set_user_attr("val_r2_last", val_r2_last)

        best_model = LitTimeCourseGIN.load_from_checkpoint(
            model_checkpoint_loss.best_model_path,
        )
        results = trainer.validate(
            model=best_model,
            dataloaders=[dm.val_dataloader()],
            verbose=False,
        )[0]

        val_mse_best = results["val_mse"]
        val_mae_best = results["val_mae"]
        val_r2_best = results["val_r2"]

        trial.set_user_attr("val_mse_best", val_mse_best)
        trial.set_user_attr("val_mae_best", val_mae_best)
        trial.set_user_attr("val_r2_best", val_r2_best)

        if use_best:
            return val_mse_best
        return val_mse_last

    return objective


def run_optuna(
    kinetics: str,
    exp_dir: Path,
    meta_data_dict: dict,
    data_dir: Path,
    dm_dir: Path,
    max_epochs: int = 1000,
    use_best: bool = False,  # noqa: FBT001, FBT002
    n_trials: int = 50,
    **kwargs,  # noqa: ANN003, ARG001
):
    for comb, comb_features in meta_data_dict.items():
        logger.info(f"Preparing hyperparameteroptimization for {comb}")
        comb_dir = exp_dir / comb

        # check whether experiment exists
        if comb_dir.exists():
            logger.warning(
                f"Directory for feature set {comb} exists already. Skipping this combination.",
            )
            continue

        comb_dir.mkdir(parents=True, exist_ok=True)
        dm_dir_comb = Path(dm_dir) / comb

        params = {
            "datamodule_parent_path": dm_dir,
            "raw_data_path": data_dir,
            "metadata_name": comb,
            "dm_dir": dm_dir_comb,
            "exp_dir": comb_dir,
            "used_metadata": comb_features,
            "kinetics": kinetics,
            "max_epochs": max_epochs,
            "use_best": use_best,
        }

        objective = prepare_objective(**params)

        study_name = f"optuna_study_{comb}"
        # storage_path = Path(f"sqlite:///{comb_dir}") / "optuna_study.db"
        storage_path = f"sqlite:///{comb_dir!s}/optuna_study.db"

        sampler = TPESampler(seed=42)
        study = optuna.create_study(
            storage=str(storage_path),
            study_name=study_name,
            direction="minimize",
            sampler=sampler,
        )

        logger.info("Start optimization.")
        study.optimize(objective, n_trials=n_trials)
        logger.info("Optimization Done.")

        results_csv_path = Path(comb_dir) / "optuna_results.csv"
        logger.info(f"Write results to {results_csv_path}")

        df_results = study.trials_dataframe()
        df_results.to_csv(
            results_csv_path,
            index=False,
        )


@click.command()
@click.option(
    "--system",
    required=True,
    type=click.Choice(["SFO", "SFORB", "DFOP"]),
    help="Select system of ODEs that constrain the output of the GNN.",
)
@click.option(
    "--dm",
    required=True,
    type=str,
    help="Select path for datamodules. The datamodules are created by the script and will not be removed at the end.",
)
@click.option(
    "--data",
    required=True,
    type=str,
    help="Path to experimental data. Should be csv files with the nessary columns.",
)
@click.option(
    "--exp",
    required=True,
    type=str,
    help="Path to the top level directory that sould contain the output of the hyperparameter search. (save the results of this script)",
)
@click.option(
    "--n_trials",
    required=False,
    default=100,
    type=int,
    help="Number of trials for hyperparameter optimization using Optuna. Default = 100.",
)
@click.option(
    "--n_epochs",
    required=False,
    default=1000,
    type=int,
    help="Number of epochs. Default = 1000.",
)
@click.option(
    "--use_last",
    is_flag=True,
    help="Set to use last state of each model for hyperparameter optimization. Otherwise, the best model will be used (performance on the validation set).",
)
def main(
    system: str,
    dm: str,
    data: str,
    exp: str,
    n_trials: int,
    n_epochs: int,
    use_last: bool,  # noqa: FBT001
) -> None:
    """Train GNNs to predict the dissipation kinetics of small molecules in soil.

    The GNNs trained with this script are trained on the complete time course available.
    """
    set_seed(42)
    dm_dir = Path(dm).resolve()
    data_dir = Path(data).resolve()
    exp_parent_dir = Path(exp).resolve()

    logger.add(Path(exp_parent_dir) / "hyper_optim_optuna_{time}.log")
    logger.info(f"assumed kinetics: {system}")
    logger.info(f"datamodule parent directory directory: {dm_dir}")
    logger.info(f"data directory: {data_dir}")
    logger.info(f"experiment directory: {exp_parent_dir}")
    logger.info(f"number of epochs: {n_epochs}")
    logger.info(f"number of trials: {n_trials}")
    logger.info(f"use last: {use_last}")
    use_best = not use_last

    meta_data_dict = get_meta_data_dict()

    logger.info("setup datamodules")
    optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))

    for comb, comb_features in meta_data_dict.items():
        dm_dir_comb = Path(dm_dir) / comb
        logger.info(
            f"write {comb} datamodule to {dm_dir_comb} with following metadata: {comb_features}",
        )
        setup_datamodule(
            datamodule_path=dm_dir_comb,
            raw_data_path=data_dir,
            used_metadata=comb_features,
            batch_size=None,
            hybridization=True,
        )

    logger.info(f"Start optimization loop for {system}")
    set_seed(42)
    run_optuna(
        kinetics=system,
        exp_dir=exp_parent_dir,
        meta_data_dict=meta_data_dict,
        data_dir=data_dir,
        dm_dir=dm_dir,
        max_epochs=n_epochs,
        use_best=use_best,
        n_trials=n_trials,
    )


if __name__ == "__main__":
    main()
