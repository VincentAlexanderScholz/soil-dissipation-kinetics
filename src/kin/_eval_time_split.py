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

import warnings
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import rich_click as click
import torch
from lightning.pytorch import Trainer
from loguru import logger
from rdkit import Chem
from scipy.stats import fisher_exact
from sklearn.metrics import confusion_matrix
from torch_geometric.loader import DataLoader

from kin.applicability import compute_applicability
from kin.data import TimeCourseDataModule
from kin.models import (
    LitParameterGIN,
    LitTimeCourseGIN,
)
from kin.preprocessing import featurize_metadata, get_metadata, mol_to_graph
from kin.utils import (
    clf_report,
    compute_dt50_dt90_dfop,
    compute_dt50_dt90_sforb,
    get_meta_data_dict,
    regr_report,
    regr_report_grouped,
)

torch.set_float32_matmul_precision("high")
warnings.filterwarnings("ignore", message=".*does not have many workers.*")
np.seterr(divide="ignore")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_cols(thrs: list[int]):
    general_cols = [
        "model_class",
        "system",
        "soil",
        "mse",
        "mse_in",
        "mse_out",
        "mae",
        "mae_in",
        "mae_out",
        "r2",
        "r2_in",
        "r2_out",
        "rmse",
        "rmse_in",
        "rmse_out",
        "r",
        "r_in",
        "r_out",
        "mean_mse",
        "mean_mse_sd",
        "mean_mae",
        "mean_mae_sd",
        "mean_r2",
        "mean_r2_sd",
    ]

    thrs = [60, 120]
    clf_cols = list(
        chain(
            *[
                [
                    f"mcc_{thr}_50",
                    f"mcc_{thr}_50_in",
                    f"mcc_{thr}_50_out",
                    f"acc_{thr}_50",
                    f"acc_{thr}_50_in",
                    f"acc_{thr}_50_out",
                    f"ba_{thr}_50",
                    f"ba_{thr}_50_in",
                    f"ba_{thr}_50_out",
                    f"f1_{thr}_50",
                    f"f1_{thr}_50_in",
                    f"f1_{thr}_50_out",
                    f"mcc_{thr}_90",
                    f"mcc_{thr}_90_in",
                    f"mcc_{thr}_90_out",
                    f"acc_{thr}_90",
                    f"acc_{thr}_90_in",
                    f"acc_{thr}_90_out",
                    f"ba_{thr}_90",
                    f"ba_{thr}_90_in",
                    f"ba_{thr}_90_out",
                    f"f1_{thr}_90",
                    f"f1_{thr}_90_in",
                    f"f1_{thr}_90_out",
                ]
                for thr in thrs
            ],
        ),
    )
    num_samples_class = list(
        chain(
            *[
                [
                    f"{thr}_50_pos",
                    f"{thr}_50_neg",
                    f"{thr}_50_in_pos",
                    f"{thr}_50_in_neg",
                    f"{thr}_50_out_pos",
                    f"{thr}_50_out_neg",
                    f"{thr}_90_pos",
                    f"{thr}_90_neg",
                    f"{thr}_90_in_pos",
                    f"{thr}_90_in_neg",
                    f"{thr}_90_out_pos",
                    f"{thr}_90_out_neg",
                ]
                for thr in thrs
            ],
        ),
    )
    f_test_cols = list(
        chain(
            *[
                [
                    f"{thr}_50_f",
                    f"{thr}_50_in_f",
                    f"{thr}_50_out_f",
                    f"{thr}_50_f",
                    f"{thr}_50_in_f",
                    f"{thr}_50_out_f",
                    f"{thr}_50_f",
                    f"{thr}_50_in_f",
                    f"{thr}_50_out_f",
                    f"{thr}_50_f",
                    f"{thr}_50_in_f",
                    f"{thr}_50_out_f",
                    f"{thr}_90_f",
                    f"{thr}_90_in_f",
                    f"{thr}_90_out_f",
                    f"{thr}_90_f",
                    f"{thr}_90_in_f",
                    f"{thr}_90_out_f",
                    f"{thr}_90_f",
                    f"{thr}_90_in_f",
                    f"{thr}_90_out_f",
                    f"{thr}_90_f",
                    f"{thr}_90_in_f",
                    f"{thr}_90_out_f",
                ]
                for thr in thrs
            ],
        ),
    )
    return general_cols + clf_cols + num_samples_class + f_test_cols


def get_dt50_dt90_df(df: pd.DataFrame, thrs: list[float]) -> pd.DataFrame:
    df = (
        df.drop_duplicates(["id_exp", "csn", "cassette", "soil"])
        .reset_index(drop=True)
        .copy(
            deep=True,
        )
    )
    df.loc[:, ["percent_recovery"]] = 100
    dfs = []
    for thr in thrs:
        df_ = df.copy(deep=True)
        df_.loc[:, "t"] = thr
        dfs.append(df_)

    return (
        pd.concat(dfs)
        .sort_values(by=["id_exp", "csn", "cassette", "soil"])
        .reset_index(drop=True)
    )


def compute_dt50_dt90(df, system):
    match system:
        case "sfo":
            df = df.assign(
                dt50_data=lambda x: np.log(2) / x.k_data,
                dt90_data=lambda x: np.log(10) / x.k_data,
                dt90_dt50_data=lambda x: x.dt90_data / x.dt50_data,
            )
        case "dfop":
            df = compute_dt50_dt90_dfop(
                df=df,
                k1="k1_data",
                k2="k2_data",
                g="g_data",
                eps=1e-6,
                delta_t=100,
                max_interations_bracket=1e6,
            )
        case "sforb":
            df = compute_dt50_dt90_sforb(
                df=df,
                k1="k1_data",
                k12="k12_data",
                k21="k21_data",
                eps=1e-6,
                delta_t=100,
                max_interations_bracket=1e6,
            )
    return df


def evaluate_clf(df_pred_clf: pd.DataFrame, thrs: list[int]) -> dict[str, float]:
    df_pred_clf_in = df_pred_clf[df_pred_clf.applicability]
    df_pred_clf_out = df_pred_clf[~df_pred_clf.applicability]
    y_pred_recovery = df_pred_clf.percent_recovery_pred
    clf_metrics = {}
    for x in [50, 90]:
        for thr in thrs:
            y_pred_recovery = df_pred_clf.query(
                f"t == {thr}",
            ).percent_recovery_pred.to_numpy()
            y_pred_dt50_clf = y_pred_recovery <= (
                (1 - x / 100)
                * df_pred_clf.query(
                    f"t == {thr}",
                ).m0_data
            )
            y_pred = y_pred_dt50_clf.astype(int)
            y_true = (
                df_pred_clf.query(
                    f"t == {thr}",
                )[f"dt{x}_data"]
                <= thr
            ).astype(int)

            mcc, acc, f1, ba = clf_report(
                y_pred=y_pred,
                y_true=y_true,
            )
            confusion = confusion_matrix(y_true=y_true, y_pred=y_pred)
            res = fisher_exact(table=confusion, alternative="greater")
            pvalue = res.pvalue

            clf_metrics[f"mcc_{thr}_{x}"] = mcc
            clf_metrics[f"acc_{thr}_{x}"] = acc
            clf_metrics[f"f1_{thr}_{x}"] = f1
            clf_metrics[f"ba_{thr}_{x}"] = ba
            clf_metrics[f"{thr}_{x}_f"] = pvalue
            clf_metrics[f"{thr}_{x}_pos"] = y_true.sum()
            clf_metrics[f"{thr}_{x}_neg"] = y_true.size - y_true.sum()

        assert (
            df_pred_clf.shape[0] == df_pred_clf_in.shape[0] + df_pred_clf_out.shape[0]
        )
        for thr in thrs:
            if df_pred_clf_in.size == 0:
                logger.info("No entries within applicability domain.")
            else:
                y_pred_recovery = df_pred_clf_in.query(
                    f"t == {thr}",
                ).percent_recovery_pred.to_numpy()
                y_pred_dt50_clf = y_pred_recovery <= (
                    (1 - x / 100)
                    * df_pred_clf_in.query(
                        f"t == {thr}",
                    ).m0_data
                )
                y_pred = y_pred_dt50_clf.astype(int)
                y_true = (
                    df_pred_clf_in.query(
                        f"t == {thr}",
                    )[f"dt{x}_data"]
                    <= thr
                ).astype(int)

                mcc, acc, f1, ba = clf_report(
                    y_pred=y_pred,
                    y_true=y_true,
                )

                confusion = confusion_matrix(y_true=y_true, y_pred=y_pred)
                res = fisher_exact(table=confusion, alternative="greater")
                pvalue = res.pvalue

                clf_metrics[f"mcc_{thr}_{x}_in"] = mcc
                clf_metrics[f"acc_{thr}_{x}_in"] = acc
                clf_metrics[f"f1_{thr}_{x}_in"] = f1
                clf_metrics[f"ba_{thr}_{x}_in"] = ba
                clf_metrics[f"{thr}_{x}_in_f"] = pvalue
                clf_metrics[f"{thr}_{x}_in_pos"] = y_true.sum()
                clf_metrics[f"{thr}_{x}_in_neg"] = y_true.size - y_true.sum()

            if df_pred_clf_out.size == 0:
                logger.info("No entries within applicability domain.")
            else:
                y_pred_recovery = df_pred_clf_out.query(
                    f"t == {thr}",
                ).percent_recovery_pred.to_numpy()
                y_pred_dt50_clf = y_pred_recovery <= (
                    (1 - x / 100)
                    * df_pred_clf_out.query(
                        f"t == {thr}",
                    ).m0_data
                )
                y_pred = y_pred_dt50_clf.astype(int)
                y_true = (
                    df_pred_clf_out.query(
                        f"t == {thr}",
                    )[f"dt{x}_data"]
                    <= thr
                ).astype(int)

                mcc, acc, f1, ba = clf_report(
                    y_pred=y_pred,
                    y_true=y_true,
                )

                clf_metrics[f"mcc_{thr}_{x}_out"] = mcc
                clf_metrics[f"acc_{thr}_{x}_out"] = acc
                clf_metrics[f"f1_{thr}_{x}_out"] = f1
                clf_metrics[f"ba_{thr}_{x}_out"] = ba
                clf_metrics[f"{thr}_{x}_out_f"] = pvalue
                clf_metrics[f"{thr}_{x}_out_pos"] = y_true.sum()
                clf_metrics[f"{thr}_{x}_out_neg"] = y_true.size - y_true.sum()

    return clf_metrics


def evaluate_regr(df_pred: pd.DataFrame) -> dict[str, float]:
    r2, mae, mse, rmse, r = regr_report(
        y_pred=df_pred.percent_recovery_pred,
        y_true=df_pred.percent_recovery,
    )
    regr_metrics = {"r2": r2, "mse": mse, "mae": mae, "rmse": rmse, "r": r}
    df_pred_in = df_pred[df_pred.applicability]
    df_pred_out = df_pred[~df_pred.applicability]

    if df_pred_in.size == 0:
        logger.info("No entries within applicability domain.")
    else:
        r2_in, mae_in, mse_in, rmse_in, r_in = regr_report(
            y_pred=df_pred_in.percent_recovery_pred.to_numpy(),
            y_true=df_pred_in.percent_recovery.to_numpy(),
        )
        regr_metrics["r2_in"] = r2_in
        regr_metrics["mse_in"] = mse_in
        regr_metrics["mae_in"] = mae_in
        regr_metrics["rmse_in"] = rmse_in
        regr_metrics["r_in"] = r_in
    if df_pred_out.size == 0:
        logger.info("No entries without applicability domain.")
    else:
        r2_out, mae_out, mse_out, rmse_out, r_out = regr_report(
            y_pred=df_pred_out.percent_recovery_pred.to_numpy(),
            y_true=df_pred_out.percent_recovery.to_numpy(),
        )

        regr_metrics["r2_out"] = r2_out
        regr_metrics["mse_out"] = mse_out
        regr_metrics["mae_out"] = mae_out
        regr_metrics["rmse_out"] = rmse_out
        regr_metrics["r_out"] = r_out

    mean_mae, mean_mae_sd, mean_mse, mean_mse_sd, mean_r2, mean_r2_sd = (
        regr_report_grouped(df_pred=df_pred, keys=["csn", "soil"])
    )
    regr_metrics["mean_mae"] = mean_mae
    regr_metrics["mean_mae_sd"] = mean_mae_sd
    regr_metrics["mean_mse"] = mean_mse
    regr_metrics["mean_mse_sd"] = mean_mse_sd
    regr_metrics["mean_r2"] = mean_r2
    regr_metrics["mean_r2_sd"] = mean_r2_sd
    return regr_metrics


def evaluate_tc(
    combs: list[str],
    ckpts: list[Path],
    data: Path,
    df_test: pd.DataFrame,
    df_test_clf: pd.DataFrame,
    df_train: pd.DataFrame,
    df_results: pd.DataFrame,
    system: str,
    dm_dir: Path,
    thrs: list[int],
    c0: float | None = None,
) -> pd.DataFrame:
    for comb, ckpt in zip(
        combs,
        ckpts,
        strict=True,
    ):
        df_results = df_results.reset_index(drop=True)
        meta_data_dict = get_meta_data_dict()
        df_test_applicability = compute_applicability(
            df_probe=df_test,
            df_ref=df_train,
            cols=meta_data_dict[comb],
            k=5,
            radius=3,
            fp_size=1024,
            alpha=0.05,
        )
        df_test_clf_applicability = compute_applicability(
            df_probe=df_test_clf,
            df_ref=df_train,
            cols=meta_data_dict[comb],
            k=5,
            radius=2,
            fp_size=2048,
            alpha=0.05,
        )
        dm_dir_comb = dm_dir / comb
        dm = TimeCourseDataModule(
            data_dir=dm_dir_comb,
            data_train=None,
            data_val=None,
            data_test=data,
            batch_size=None,
            used_metadata=meta_data_dict[comb],
            hybridization=True,
            c0=c0,
        )
        dm.setup("test")
        model = LitTimeCourseGIN.load_from_checkpoint(ckpt)
        df_pred = (
            df_test_applicability.query("t != 0").reset_index(drop=True).copy(deep=True)
        )

        trainer = Trainer(
            default_root_dir="./",  # ?
            limit_train_batches=1.0,
            enable_checkpointing=False,
            logger=False,
        )
        y_pred = (
            trainer.predict(
                model=model,
                dataloaders=[dm.test_dataloader()],
                ckpt_path=None,
                return_predictions=True,
            )[0]
            .to("cpu")
            .detach()
            .numpy()
            .flatten()
        )
        df_pred = df_pred.assign(percent_recovery_pred=y_pred)

        regr_metrics = evaluate_regr(df_pred=df_pred)

        result = {
            "model_class": "tc",
            "system": system,
            "soil": comb,
            **regr_metrics,
        }

        df_thrs = pd.DataFrame(thrs, columns=["t"])
        df_test_clf_applicability = (
            df_test_clf_applicability.merge(
                df_thrs,
                how="cross",
            )
            .drop(columns=["t_x"])
            .rename(columns={"t_y": "t"})
        )
        graphs = [
            mol_to_graph(
                m=Chem.MolFromSmiles(row.smiles),
                metadata=featurize_metadata(
                    get_metadata(s=row, used_metadata=meta_data_dict[comb]),
                ),
                y=None,
                c0=row.m0_data,
                t=row.t,
                hybridization=True,
            )
            for _, row in df_test_clf_applicability.iterrows()
        ]
        pred_loader = DataLoader(
            graphs,
            batch_size=df_test_clf_applicability.shape[0],
            shuffle=False,
        )
        y_pred = (
            trainer.predict(
                model=model,
                dataloaders=[pred_loader],
                ckpt_path=None,
                return_predictions=True,
            )[0]
            .to("cpu")
            .detach()
            .numpy()
            .flatten()
        )
        df_test_clf_applicability = df_test_clf_applicability.assign(
            percent_recovery_pred=y_pred,
        )

        clf_metrics = evaluate_clf(df_pred_clf=df_test_clf_applicability, thrs=thrs)
        result = result | clf_metrics

        df_results.loc[df_results.shape[0]] = result
    return df_results


def evaluate_param(
    combs: list[str],
    ckpts: list[Path],
    data: Path,
    df_test: pd.DataFrame,
    df_test_clf: pd.DataFrame,
    df_train: pd.DataFrame,
    df_results: pd.DataFrame,
    system: str,
    dm_dir: Path,
    thrs: list[int],
    c0: float | None = None,
) -> pd.DataFrame:
    for comb, ckpt in zip(
        combs,
        ckpts,
        strict=True,
    ):
        df_results = df_results.reset_index(drop=True)
        meta_data_dict = get_meta_data_dict()
        df_test_applicability = compute_applicability(
            df_probe=df_test,
            df_ref=df_train,
            cols=meta_data_dict[comb],
            k=5,
            radius=3,
            fp_size=1024,
            alpha=0.05,
        )
        df_test_clf_applicability = compute_applicability(
            df_probe=df_test_clf,
            df_ref=df_train,
            cols=meta_data_dict[comb],
            k=5,
            radius=2,
            fp_size=2048,
            alpha=0.05,
        )
        dm_dir_comb = dm_dir / comb
        dm = TimeCourseDataModule(
            data_dir=dm_dir_comb,
            data_train=None,
            data_val=None,
            data_test=data,
            batch_size=None,
            used_metadata=meta_data_dict[comb],
            hybridization=True,
            c0=c0,
        )
        dm.setup("test")
        model = LitParameterGIN.load_from_checkpoint(ckpt)
        df_pred = (
            df_test_applicability.query("t != 0").reset_index(drop=True).copy(deep=True)
        )

        for batch_idx, batch in enumerate(dm.test_dataloader()):
            # CAVE: ASSUMES FULL BATCH
            model.eval()
            y_pred = (
                model.predict_time_course(
                    batch=batch.to(DEVICE),
                    batch_idx=batch_idx,
                )
                .to("cpu")
                .detach()
                .numpy()
            )
        df_pred = df_pred.assign(percent_recovery_pred=y_pred)

        regr_metrics = evaluate_regr(df_pred=df_pred)

        result = {
            "model_class": "param",
            "system": system,
            "soil": comb,
            **regr_metrics,
        }
        df_thrs = pd.DataFrame(thrs, columns=["t"])
        df_test_clf_applicability = (
            df_test_clf_applicability.merge(
                df_thrs,
                how="cross",
            )
            .drop(columns=["t_x"])
            .rename(columns={"t_y": "t"})
        )
        graphs = [
            mol_to_graph(
                m=Chem.MolFromSmiles(row.smiles),
                metadata=featurize_metadata(
                    get_metadata(s=row, used_metadata=meta_data_dict[comb]),
                ),
                y=None,
                c0=row.m0_data,
                t=row.t,
                hybridization=True,
            )
            for _, row in df_test_clf_applicability.iterrows()
        ]
        pred_loader = DataLoader(
            graphs,
            batch_size=df_test_clf_applicability.shape[0],
            shuffle=False,
        )
        for batch_idx, batch in enumerate(pred_loader):
            # CAVE: ASSUMES FULL BATCH
            model.eval()
            y_pred = (
                model.predict_time_course(
                    batch=batch.to(DEVICE),
                    batch_idx=batch_idx,
                )
                .to("cpu")
                .detach()
                .numpy()
            )
        df_test_clf_applicability = df_test_clf_applicability.assign(
            percent_recovery_pred=y_pred,
        )

        clf_metrics = evaluate_clf(df_pred_clf=df_test_clf_applicability, thrs=thrs)
        result = result | clf_metrics

        df_results.loc[df_results.shape[0]] = result
    return df_results


@click.command()
@click.option(
    "--dm",
    required=True,
    type=str,
    help="Select path for datamodules. The datamodules are created by the script and will not be removed at the end.",
)
@click.option(
    "--data_sfo",
    required=True,
    type=str,
    help="Path to experimental data. Should be csv files with the necessary columns.",
)
@click.option(
    "--data_dfop",
    required=True,
    type=str,
    help="Path to experimental data. Should be csv files with the necessary columns.",
)
@click.option(
    "--data_sforb",
    required=True,
    type=str,
    help="Path to experimental data. Should be csv files with the necessary columns.",
)
@click.option(
    "--ckpts",
    required=True,
    type=str,
    help="Path to saved checkpoints. (directory)",
)
@click.option(
    "--out",
    required=True,
    type=str,
    help="Path to save evaluation report.",
)
@click.option(
    "--applicability",
    required=True,
    type=str,
    default=None,
    help="Provide a path to training data (csv) if you would like to compute the performance metrics inside and outside of the applicability domain",
)
@click.option(
    "--c0",
    required=False,
    type=float,
    default=None,
    help="Use this flag if you want to use a fixed intial recovery for evaluation. If this flag is not used, the mean of recoveries at t==0 per time course will be used.",
)
def main(
    dm: str | Path,
    data_sfo: str | Path,
    data_dfop: str | Path,
    data_sforb: str | Path,
    ckpts: str | Path,
    out: str | Path,
    applicability: str | None = None,
    c0: float | None = None,
) -> None:
    """Evaluate final models on unseen data (in our case a time_split).

    Important: This script does *not* expect the output of a gridsearch, but a final selection of models.
    """
    dm_dir = Path(dm).resolve()
    data_sfo = Path(data_sfo).resolve()
    data_dfop = Path(data_dfop).resolve()
    data_sforb = Path(data_sforb).resolve()
    ckpts = Path(ckpts).resolve()
    out_dir = Path(out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dm_dir.mkdir(parents=True, exist_ok=True)
    if applicability:
        applicability = Path(applicability).resolve()

    logger.add(Path(out_dir) / "evaluation_{time}.log")
    logger.info(f"datamodule parent directory directory: {dm_dir}")
    logger.info(f"data sfo: {data_sfo}")
    logger.info(f"data dfop: {data_dfop}")
    logger.info(f"data sforb: {data_sforb}")
    logger.info(f"ckpts dir: {ckpts}")
    if c0 is None:
        logger.info("C0 used: MEAN")
    else:
        logger.info(f"C0: {c0}")

    data = {"sfo": data_sfo, "dfop": data_dfop, "sforb": data_sforb}

    # meta_data_dict = get_meta_data_dict()
    thrs = [60, 120]
    cols = get_cols(thrs=thrs)

    df_results = pd.DataFrame(columns=cols)

    df_test_sfo = pd.read_csv(data_sfo)
    df_test_dfop = pd.read_csv(data_dfop)
    df_test_sforb = pd.read_csv(data_sforb)

    df_test_dict = {"sfo": df_test_sfo, "dfop": df_test_dfop, "sforb": df_test_sforb}

    df_train = pd.read_csv(applicability)

    identifiers = ["id_exp", "csn", "soil", "cassette"]
    systems = ["sfo", "dfop", "sforb"]
    for system in systems:
        df_test = df_test_dict[system].copy(deep=True)

        df_test_clf = compute_dt50_dt90(
            df=df_test.drop_duplicates(subset=identifiers),
            system=system,
        )

        tc_dir = ckpts / f"{system}_tc"
        param_dir = ckpts / f"{system}_param"

        tc_no_meta_ckpt = tc_dir / f"{system}_tc_no_meta.ckpt"
        param_no_meta_ckpt = param_dir / f"{system}_param_no_meta.ckpt"

        tc_meta_ckpts = [
            path for path in tc_dir.iterdir() if "no_meta" not in str(path)
        ]
        assert len(tc_meta_ckpts) == 1
        tc_meta_ckpt = tc_meta_ckpts[0]
        tc_meta_comb = "_".join(tc_meta_ckpt.stem.split("_")[2:])
        # tc_meta_features = meta_data_dict[tc_meta_comb]

        param_meta_ckpts = [
            path for path in param_dir.iterdir() if "no_meta" not in str(path)
        ]
        assert len(param_meta_ckpts) == 1
        param_meta_ckpt = param_meta_ckpts[0]
        param_meta_comb = "_".join(param_meta_ckpt.stem.split("_")[2:])
        # param_meta_features = meta_data_dict[param_meta_comb]

        # tc
        combs = ["no_meta", tc_meta_comb]
        ckpt_list = [tc_no_meta_ckpt, tc_meta_ckpt]

        df_results = evaluate_tc(
            combs=combs,
            ckpts=ckpt_list,
            df_test=df_test,
            df_test_clf=df_test_clf,
            df_train=df_train,
            df_results=df_results,
            system=system,
            thrs=thrs,
            data=data[system],
            dm_dir=dm_dir,
            c0=c0,
        )

        # param
        combs = ["no_meta", param_meta_comb]
        ckpt_list = [param_no_meta_ckpt, param_meta_ckpt]
        df_results = evaluate_param(
            combs=combs,
            ckpts=ckpt_list,
            df_test=df_test,
            df_test_clf=df_test_clf,
            df_train=df_train,
            df_results=df_results,
            system=system,
            thrs=thrs,
            data=data[system],
            dm_dir=dm_dir,
            c0=c0,
        )

    df_results.to_csv(out_dir / "test_results.csv", index=False)


if __name__ == "__main__":
    main()
