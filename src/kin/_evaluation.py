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
from pathlib import Path

import numpy as np
import pandas as pd
import rich_click as click
import torch
from loguru import logger

from kin.evaluation_utils import (
    compute_dt50_dt90,
    evaluate_param,
    evaluate_tc,
    get_cols,
)
from kin.models import (
    DFOPPrepare,
    SFOPrepare,
    SFORBPrepare,
)
from kin.utils import get_meta_data_dict

torch.set_float32_matmul_precision("high")
warnings.filterwarnings("ignore", message=".*does not have many workers.*")
np.seterr(divide="ignore")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# def get_model(exp_dir: Path, col: str, model_cls: str, direction: str = "min"):
def get_model(exp_dir: Path, col: str, direction: str = "min") -> Path:
    results_path = exp_dir / "optuna_results.csv"
    df = pd.read_csv(results_path)
    match direction:
        case "min":
            idx = df[col].argmin()
        case "max":
            idx = df[col].argmax()

    model_dir = exp_dir / f"version_{idx}"
    fs = [f for f in model_dir.iterdir() if f.stem.startswith("k1")]
    assert len(fs) == 1

    ckpt_path = exp_dir / fs[0]

    return ckpt_path


def setup_system(system):
    match system:
        case "SFO":
            system_cols = ["k_pred"]
            prep = SFOPrepare()
        case "DFOP":
            system_cols = ["k1_pred", "k2_pred", "g_pred"]
            prep = DFOPPrepare()
        case "SFORB":
            system_cols = ["k1_pred", "k12_pred", "k21_pred"]
            prep = SFORBPrepare()
    return prep, system_cols


@click.command()
@click.option(
    "--system",
    required=False,
    default=None,
    type=click.Choice(["SFO", "SFORB", "DFOP"]),
    help="Select system of ODEs. This is only relevant in case you choose 'tc' or 'param' as option for --model.",
)
@click.option(
    "--model",
    required=True,
    type=click.Choice(["tc", "param"]),
    help="Select model class. Choose 'tc' for GNNs trained on a time course or 'param' for GNNs trained on prefitted parameters.",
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
    help="Path to the top level directory that contains the output of the hyperparameter search.",
)
@click.option(
    "--out",
    required=True,
    type=str,
    help="Path to save evaluation report.",
)
@click.option(
    "--applicability",
    type=str,
    default=None,
    help="Provide a path to training data (csv) if you would like to compute the performance metrics inside and outside of the applicability domain",
)
def main(  # noqa: PLR0913
    system: str | None,
    model: str,
    dm,
    data: str | Path,
    exp: str | Path,
    out: str | Path,
    applicability: str | Path | None = None,
) -> None:
    """Evaluate the best models after hyperparameter search.

    Important: This script is evaluates the output of a hyperparameter search.
    """
    dm_dir = Path(dm).resolve()
    data = Path(data).resolve()
    exp_parent_dir = Path(exp).resolve()
    out_dir = Path(out).resolve()
    if applicability:
        applicability = Path(applicability).resolve()
    model_cls = model

    logger.add(Path(out_dir) / "evaluation_{time}.log")
    logger.info(f"assumed kinetics: {system}")
    logger.info(f"Used model class: {model_cls}")
    logger.info(f"datamodule parent directory directory: {dm_dir}")
    logger.info(f"data directory: {data}")
    logger.info(f"Experiments parent dir: {exp_parent_dir}")
    logger.info(f"Compute Applicability: {applicability}")

    meta_data_dict = get_meta_data_dict()

    thrs = [60, 120]
    cols = get_cols(thrs=thrs)

    df_results = pd.DataFrame(columns=cols)
    for comb, comb_features in meta_data_dict.items():
        dm_dir_comb = dm_dir / comb
        logger.info(
            f"write {comb} datamodule to {dm_dir_comb} with following metadata: {comb_features}",
        )

        exp_dir = exp_parent_dir / comb
        if not exp_dir.exists():
            logger.warning(f"comb {comb} does not exist.")
            continue
        if not (exp_dir / "optuna_results.csv").exists():
            logger.warning(f"comb {comb} results do not exist.")
            continue

        col = "user_attrs_val_mse_best"
        ckpt = get_model(
            exp_dir=exp_dir,
            col=col,
            direction="min",
        )

        df_train = pd.read_csv(applicability)  # ty:ignore[no-matching-overload]
        df_test = pd.read_csv(data)
        df_test_clf = compute_dt50_dt90(
            df=df_test.drop_duplicates(subset=["id_exp", "csn", "soil", "cassette"]),
            system=system.lower(),
        )

        match model_cls:
            case "tc":
                df_results = evaluate_tc(
                    combs=[comb],
                    ckpts=[ckpt],
                    data=data,
                    df_test=df_test,
                    df_test_clf=df_test_clf,
                    df_train=df_train,
                    df_results=df_results,
                    system=system,  # ty:ignore[invalid-argument-type]
                    dm_dir=dm_dir,
                    thrs=thrs,
                )
            case "param":
                df_results = evaluate_param(
                    combs=[comb],
                    ckpts=[ckpt],
                    data=data,
                    df_test=df_test,
                    df_test_clf=df_test_clf,
                    df_train=df_train,
                    df_results=df_results,
                    system=system,  # ty:ignore[invalid-argument-type]
                    dm_dir=dm_dir,
                    thrs=thrs,
                    device=DEVICE,
                )

    df_results.to_csv(out_dir / "test_results.csv", index=False)


if __name__ == "__main__":
    main()
