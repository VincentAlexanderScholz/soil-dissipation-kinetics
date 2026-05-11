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
from lightning.pytorch import Trainer
from loguru import logger
from rdkit import Chem
from torch_geometric.loader import DataLoader

from kin.applicability import compute_applicability
from kin.models import (
    DFOPPrepare,
    LitParameterGIN,
    LitTimeCourseGIN,
    SFOPrepare,
    SFORBPrepare,
)
from kin.preprocessing import featurize_metadata, get_metadata, mol_to_graph
from kin.utils import get_meta_data_dict, set_seed

torch.set_float32_matmul_precision("high")

warnings.filterwarnings("ignore", message=".*does not have many workers.*")
np.seterr(divide="ignore")


def get_model(exp_dir: Path, col: str, model_cls: str, direction: str = "min") -> int:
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

    match model_cls:
        case "tc":
            return LitTimeCourseGIN.load_from_checkpoint(ckpt_path)
        case "param":
            return LitParameterGIN.load_from_checkpoint(ckpt_path)


@click.command()
@click.option(
    "--model",
    required=True,
    type=click.Choice(["tc", "param"]),
    help="Select model class.",
)
@click.option(
    "--ckpt",
    required=True,
    type=str,
    help="Path to model checkpoint (ckpt)",
)
@click.option(
    "--data",
    required=True,
    type=str,
    help="Path to experimental data (CSV).",
)
@click.option(
    "--out",
    required=True,
    type=str,
    help="Path to save predictions report.",
)
@click.option(
    "--metadata",
    required=False,
    type=int,
    help="Select the corresponding set of metadata. See above for the matching.",
)
@click.option(
    "--t_max",
    required=False,
    type=int,
    default=None,
    help="Set t_max for prediction. If set, time steps will be created with np.linspace(0, t_max, n_t).",
)
@click.option(
    "--n_t",
    required=False,
    type=int,
    default=None,
    help="Number of time_steps including 0 and t_max. Will be created with np.linspace(0, t_max, n_t).",
)
@click.option(
    "--c0",
    required=False,
    type=float,
    default=None,
    help="Use this flag if you want to use a fixed intial recovery for evaluation. If this flag is not used, the column 'c0' will be used.",
)
@click.option(
    "--applicability",
    required=False,
    type=str,
    default=None,
    help="Provide a path to training data (csv) if you would like to compute the performance metrics inside and outside of the applicability domain",
)
def main(  # noqa: PLR0913
    model: str,
    ckpt: str,
    data: str | Path,
    out: str | Path,
    metadata: int = 0,
    t_max: int | None = None,
    n_t: int | None = None,
    c0: float | None = None,
    applicability: str | None = None,
) -> None:
    """Predict recovery for compounds and specified time.

    Select the corresponding integer for the metadata that should be included.
    Please note that the --metadata shoud have the same column name in you input csv. \n
    0	[] \n
    1	['soil'] \n
    2	['om'] \n
    3	['cec'] \n
    4	['ph_cacl2'] \n
    5	['moisture'] \n
    6	['sand', 'silt', 'clay'] \n
    7	['om', 'cec'] \n
    8	['om', 'ph_cacl2'] \n
    9	['om', 'moisture'] \n
    10	['om', 'sand', 'silt', 'clay'] \n
    11	['cec', 'ph_cacl2'] \n
    12	['cec', 'moisture'] \n
    13	['cec', 'sand', 'silt', 'clay'] \n
    14	['ph_cacl2', 'moisture'] \n
    15	['ph_cacl2', 'sand', 'silt', 'clay'] \n
    16	['moisture', 'sand', 'silt', 'clay'] \n
    17	['om', 'cec', 'ph_cacl2'] \n
    18	['om', 'cec', 'moisture'] \n
    19	['om', 'cec', 'sand', 'silt', 'clay'] \n
    20	['om', 'ph_cacl2', 'moisture'] \n
    21	['om', 'ph_cacl2', 'sand', 'silt', 'clay'] \n
    22	['om', 'moisture', 'sand', 'silt', 'clay'] \n
    23	['cec', 'ph_cacl2', 'moisture'] \n
    24	['cec', 'ph_cacl2', 'sand', 'silt', 'clay'] \n
    25	['cec', 'moisture', 'sand', 'silt', 'clay'] \n
    26	['ph_cacl2', 'moisture', 'sand', 'silt', 'clay'] \n
    27	['om', 'cec', 'ph_cacl2', 'moisture'] \n
    28	['om', 'cec', 'ph_cacl2', 'sand', 'silt', 'clay'] \n
    29	['om', 'cec', 'moisture', 'sand', 'silt', 'clay'] \n
    30	['om', 'ph_cacl2', 'moisture', 'sand', 'silt', 'clay'] \n
    31	['cec', 'ph_cacl2', 'moisture', 'sand', 'silt', 'clay'] \n
    32	['om', 'cec', 'ph_cacl2', 'moisture', 'sand', 'silt', 'clay'] \n
    33	['soil_classification'] \n
    34	['om', 'soil_classification'] \n
    35	['cec', 'soil_classification'] \n
    36	['ph_cacl2', 'soil_classification'] \n
    37	['moisture', 'soil_classification'] \n
    38	['om', 'cec', 'soil_classification'] \n
    39	['om', 'ph_cacl2', 'soil_classification'] \n
    40	['om', 'moisture', 'soil_classification'] \n
    41	['cec', 'ph_cacl2', 'soil_classification'] \n
    42	['cec', 'moisture', 'soil_classification'] \n
    43	['ph_cacl2', 'moisture', 'soil_classification'] \n
    44	['om', 'cec', 'ph_cacl2', 'soil_classification'] \n
    45	['om', 'cec', 'moisture', 'soil_classification'] \n
    46	['om', 'ph_cacl2', 'moisture', 'soil_classification'] \n
    47	['cec', 'ph_cacl2', 'moisture', 'soil_classification'] \n
    48	['om', 'cec', 'ph_cacl2', 'moisture', 'soil_classification']
    """  # noqa: D301
    set_seed(42)
    ckpt = Path(ckpt).resolve()
    data = Path(data).resolve()
    out_dir = Path(out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dm_dir = out_dir / "dm"

    model_cls = model

    metadata = list(get_meta_data_dict().values())[metadata]

    logger.add(Path(out_dir) / "prediction_{time}.log")
    logger.info(f"Used model class: {model_cls}")
    logger.info(f"datamodule parent directory directory: {dm_dir}")
    logger.info(f"data: {data}")
    logger.info(f"Metadata: {metadata}")

    if t_max is None:
        logger.info("t max: FROM DATA")
    else:
        logger.info(f"t max: {t_max}")

    if n_t is None:
        logger.info("n_t: FROM DATA")
    else:
        logger.info(f"n_t: {n_t}")

    if c0 is None:
        logger.info("c0: FROM DATA")
    else:
        logger.info(f"c0: {n_t}")

    if t_max and n_t:
        ts = np.linspace(0, t_max, n_t)

    data_dir = out_dir / "data"
    data_dir.mkdir(exist_ok=True)
    df_pred = pd.read_csv(data)
    if t_max and n_t:
        logger.info("Remove duplicated rows (specified by smiles and metadata used)")
        df_pred = (
            df_pred.drop_duplicates(subset=[*metadata, "smiles"])
            .reset_index(drop=True)
            .copy(deep=True)
        )

        logger.info("Set column 't' in input data as specified by t_max and n_t.")
        if "t" in df_pred.columns:
            df_pred = df_pred.drop(["t"], axis=1)

        ts = pd.DataFrame(np.linspace(0, t_max, n_t), columns=["t"])
        df_pred = df_pred.merge(ts, how="cross")

    if c0 is not None:
        df_pred["c0"] = c0

    data_path = data_dir / "test.csv"
    logger.info(f"Save input data as {data_path}")
    df_pred.to_csv(data_path, index=False)

    graphs = [
        mol_to_graph(
            m=Chem.MolFromSmiles(row.smiles),
            metadata=featurize_metadata(
                get_metadata(s=row, used_metadata=metadata),
            ),
            y=None,
            c0=row.c0,
            t=row.t,
            hybridization=True,
        )
        for _, row in df_pred.iterrows()
    ]
    pred_loader = DataLoader(graphs, batch_size=1, shuffle=False)

    trainer = Trainer(
        default_root_dir=out_dir,  # ?
        limit_train_batches=1.0,
        enable_checkpointing=False,
        logger=False,
    )
    system_cols_dict = {
        "SFO": ["k_pred"],
        "DFOP": ["k1_pred", "k2_pred", "g_pred"],
        "SFORB": ["k1_pred", "k12_pred", "k21_pred"],
    }
    prep_dict = {
        "SFO": SFOPrepare,
        "DFOP": DFOPPrepare,
        "SFORB": SFORBPrepare,
    }
    match model_cls:
        case "tc":
            model = LitTimeCourseGIN.load_from_checkpoint(ckpt)
            prep = prep_dict[model.kinetics]()
            # time course
            pred = torch.concat(
                trainer.predict(
                    model=model,
                    dataloaders=[pred_loader],
                    ckpt_path=None,
                    return_predictions=True,
                ),
            )
            model.eval()
            params_pred = (
                torch.concat(
                    [prep(model.structure_model(batch)) for batch in pred_loader],
                    dim=0,
                )
                .detach()
                .numpy()
            )
        case "param":
            model = LitParameterGIN.load_from_checkpoint(ckpt).to("cpu")
            model.eval()
            pred = (
                torch.concat(
                    [
                        model.predict_time_course(batch, batch_idx)
                        for batch_idx, batch in enumerate(pred_loader)
                    ],
                )
                .detach()
                .numpy()
            )

            params_pred = torch.concat(
                trainer.predict(
                    model=model,
                    dataloaders=[pred_loader],
                    ckpt_path=None,
                    return_predictions=True,
                ),
            )

    df_pred = df_pred.assign(percent_recovery_pred=pred)

    system = model.kinetics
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

    df_pred[system_cols] = params_pred.reshape(
        -1,
        len(system_cols_dict[model.kinetics]),
    )

    if system == "SFO":
        dt50 = np.log(2) / params_pred
        dt90 = np.log(10) / params_pred

        df_pred["DT50"] = dt50
        df_pred["DT90"] = dt90

    if applicability:
        df_train = pd.read_csv(applicability)
        df_pred = compute_applicability(
            df_probe=df_pred,
            df_ref=df_train,
            cols=metadata,
            k=5,
            radius=3,
            fp_size=1024,
            alpha=0.05,
        )

    pred_path = out_dir / "predictions.csv"
    logger.info(f"Save predictions as {pred_path}")
    df_pred.to_csv(pred_path, index=False)


if __name__ == "__main__":
    main()
