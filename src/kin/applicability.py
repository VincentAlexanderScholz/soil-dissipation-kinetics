######################################
# MIT License

# Copyright (c) 2026 Vincent-Alexander Scholz
# Copyright (c) 2025-2026 Syngenta
#Contact richard.marchese_robinson [at] syngenta.com
# Where indicated in the comments below, as well as all references to logging, a few lines of this code were added by Richard Marchese Robinson (Syngenta)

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
######################################

import logging

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from scipy.stats import norm

from .utils import standardized_mol_from_smiles


def compute_dists(fps_probe, fps_ref):
    sims = np.zeros(shape=(len(fps_probe), len(fps_ref)))

    for i, fp_i in enumerate(fps_probe):
        for j, fp_j in enumerate(fps_ref):
            sims[i, j] = DataStructs.TanimotoSimilarity(fp_i, fp_j)

    return 1 - sims


def compute_applicability_compound(
    ms_probe: list[Chem.Mol],
    ms_ref: list[Chem.Mol],
    k: int = 5,
    radius: int = 3,
    fp_size: int = 1024,
    alpha: float = 0.05,
):
    fpgen = Chem.rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=fp_size,
    )

    fps_probe = [fpgen.GetFingerprint(m) for m in ms_probe]
    fps_ref = [fpgen.GetFingerprint(m) for m in ms_ref]

    dists_ref_ref = compute_dists(fps_probe=fps_ref, fps_ref=fps_ref)
    dists_probe_ref = compute_dists(fps_probe=fps_probe, fps_ref=fps_ref)

    logging.debug(f"dists_ref_ref={dists_ref_ref}")
    logging.debug(f"dists_probe_ref={dists_probe_ref}")

    k_lowest_ref = np.take_along_axis(
        dists_ref_ref,
        np.argsort(dists_ref_ref, axis=1)[:, : k + 1],
        axis=1,
    )[:, 1:]

    logging.debug(f"dists_ref_ref={dists_ref_ref}")
    logging.debug(f"k_lowest_ref={k_lowest_ref}")

    k_avg_ref = k_lowest_ref.mean(axis=1)
    k_std_ref = k_avg_ref.std(ddof=1)
    k_avg_ref_mean = k_avg_ref.mean()

    logging.debug(f"k_avg_ref={k_avg_ref}")
    logging.debug(f"k_std_ref={k_std_ref}")
    logging.debug(f"k_avg_ref_mean={k_avg_ref_mean}")

    k_avg_probe = np.take_along_axis(
        dists_probe_ref,
        np.argsort(dists_probe_ref, axis=1)[:, :k],
        axis=1,
    ).mean(axis=1)

    logging.debug(f"k_avg_probe={k_avg_probe}")

    z = (k_avg_probe - k_avg_ref_mean) / k_std_ref

    logging.debug(f"z={z}")

    ########################
    # Copyright (c) 2025 Syngenta
    # Contact richard.marchese_robinson [at] syngenta.com
    #########################

    p = 1 - norm.cdf(z)

    return p > alpha
    #######################


def applicability_metadata(col, row, df_ref):
    if col in ["soil_classification", "soil"]:
        return row[col] in df_ref[col].unique()
    max_v = round(df_ref[col].max(), 5)
    min_v = round(df_ref[col].min(), 5)
    return (round(row[col], 5) <= max_v) and (round(row[col], 5) >= min_v)


# def compute_applicability_metadata(
#     df_probe: pd.DataFrame,
#     df_ref: pd.DataFrame,
#     cols: list[str],
# ) -> list[bool]:
#     window = {}
#     for col in cols:
#         window[f"{col}_min"] = df_ref[col].min()
#         window[f"{col}_max"] = df_ref[col].max()

#     return [
#         all(
#             ((row[col] <= window[f"{col}_max"]) and (row[col] >= window[f"{col}_min"]))
#             for col in cols
#         )
#         for _, row in df_probe.iterrows()
#     ]


def compute_applicability_metadata(
    df_probe: pd.DataFrame,
    df_ref: pd.DataFrame,
    cols: list[str],
) -> list[bool]:
    return [
        all(applicability_metadata(col=col, row=row, df_ref=df_ref) for col in cols)
        for _, row in df_probe.iterrows()
    ]


def compute_applicability(
    df_probe: pd.DataFrame,
    df_ref: pd.DataFrame,
    cols: list[str],
    k: int = 5,
    radius: int = 3,
    fp_size: int = 1024,
    alpha: float = 0.05,
):
    df_probe = df_probe.assign(
        mol=lambda x: x.smiles.map(standardized_mol_from_smiles),
    ).copy(deep=True)

    df_ref = df_ref.assign(
        mol=lambda x: x.smiles.map(standardized_mol_from_smiles),
    ).copy(deep=True)
    ms_ref = df_ref.drop_duplicates(subset=["inchi_non_stereo"]).mol.to_list()

    compound_applicability = compute_applicability_compound(
        ms_probe=df_probe.mol.to_list(),
        ms_ref=ms_ref,
        k=k,
        radius=radius,
        fp_size=fp_size,
        alpha=alpha,
    )

    metadata_applicability = compute_applicability_metadata(
        df_probe=df_probe,
        df_ref=df_ref,
        cols=cols,
    )
    return df_probe.assign(
        compound_applicability=compound_applicability,
        metadata_applicability=metadata_applicability,
        applicability=lambda x: (x.compound_applicability & x.metadata_applicability),
    ).drop(labels=["mol"], axis=1)
