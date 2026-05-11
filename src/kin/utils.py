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


from itertools import chain, combinations

import numpy as np
import pandas as pd
import torch
from chembl_structure_pipeline import standardize_mol
from lightning import seed_everything as seed_everything_lightning
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import curve_fit
from scipy.stats import pearsonr
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from torch_geometric.seed import seed_everything as seed_everything_pyg
from tqdm import tqdm

from kin.constants import ALLOWED_ATOM_TYPES, ALLOWED_BOND_TYPES


def get_meta_data_dict() -> dict[str, list[str]]:
    metas_sand_silt_clay = [
        ["om"],
        ["cec"],
        ["ph_cacl2"],
        ["moisture"],
        ["sand", "silt", "clay"],
    ]
    metas_soil_clf = [
        ["om"],
        ["cec"],
        ["ph_cacl2"],
        ["moisture"],
        ["soil_classification"],
    ]

    n = len(metas_sand_silt_clay)
    assert n == len(metas_soil_clf)

    st_soil = {
        "no_meta": [],
        "soil": ["soil"],
    }
    sand_silt_clay_ = list(
        chain(*[list(combinations(metas_sand_silt_clay, r)) for r in range(1, n + 1)]),
    )
    soil_clf_ = list(
        chain(*[list(combinations(metas_soil_clf, r)) for r in range(1, n + 1)]),
    )
    l = lambda c: list(chain(*c))
    sand_silt_clay = {"-".join(c): c for c in list(map(l, sand_silt_clay_))}
    soil_clf = {"-".join(c): c for c in list(map(l, soil_clf_))}

    return {**st_soil, **sand_silt_clay, **soil_clf}


def remove_stereochemistry(smi: str) -> str:
    """Remove stereochemistry from a SMILES string.

    Parameters
    ----------
    smi: str
        SMILES to process

    Returns
    -------
    Non isomeric SMILES

    """
    return Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=False)


def standardized_mol_from_smiles(s: str) -> Chem.Mol:
    """Get standardized mol from SMILES.

    Parameters
    ----------
    s: str
        SMILES to process

    Returns
    -------
    Mol object standardized using the ChEMBL Structure Pipeline.

    """
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    return standardize_mol(m)


def sfo(t: float, m0: float, k: float) -> float:
    return m0 * np.exp(-k * t)


def dt50(k: float) -> float:
    return np.log(2) / k


def dfop(t: float, k1: float, k2: float, g: float, m0: float) -> float:
    return m0 * (g * np.exp(-1 * k1 * t) + (1 - g) * np.exp(-1 * k2 * t))


def sforb(t: float, k1: float, k12: float, k21: float, m0: float):
    b1 = (
        0.5 * (k12 + k21 + k1)
        + (0.25 * (k12 + k21 + k1) ** 2 + k12 * k21 - (k12 + k1) * k21) ** 0.5
    )
    b2 = (
        0.5 * (k12 + k21 + k1)
        - (0.25 * (k12 + k21 + k1) ** 2 + k12 * k21 - (k12 + k1) * k21) ** 0.5
    )
    return m0 * (
        (k12 + k21 - b1) / (b2 - b1) * np.exp(-1 * b1 * t)
        + (k12 + k21 - b2) / (b1 - b2) * np.exp(-1 * b2 * t)
    )


vector_sfo = np.vectorize(sfo)
vector_dfop = np.vectorize(dfop)
vector_sforb = np.vectorize(sforb)


def morgan(ms, n_bits: int = 1024, radius: int = 2) -> np.ndarray:
    fpgen = AllChem.GetMorganGenerator(fpSize=n_bits, radius=radius)
    return np.array([fpgen.GetFingerprintAsNumPy(m) for m in ms])


def check_mol(m) -> bool:
    if m is None:
        return False

    atomic_nums = [a.GetAtomicNum() for a in m.GetAtoms()]
    bonds = [int(b.GetBondType()) for b in m.GetBonds()]

    diff_atoms = np.setdiff1d(atomic_nums, ALLOWED_ATOM_TYPES)
    diff_bonds = np.setdiff1d(bonds, ALLOWED_BOND_TYPES)

    return (diff_atoms.size == 0) and (diff_bonds.size == 0)


def calculate_params_sfo(
    df: pd.DataFrame,
    t: str = "t",
    r: str = "percent_recovery",
):
    (
        p_opt,
        _,
    ) = curve_fit(
        f=sfo,
        xdata=df[t],
        ydata=df[r],
        maxfev=100000,
        # maxfev=10,
        bounds=((0, 0), (np.inf, 2)),
        p0=(100, 0.05),
    )
    m0_sfo, k_sfo = p_opt
    return {"k_sfo": k_sfo, "m0_sfo": m0_sfo}


def calculate_params_sforb(
    df: pd.DataFrame,
    t: str = "t",
    r: str = "percent_recovery",
):
    (
        p_opt,
        _,
    ) = curve_fit(
        f=sforb,
        xdata=df[t],
        ydata=df[r],
        maxfev=100000,
        bounds=((0, 0, 0, 0), (2, 2, 2, np.inf)),
        p0=(0.05, 0.05, 0.05, 100),
    )
    k1_sforb, k12_sforb, k21_sforb, m0_sforb = p_opt
    return {
        "k1_sforb": k1_sforb,
        "k12_sforb": k12_sforb,
        "k21_sforb": k21_sforb,
        "m0_sforb": m0_sforb,
    }


def calculate_params_dfop(
    df: pd.DataFrame,
    t: str = "t",
    r: str = "percent_recovery",
):
    (
        p_opt,
        _,
    ) = curve_fit(
        f=dfop,
        xdata=df[t],
        ydata=df[r],
        maxfev=100000,
        bounds=((0, 0, 0, 0), (2, 2, 1, np.inf)),
        p0=(0.05, 0.05, 0.5, 100),
    )
    k1_dfop, k2_dfop, g_dfop, m0_dfop = p_opt
    return {
        "k1_dfop": k1_dfop,
        "k2_dfop": k2_dfop,
        "g_dfop": g_dfop,
        "m0_dfop": m0_dfop,
    }


def calculate_params(
    df: pd.DataFrame,
    t: str = "t",
    r: str = "percent_recovery",
    system: str = "sfo",
) -> dict[str, float]:
    match system:
        case "sfo":
            params = calculate_params_sfo(df=df, t=t, r=r)
        case "sforb":
            params = calculate_params_sforb(df=df, t=t, r=r)
        case "dfop":
            params = calculate_params_dfop(df=df, t=t, r=r)
        case _:
            raise ValueError
    return params


def search_dtx_dfop(
    x,
    k1,
    k2,
    g,
    y0,
    delta_t,
    eps=1e-5,
    max_iterations_bracket: int = 1e6,
):
    t1, t2 = 0, 0 + delta_t
    y_50 = y0 * (1 - x * 0.01)
    idx = 0
    while True:
        if idx > max_iterations_bracket:
            return None
        y_t = dfop(t2, k1, k2, g, y0)
        if (y_t >= y_50 - eps) and (y_t <= y_50 + eps):
            return t2
        if y_t > y_50:
            t1 = t2
            t2 = t2 + 2 * delta_t
        # if y_t < y_50:
        else:
            break
        idx += 1
    while True:
        idx += 1
        t_eval = (t2 - t1) * 0.5 + t1
        y_eval = dfop(t_eval, k1, k2, g, y0)
        if (y_eval >= y_50 - eps) and (y_eval <= y_50 + eps):
            return t_eval
        if y_eval < y_50:
            t2 = t_eval
        # if y_eval > y_50:
        else:
            t1 = t_eval


def search_dtx_sforb(
    x,
    k1,
    k12,
    k21,
    y0,
    delta_t: int = 1e2,
    eps: float = 1e-5,
    max_iterations_bracket: int = 1e6,
):
    t1, t2 = 0, 0 + delta_t
    y_50 = y0 * (1 - x * 0.01)
    idx = 0
    while True:
        if idx > max_iterations_bracket:
            return None
        y_t = sforb(t2, k1, k12, k21, y0)
        if (y_t >= y_50 - eps) and (y_t <= y_50 + eps):
            return t2
        if y_t > y_50:
            t1 = t2
            t2 = t2 + 2 * delta_t
        # if y_t < y_50:
        else:
            break
        idx += 1
    while True:
        idx += 1
        t_eval = (t2 - t1) * 0.5 + t1
        y_eval = sforb(t_eval, k1, k12, k21, y0)
        if (y_eval >= y_50 - eps) and (y_eval <= y_50 + eps):
            return t_eval
        if y_eval < y_50:
            t2 = t_eval
        # if y_eval > y_50:
        else:
            t1 = t_eval


def compute_dt50_dt90_sforb(
    df: pd.DataFrame,
    k1: str,
    k12: str,
    k21: str,
    eps: float,
    delta_t: int = 100,
    max_interations_bracket: int = 1e6,
) -> pd.DataFrame:
    dt50 = [
        search_dtx_sforb(
            x=50,
            k1=row[k1],
            k12=row[k12],
            k21=row[k21],
            y0=row.m0_data,
            delta_t=delta_t,
            eps=eps,
            max_iterations_bracket=max_interations_bracket,
        )
        for _, row in tqdm(df.iterrows(), total=df.shape[0])
    ]
    dt90 = [
        search_dtx_sforb(
            x=90,
            k1=row[k1],
            k12=row[k12],
            k21=row[k21],
            y0=row.m0_data,
            delta_t=delta_t,
            eps=eps,
            max_iterations_bracket=max_interations_bracket,
        )
        for _, row in tqdm(df.iterrows(), total=df.shape[0])
    ]
    df = df.assign(
        dt50_data=dt50,
        dt90_data=dt90,
        dt90_dt50_data=lambda x: x.dt90_data / x.dt50_data,
    )
    df.loc[df.dt90_data.isna(), "dt90_data"] = np.inf
    df.loc[df.dt50_data.isna(), "dt50_data"] = np.inf
    df.loc[df.dt90_dt50_data.isna(), "dt90_dt50_data"] = np.inf
    return df


def compute_dt50_dt90_dfop(
    df: pd.DataFrame,
    k1: str,
    k2: str,
    g: str,
    eps: float,
    delta_t: int = 100,
    max_interations_bracket: int = 1e6,
) -> pd.DataFrame:
    dt50 = [
        search_dtx_dfop(
            x=50,
            k1=row[k1],
            k2=row[k2],
            g=row[g],
            y0=row.m0_data,
            delta_t=delta_t,
            eps=eps,
            max_iterations_bracket=max_interations_bracket,
        )
        for _, row in tqdm(df.iterrows(), total=df.shape[0])
    ]
    dt90 = [
        search_dtx_dfop(
            x=90,
            k1=row[k1],
            k2=row[k2],
            g=row[g],
            y0=row.m0_data,
            delta_t=delta_t,
            eps=eps,
            max_iterations_bracket=max_interations_bracket,
        )
        for _, row in tqdm(df.iterrows(), total=df.shape[0])
    ]
    df = df.assign(
        dt50_data=dt50,
        dt90_data=dt90,
        dt90_dt50_data=lambda x: x.dt90_data / x.dt50_data,
    )
    df.loc[df.dt90_data.isna(), "dt90_data"] = np.inf
    df.loc[df.dt50_data.isna(), "dt50_data"] = np.inf
    df.loc[df.dt90_dt50_data.isna(), "dt90_dt50_data"] = np.inf
    return df


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    seed_everything_pyg(seed)
    seed_everything_lightning(seed, workers=True)


def clf_report(y_pred, y_true):
    # dtx_pred_thr = np.where(y_pred <= thr, 1, 0)
    # dtx_true_thr = np.where(y_true <= thr, 1, 0)

    mcc = matthews_corrcoef(
        y_true=y_true,
        y_pred=y_pred,
    )
    acc = accuracy_score(
        y_true=y_true,
        y_pred=y_pred,
    )
    f1 = f1_score(
        y_true=y_true,
        y_pred=y_pred,
    )
    ba = balanced_accuracy_score(
        y_true=y_true,
        y_pred=y_pred,
    )
    return mcc, acc, f1, ba


def regr_report(y_pred, y_true):
    r2 = r2_score(y_true=y_true, y_pred=y_pred)
    mae = mean_absolute_error(y_true=y_true, y_pred=y_pred)
    mse = mean_squared_error(y_true=y_true, y_pred=y_pred)
    rmse = root_mean_squared_error(y_true=y_true, y_pred=y_pred)
    r = pearsonr(x=y_true, y=y_pred).statistic
    return r2, mae, mse, rmse, r


def regr_report_grouped(df_pred: pd.DataFrame, keys: list[str] = ["csn", "soil"]):
    dfs = [df for _, df in df_pred.groupby(keys)]
    maes = [
        mean_absolute_error(
            y_true=df.percent_recovery.to_numpy(),
            y_pred=df.percent_recovery_pred.to_numpy(),
        )
        for df in dfs
    ]
    mean_mae = np.mean(maes)
    mean_mae_sd = np.std(maes, ddof=1)
    mses = [
        mean_squared_error(
            y_true=df.percent_recovery.to_numpy(),
            y_pred=df.percent_recovery_pred.to_numpy(),
        )
        for df in dfs
    ]
    mean_mse = np.mean(mses)
    mean_mse_sd = np.std(mses, ddof=1)
    r2s = [
        r2_score(
            y_true=df.percent_recovery.to_numpy(),
            y_pred=df.percent_recovery_pred.to_numpy(),
        )
        for df in dfs
        if df.shape[0] > 1
    ]
    mean_r2 = np.mean(r2s)
    mean_r2_sd = np.std(r2s, ddof=1)
    return mean_mae, mean_mae_sd, mean_mse, mean_mse_sd, mean_r2, mean_r2_sd
