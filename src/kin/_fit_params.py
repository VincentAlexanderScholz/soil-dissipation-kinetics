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


from pathlib import Path

import pandas as pd
import rich_click as click
from joblib import Parallel, delayed
from tqdm import tqdm

from kin.utils import calculate_params


def fit_params_dataset_(
    df: pd.DataFrame,
    t: str = "t",
    r: str = "percent_recovery",
    system: str = "sfo",
):
    params = calculate_params(df=df, t=t, r=r, system=system)
    for key, val in params.items():
        df[key] = val
    return df


def fit_params_dataset(
    df: pd.DataFrame,
    t: str = "t",
    r: str = "percent_recovery",
    system: str = "sfo",
    n_jobs: int = 4,
) -> pd.DataFrame:
    df = df.copy(deep=True)
    identifier = ["id_exp", "csn", "cassette", "soil"]
    df_fit = pd.concat(
        Parallel(n_jobs=n_jobs)(
            delayed(fit_params_dataset_)(df=df_, t=t, r=r, system=system)
            for _, df_ in tqdm(df.groupby(identifier))
        ),
    ).reset_index()
    match system:
        case "sfo":
            name_map = {"k_sfo": "k_data", "m0_sfo": "m0_data"}
        case "dfop":
            name_map = {
                "k1_dfop": "k1_data",
                "k2_dfop": "k2_data",
                "g_dfop": "g_data",
                "m0_dfop": "m0_data",
            }

        case "sforb":
            name_map = {
                "k1_sforb": "k1_data",
                "k12_sforb": "k12_data",
                "k21_sforb": "k21_data",
                "m0_sforb": "m0_data",
            }

    return df_fit.rename(name_map, axis=1)


@click.command()
@click.option(
    "--system",
    required=True,
    type=click.Choice(["SFO", "SFORB", "DFOP"]),
    help="Select system of ODEs.",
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
    help="Path to save data with fitted parameters.",
)
@click.option(
    "--n_jobs",
    required=False,
    type=int,
    default=4,
    help="Number of jobs (parallelisation). Default is 4.",
)
def main(
    system: str,
    data: str | Path,
    out: str | Path,
    n_jobs: int,
) -> None:
    """Compoute parameters using scipy.optimize.curve_fit."""
    data = Path(data)
    out = Path(out)
    assert data.suffix == ".csv"
    assert out.suffix == ".csv"

    out.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data)
    df_fit = fit_params_dataset(
        df=df,
        t="t",
        r="percent_recovery",
        system=system.lower(),
        n_jobs=n_jobs,
    )
    df_fit.to_csv(out, index=False)


if __name__ == "__main__":
    main()
