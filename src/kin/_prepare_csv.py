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
from rdkit import Chem, RDLogger

from kin.utils import standardized_mol_from_smiles

lg = RDLogger.logger()
lg.setLevel(RDLogger.CRITICAL)
RDLogger.DisableLog("rdApp.info")


@click.command()
@click.option("--train", type=str, help="/path/to/unprepared/train.csv")
@click.option("--query", type=str, help="/path/to/query.csv")
@click.option("--out", type=str, help="/path/to/prepared/query.csv")
def main(train: str | Path, query: str | Path, out: str | Path) -> None:
    """Prepare the experimantal data.

    Will scale the columns 'sand', 'silt' and 'clay' between 0 and 1.
    Will normalize and scale the columns 'om', 'cec', 'ph_cacl2', 'moisture'.
    Will substitute the value 'flooded soil' with '100' in 'moisture.
    """
    train = Path(train).resolve()
    query = Path(query).resolve()
    out = Path(out).resolve()
    assert out.suffix == ".csv"

    df_train = pd.read_csv(train)
    df_query = pd.read_csv(query)

    # get Inchis
    # they are not nessecary for training or validation, but are used for grouping the performance per compound ignoring the stereochemistry
    df_query = df_query.assign(
        mol=lambda x: x.smiles.map(standardized_mol_from_smiles),
        inchi=lambda x: x.mol.map(Chem.MolToInchi),
        inchi_non_stereo=lambda x: x.mol.map(lambda m: Chem.MolToInchi(m, "-SNon")),
    ).drop(["mol"], axis=1)

    # insert 100 for flooded
    mask = df_train["moisture"] == "flooded soil"
    df_train.loc[mask, "moisture"] = 100
    df_train.moisture = df_train.moisture.astype(int)

    mask = df_query["moisture"] == "flooded soil"
    df_query.loc[mask, "moisture"] = 100
    df_query.moisture = df_query.moisture.astype(int)

    df_query = df_query.assign(
        sand=lambda x: x.sand * 0.01,
        silt=lambda x: x.silt * 0.01,
        clay=lambda x: x.clay * 0.01,
    )

    # scale
    cols = ["om", "cec", "ph_cacl2", "moisture"]
    for col in cols:
        mean = df_train[col].mean()
        var = df_train[col].std(ddof=0)
        df_query[col] = (df_query[col] - mean) / var

    df_query.to_csv(out, index=False)


if __name__ == "__main__":
    main()
