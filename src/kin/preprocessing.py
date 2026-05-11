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

from collections.abc import Iterable

import pandas as pd
import torch
from torch_geometric.data import Data

from kin.constants import (
    ALLOWED_ATOM_TYPES,
    ALLOWED_BOND_TYPES,
    ALLOWED_HYBRIDAZATION,
    ALLOWED_SOIL,
    ALLOWED_SOIL_TEXTURAL_CLASS,
)


def one_hot_features(x: float | str, feature_range: Iterable) -> list[float]:
    """Encodes features in a one-hot-style.

    Parameters
    ----------
    x: int or str
        feature to encode
    feature_range: Iterable
        Iterable containing all allowed values for the encoded feature.
        Handling of unknowns not given yet!

    Returns
    -------
    features: List[float]

    """
    return [float(x == f) for f in feature_range]


def featurize_metadata(
    metadata: dict[str, int | float | str],
) -> dict[str, torch.Tensor]:
    """Featurize metadata.

    At the moment, this function is only able to encode 'soil_textural_class'
    as categorical features.

    Update nessecary.

    Numerical values are not scaled yet!

    Parameters
    ----------
    metadata: Dict
        dictionary containing the metadata information.

    Returns
    -------
    Dict[str, torch.Tensor]
        contains only the key 'metadata' and the encoded vector as tensor.

    """
    metadata_tensor = torch.tensor([])

    for k, v in metadata.items():
        if k == "soil_classification":
            metadata_tensor = torch.concat(
                tensors=[
                    metadata_tensor,
                    torch.tensor(
                        one_hot_features(
                            x=v,
                            feature_range=ALLOWED_SOIL_TEXTURAL_CLASS,
                        ),
                    ),
                ],
            )
        elif k == "soil":
            metadata_tensor = torch.concat(
                tensors=[
                    metadata_tensor,
                    torch.tensor(
                        one_hot_features(x=v, feature_range=ALLOWED_SOIL),
                    ),
                ],
            )
        else:
            assert isinstance(
                v,
                (int, float),
            ), (
                f"Input must be either int or float for other arguments, but found {type(v)}"
            )
            metadata_tensor = torch.concat(
                tensors=[metadata_tensor, torch.tensor([v])],
            )

    return metadata_tensor.float()


def mol_to_graph(
    m,
    metadata: torch.Tensor | None = None,
    y: torch.Tensor | None = None,
    c0: float | None = None,
    t: float | None = None,
    hybridization: bool = False,  # noqa: FBT001, FBT002
):
    """Returns a PyG Data object for the parsed RDKit mol.

    Parameters
    ----------
    m
        RDKit molecule
    metadata
        Dict containing experimental (static) metadata.

    Returns
    -------
    g
        PyG Data object

    """
    if metadata is None:
        metadata = torch.FloatTensor()
    if hybridization:
        x = torch.tensor(
            [
                [float(a.GetAtomicNum() == allowed) for allowed in ALLOWED_ATOM_TYPES]
                + [
                    float(a.GetHybridization() == allowed)
                    for allowed in ALLOWED_HYBRIDAZATION
                ]
                for a in m.GetAtoms()
            ],
        )
    else:
        x = torch.tensor(
            [
                [float(a.GetAtomicNum() == allowed) for allowed in ALLOWED_ATOM_TYPES]
                + [
                    float(a.GetHybridization() == allowed)
                    for allowed in ALLOWED_HYBRIDAZATION
                ]
                for a in m.GetAtoms()
            ],
        )

    if metadata.nelement() > 0:
        metadata = metadata.reshape(1, -1).repeat_interleave(x.shape[0], dim=0)
        x = torch.concat([x, metadata], dim=1)

    bonds = torch.tensor(
        [
            [b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondType()]
            for b in m.GetBonds()
        ],
    )
    edge_index = torch.concat([bonds[:, [0, 1]].T, bonds[:, [1, 0]].T], dim=1)
    edge_attr = torch.tensor(
        [
            [float(b.GetBondType() == allowed) for allowed in ALLOWED_BOND_TYPES]
            for b in m.GetBonds()
        ],
    )
    edge_attr = torch.concat([edge_attr, edge_attr])

    g = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        c0=c0,
        metadata=metadata,
        y=y,
        t=t,
    )
    g.validate()
    assert not g.is_directed()
    return g


def get_metadata(s: pd.Series, used_metadata: Iterable):
    return {k: s[k] for k in used_metadata}


def calc_c0(
    df: pd.DataFrame,
) -> pd.DataFrame:
    df = df.copy(deep=True)

    identifiers = ["id_exp", "csn", "soil", "cassette"]
    unique_combs = df[identifiers].drop_duplicates()

    for _, row in unique_combs.iterrows():
        query_0 = f'id_exp == "{row.id_exp}" and csn == "{row.csn}" and soil == "{row.soil}" and cassette == {row.cassette} and t == 0'
        c0_mean = df.query(query_0).percent_recovery.mean()
        query_comb = f'id_exp == "{row.id_exp}" and csn == "{row.csn}" and soil == "{row.soil}" and cassette == {row.cassette}'
        idxs = df.query(query_comb).index

        df.loc[idxs, "c0_mean"] = c0_mean

    return df
