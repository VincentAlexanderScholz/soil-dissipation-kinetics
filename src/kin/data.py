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


"""Contains all classes for datasets and datamodules."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd
import torch
from lightning import LightningDataModule
from rdkit import Chem
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.loader import DataLoader

from . import preprocessing


class TimeCourse(InMemoryDataset):
    def __init__(
        self,
        *,
        root: str | Path,
        used_metadata: Iterable[str],
        source_file: str | Path,
        hybridization: bool = True,
        c0: float | None = None,
        transform: Callable | None = None,
        pre_transform: Callable | None = None,
        pre_filter: Callable | None = None,
    ) -> None:
        self.source_file = source_file
        self.used_metadata = used_metadata
        self.hybridization = hybridization
        self.c0 = c0
        super().__init__(root, transform, pre_transform, pre_filter)
        self.load(self.processed_paths[0])

    @property
    def raw_file_names(self) -> list[str]:
        return [self.source_file]

    @property
    def processed_file_names(self) -> list[str]:
        return ["data.pt"]

    def download(self) -> None:
        # Download to `self.raw_dir`.
        pass

    def process(self) -> None:
        df = pd.read_csv(self.source_file)

        data_list = self.process_data(
            df=df,
            used_metadata=self.used_metadata,
            hybridization=self.hybridization,
        )

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]

        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        self.save(data_list, self.processed_paths[0])

    def process_data(
        self,
        *,
        df: pd.DataFrame,
        used_metadata: Iterable[str] | None = None,
        hybridization: bool = True,
    ) -> list[Data]:
        df = df.copy(deep=True)
        if used_metadata is None:
            used_metadata = []

        if self.c0 is not None:
            df_c0 = df.assign(c0_mean=self.c0)
        else:
            df_c0 = preprocessing.calc_c0(df=df)

        df_c0 = df_c0.query("t != 0")

        return [
            preprocessing.mol_to_graph(
                m=Chem.MolFromSmiles(row.smiles),
                metadata=preprocessing.featurize_metadata(
                    preprocessing.get_metadata(s=row, used_metadata=used_metadata),
                ),
                y=row.percent_recovery,
                c0=row.c0_mean,
                t=row.t,
                hybridization=hybridization,
            )
            for _, row in df_c0.iterrows()
        ]


class TimeCourseDataModule(LightningDataModule):
    def __init__(
        self,
        *,
        data_dir: str | Path,
        data_train: str | Path | None = None,
        data_val: str | Path | None = None,
        data_test: str | Path | None = None,
        batch_size: int | None = None,
        used_metadata: Iterable[str] | None = None,
        hybridization: bool = True,
        c0: float | None = None,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.data_train = Path(data_train) if data_train else None
        self.data_val = Path(data_val) if data_val else None
        self.data_test = Path(data_test) if data_test else None
        self.batch_size = batch_size
        if used_metadata is None:
            self.used_metadata = []
        else:
            self.used_metadata = used_metadata
        self.used_metadata = used_metadata
        self.hybridization = hybridization
        self.c0 = c0
        self.transform = None

    def prepare_data(self) -> None:
        pass

    def setup(self, stage: str) -> None:
        if stage == "fit":
            train_root_path = self.data_dir / "train"
            val_root_path = self.data_dir / "val"

            self.dataset_train = TimeCourse(
                root=train_root_path,
                used_metadata=self.used_metadata,
                source_file=self.data_train,
                hybridization=self.hybridization,
                c0=self.c0,
            )
            self.dataset_val = TimeCourse(
                root=val_root_path,
                used_metadata=self.used_metadata,
                source_file=self.data_val,
                hybridization=self.hybridization,
                c0=self.c0,
            )

        if stage == "test":
            test_root_path = self.data_dir / "test"
            self.dataset_test = TimeCourse(
                root=test_root_path,
                used_metadata=self.used_metadata,
                source_file=self.data_test,
                hybridization=self.hybridization,
                c0=self.c0,
            )

    def train_dataloader(self) -> DataLoader:
        if self.batch_size:
            return DataLoader(self.dataset_train, batch_size=self.batch_size)
        return DataLoader(
            self.dataset_train,
            batch_size=self.dataset_train.len(),
        )

    def val_dataloader(self) -> DataLoader:
        if self.batch_size:
            return DataLoader(self.dataset_val, batch_size=self.batch_size)
        return DataLoader(
            self.dataset_val,
            batch_size=self.dataset_val.len(),
        )

    def test_dataloader(self) -> DataLoader:
        if self.batch_size:
            return DataLoader(self.dataset_test, batch_size=self.batch_size)
        return DataLoader(
            self.dataset_test,
            batch_size=self.dataset_test.len(),
        )


class FittedConstants(InMemoryDataset):
    def __init__(
        self,
        *,
        root: str | Path,
        used_metadata: Iterable[str],
        source_file: str | Path,
        kinetics: str = "SFO",
        hybridization: bool = True,
        c0: float | None = None,
        transform: Callable | None = None,
        pre_transform: Callable | None = None,
        pre_filter: Callable | None = None,
    ):
        self.source_file = source_file
        self.kinetics = kinetics
        self.used_metadata = used_metadata
        self.hybridization = hybridization
        self.c0 = c0

        super().__init__(root, transform, pre_transform, pre_filter)
        self.load(self.processed_paths[0])

    @property
    def raw_file_names(self) -> list[str]:
        return [self.source_file]

    @property
    def processed_file_names(self) -> list[str]:
        return ["data.pt"]

    def download(self) -> None:
        # Download to `self.raw_dir`.
        pass

    def process(self) -> None:
        df = pd.read_csv(self.source_file)
        data_list = self.process_data(
            df=df,
            hybridization=self.hybridization,
            kinetics=self.kinetics,
            used_metadata=self.used_metadata,
        )
        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]

        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        self.save(data_list, self.processed_paths[0])

    def process_data(
        self,
        *,
        df: pd.DataFrame,
        used_metadata: Iterable | None = None,
        hybridization: bool = True,
        kinetics: str = "SFO",
    ) -> list[Data]:
        if used_metadata is None:
            used_metadata = []
        match kinetics:
            case "SFO":
                kinetics_cols = ["k_data"]
            case "DFOP":
                kinetics_cols = ["k1_data", "k2_data", "g_data"]
                df = self.fix_dfop(df=df)
            case "SFORB":
                kinetics_cols = ["k1_data", "k12_data", "k21_data"]

        # df_c0 = preprocessing.calc_c0(df=df).query("t != 0")
        if self.c0 is not None:
            df_c0 = df.assign(c0_mean=self.c0)
        else:
            df_c0 = preprocessing.calc_c0(df=df)
        df_c0 = (
            df_c0.query("t != 0")
            .drop_duplicates(subset=["id_exp", "csn", "soil", "cassette"])
            .reset_index(drop=True)
        )

        return [
            preprocessing.mol_to_graph(
                m=Chem.MolFromSmiles(row.smiles),
                metadata=preprocessing.featurize_metadata(
                    preprocessing.get_metadata(s=row, used_metadata=used_metadata),
                ),
                y=torch.tensor(list(row[kinetics_cols].values)),
                c0=row.c0_mean,
                t=row.t,
                hybridization=hybridization,
            )
            for _, row in df_c0.iterrows()
        ]

    def fix_dfop(self, df: pd.DataFrame) -> pd.DataFrame:
        condition = df["k1_data"] < df["k2_data"]
        k1 = df.loc[condition, ["k1_data"]].to_numpy()
        k2 = df.loc[condition, ["k2_data"]].to_numpy()
        df.loc[condition, ["g_data"]] = 1 - df.loc[condition, ["g_data"]].to_numpy()
        df.loc[condition, ["k1_data"]] = k2
        df.loc[condition, ["k2_data"]] = k1
        return df


class FittedConstantsDataModule(LightningDataModule):
    def __init__(
        self,
        *,
        data_dir: str | Path,
        data_train: str | Path,
        data_val: str | Path,
        data_test: str | Path | None = None,
        batch_size: int | None = None,
        used_metadata: Iterable[str] | None = None,
        hybridization: bool = True,
        c0: float | None = None,
        kinetics: str = "SFO",
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.data_train = Path(data_train)
        self.data_val = Path(data_val)
        self.data_test = Path(data_test)
        self.batch_size = batch_size
        if used_metadata is None:
            self.used_metadata = []
        else:
            self.used_metadata = used_metadata
        self.kinetics = kinetics
        self.hybridization = hybridization
        self.c0 = c0
        self.transform = None

    def prepare_data(self) -> None:
        pass

    def setup(self, stage: str) -> None:
        if stage == "fit":
            train_root_path = self.data_dir / "train"
            val_root_path = self.data_dir / "val"
            self.dataset_train = FittedConstants(
                root=train_root_path,
                used_metadata=self.used_metadata,
                source_file=self.data_train,
                hybridization=self.hybridization,
                kinetics=self.kinetics,
                c0=self.c0,
            )
            self.dataset_val = FittedConstants(
                root=val_root_path,
                used_metadata=self.used_metadata,
                source_file=self.data_val,
                hybridization=self.hybridization,
                kinetics=self.kinetics,
                c0=self.c0,
            )

        if stage == "test":
            test_root_path = self.data_dir / "test"
            self.dataset_test = FittedConstants(
                root=test_root_path,
                used_metadata=self.used_metadata,
                source_file=self.data_test,
                hybridization=self.hybridization,
                kinetics=self.kinetics,
                c0=self.c0,
            )

    def train_dataloader(self) -> DataLoader:
        if self.batch_size:
            return DataLoader(self.dataset_train, batch_size=self.batch_size)
        return DataLoader(
            self.dataset_train,
            batch_size=self.dataset_train.len(),
        )

    def val_dataloader(self) -> DataLoader:
        if self.batch_size:
            return DataLoader(self.dataset_val, batch_size=self.batch_size)
        return DataLoader(
            self.dataset_val,
            batch_size=self.dataset_val.len(),
        )

    def test_dataloader(self) -> DataLoader:
        if self.batch_size:
            return DataLoader(self.dataset_test, batch_size=self.batch_size)
        return DataLoader(
            self.dataset_test,
            batch_size=self.dataset_test.len(),
        )


def setup_datamodule(
    datamodule_path: Path,
    raw_data_path: Path,
    used_metadata: Iterable[str],
    batch_size: int | None = None,
    hybridization: bool = True,
    c0: float | None = None,
    **kwargs,
):
    data_train = Path(raw_data_path) / "train.csv"
    data_val = Path(raw_data_path) / "val.csv"
    data_test = Path(raw_data_path) / "test.csv"

    dm = TimeCourseDataModule(
        data_dir=datamodule_path,
        data_train=data_train,
        data_val=data_val,
        data_test=data_test,
        used_metadata=used_metadata,
        batch_size=batch_size,
        hybridization=hybridization,
        c0=c0,
    )
    dm.setup("fit")
    # dm.setup("test")

    return dm


def setup_datamodule_constants(
    datamodule_path: Path,
    raw_data_path: Path,
    used_metadata: Iterable[str],
    batch_size: int | None = None,
    hybridization: bool = True,  # noqa: FBT001, FBT002
    kinetics: str = "SFO",
    c0: float | None = None,
    **kwargs,
):
    data_train = Path(raw_data_path) / "train.csv"
    data_val = Path(raw_data_path) / "val.csv"
    data_test = Path(raw_data_path) / "test.csv"

    dm = FittedConstantsDataModule(
        data_dir=datamodule_path,
        data_train=data_train,
        data_val=data_val,
        data_test=data_test,
        used_metadata=used_metadata,
        batch_size=batch_size,
        hybridization=hybridization,
        kinetics=kinetics,
        c0=c0,
    )
    dm.setup("fit")
    # dm.setup("test")

    return dm
