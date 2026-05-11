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


import os
from collections import OrderedDict
from pathlib import Path

import lightning as L
import optuna
import torch
from lightning.pytorch import loggers
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from torch.nn import (
    BatchNorm1d,
    Linear,
    ModuleList,
    MSELoss,
    Sequential,
)
from torch.optim import AdamW
from torch_geometric.nn import GINConv, global_add_pool
from torchmetrics import MeanAbsoluteError, R2Score


class Activation(torch.nn.Module):
    def __init__(
        self,
        activation: str,
    ) -> None:
        super().__init__()
        if activation == "ReLU":
            self.layer = torch.nn.ReLU()
        elif activation == "ELU":
            self.layer = torch.nn.ELU()
        elif activation == "LeakyReLU":
            self.layer = torch.nn.LeakyReLU()
        else:
            msg = (
                "Invalid layer name parsed - choose from 'ReLU', 'ELU', and 'LeakyReLU'"
            )
            raise ValueError(msg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class MLP(torch.nn.Module):
    def __init__(
        self,
        *,
        in_features: int,
        out_features: int = 512,
        n_lin: int = 3,
        batch_norm: bool = True,
        activation: str = "ReLU",
    ) -> None:
        super().__init__()
        assert isinstance(n_lin, int)
        assert n_lin >= 1
        assert isinstance(batch_norm, bool)
        assert isinstance(in_features, int)
        assert isinstance(out_features, int)
        self.in_features = in_features
        self.out_features = out_features
        self.n_lin = n_lin
        self.batch_norm = batch_norm
        self.activation = activation

        module_dict = OrderedDict()
        for n in range(n_lin):
            if n == 0:
                module_dict["lin_0"] = Linear(
                    in_features=in_features,
                    out_features=out_features,
                )
            else:
                module_dict[f"lin_{n}"] = Linear(
                    in_features=out_features,
                    out_features=out_features,
                )
            if self.batch_norm:
                module_dict[f"batch_norm_{n}"] = BatchNorm1d(num_features=out_features)
            module_dict[f"activation_{n}"] = Activation(activation=activation)
        self._mlp = Sequential(module_dict)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._mlp(x)


class GINBlock(torch.nn.Module):
    def __init__(
        self,
        *,
        in_features: int = 9,
        out_features: int = 32,
        hidden: int = 64,
        activation: str = "ReLU",
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        assert isinstance(batch_norm, bool)
        assert isinstance(in_features, int)
        assert isinstance(out_features, int)
        assert isinstance(hidden, int)
        self.in_features = in_features
        self.out_features = out_features
        self.hidden = hidden
        self.activation = activation
        self.batch_norm = batch_norm

        if self.batch_norm:
            self.batch_norm_layer = BatchNorm1d(num_features=self.out_features)
        self.activation_layer = Activation(activation=self.activation)
        self.mlp = self.build_mlp()
        self.conv_layer = GINConv(nn=self.mlp)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv_layer(x=x, edge_index=edge_index)
        if self.batch_norm:
            x = self.batch_norm_layer(x)
            x = self.activation_layer(x)
        else:
            x = self.activation_layer(x)
        return x

    def build_mlp(self) -> Sequential:
        lin_layer = Linear(in_features=self.in_features, out_features=self.hidden)
        out_layer = Linear(in_features=self.hidden, out_features=self.out_features)
        activation_layer = Activation(activation=self.activation)
        if self.batch_norm:
            bn_layer = BatchNorm1d(num_features=self.hidden)
            module_dict = OrderedDict(
                [
                    ("input_linear", lin_layer),
                    ("batch_norm", bn_layer),
                    ("activation", activation_layer),
                    ("output_layer", out_layer),
                ],
            )
        else:
            module_dict = OrderedDict(
                [
                    ("input_linear", lin_layer),
                    ("activation", activation_layer),
                    ("output_layer", out_layer),
                ],
            )
        return Sequential(module_dict)


class GINEncoder(torch.nn.Module):
    def __init__(
        self,
        *,
        node_dim: int = 9,
        hidden_channels: int = 64,
        hidden_dim_conv_mlp: int = 128,
        batch_norm: bool = True,
        n_conv: int = 3,
        activation: str = "ReLU",
        **kwargs,
    ) -> None:
        super().__init__()
        assert isinstance(node_dim, int)
        assert isinstance(hidden_channels, int)
        assert isinstance(hidden_dim_conv_mlp, int)
        assert isinstance(batch_norm, bool)
        assert isinstance(n_conv, int)
        self.node_dim = node_dim
        self.hidden_channels = hidden_channels
        self.hidden_dim_conv_mlp = hidden_dim_conv_mlp
        self.batch_norm = batch_norm
        self.n_conv = n_conv
        self.activation = activation

        self.conv = ModuleList(
            [
                (
                    GINBlock(
                        in_features=self.node_dim,
                        out_features=self.hidden_channels,
                        hidden=self.hidden_dim_conv_mlp,
                        activation=self.activation,
                        batch_norm=self.batch_norm,
                    )
                    if i == 0
                    else GINBlock(
                        in_features=self.hidden_channels,
                        out_features=self.hidden_channels,
                        hidden=self.hidden_dim_conv_mlp,
                        activation=self.activation,
                        batch_norm=self.batch_norm,
                    )
                )
                for i in range(self.n_conv)
            ],
        )

    def forward(self, batch) -> torch.Tensor:
        x = batch.x
        for conv in self.conv:
            x = conv(x=x, edge_index=batch.edge_index)
        return x


class GIN(torch.nn.Module):
    def __init__(
        self,
        *,
        node_dim: int = 9,
        output_dim: int = 1,
        hidden_channels: int = 64,
        hidden_dim_conv_mlp: int = 128,
        hidden_dim: int = 512,
        batch_norm: bool = True,
        n_conv: int = 3,
        n_lin: int = 2,
        activation: str = "ReLU",
        **kwargs,
    ) -> None:
        super().__init__()
        assert isinstance(node_dim, int)
        assert isinstance(output_dim, int)
        assert isinstance(hidden_channels, int)
        assert isinstance(hidden_dim_conv_mlp, int)
        assert isinstance(hidden_dim, int)
        assert isinstance(batch_norm, bool)
        assert isinstance(n_conv, int)
        assert isinstance(n_lin, int)
        self.node_dim = node_dim
        self.output_dim = output_dim
        self.hidden_channels = hidden_channels
        self.hidden_dim_conv_mlp = hidden_dim_conv_mlp
        self.hidden_dim = hidden_dim
        self.batch_norm = batch_norm
        self.n_conv = n_conv
        self.n_lin = n_lin
        self.activation = activation

        self.embedding_size = self.hidden_channels
        self.encoder = GINEncoder(
            node_dim=self.node_dim,
            hidden_channels=self.hidden_channels,
            hidden_dim_conv_mlp=hidden_dim_conv_mlp,
            batch_norm=self.batch_norm,
            n_conv=self.n_conv,
            activation=self.activation,
        )
        self.mlp = MLP(
            in_features=self.embedding_size,
            out_features=self.hidden_dim,
            n_lin=self.n_lin,
            batch_norm=self.batch_norm,
            activation=self.activation,
        )
        self.out = Linear(
            in_features=self.hidden_dim,
            out_features=self.output_dim,
        )

    def forward(self, batch) -> torch.Tensor:
        h = self.encoder(batch)
        h = global_add_pool(h, batch=batch.batch)

        h = self.mlp(h)
        return self.out(h)


# $ [A] = [A]_0 e^{-kt} $
class SFO(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c0: torch.Tensor,
    ) -> torch.Tensor:
        x = x.relu()
        t = t.reshape((-1, 1))
        c0 = c0.reshape((-1, 1))
        return torch.mul(c0, torch.exp(torch.mul(-x, t)))


class SFOPrepare(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.relu()


# $ [A] = [A]_0(ge^{-k_{1}t}+(1-g)e^{-k_{2}t}) $
# $ \frac{dA}{dt} = -\frac{k_{1}ge^{-k_{1}t}+k_{2}(1-g)e^{-k_{2}t}}{ge^{-k_{1}t}+(1-g)e^{-k_{2}t}}A $
# cave no analytical solution for DTx
class DFOP(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c0: torch.Tensor,
    ) -> torch.Tensor:
        t = t.reshape((-1, 1))
        c0 = c0.reshape((-1, 1))
        k1 = x[:, 0].reshape((-1, 1)).relu()
        k2 = x[:, 1].reshape((-1, 1)).relu()
        g = x[:, 2].reshape((-1, 1)).sigmoid()

        return torch.mul(
            c0,
            torch.add(
                torch.mul(g, torch.exp(torch.mul(-k1, t))),
                torch.mul(torch.subtract(1, g), torch.exp(torch.mul(-k2, t))),
            ),
        )


class DFOPPrepare(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x[:, [0, 1]] = x[:, [0, 1]].relu()
        x[:, 2] = x[:, 2].sigmoid()
        return x


class SFORB(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c0: torch.Tensor,
    ) -> torch.Tensor:
        t = t.reshape((-1, 1))
        c0 = c0.reshape((-1, 1))
        x = x.relu() + 1e-8

        k1 = x[:, 0].reshape((-1, 1))
        k12 = x[:, 1].reshape((-1, 1))
        k21 = x[:, 2].reshape((-1, 1))

        k12_k21_k1 = torch.add(torch.add(k12, k21), k1)

        radicand_1 = torch.mul(0.25, torch.square(k12_k21_k1))
        radicand_2 = torch.mul(k12, k21)
        radicand_3 = torch.mul(torch.add(k12, k1), k21)

        b_term_1 = torch.mul(0.5, k12_k21_k1)
        b_term_2 = torch.sqrt(
            torch.add(radicand_1, torch.subtract(radicand_2, radicand_3)),
        )

        b1 = torch.add(b_term_1, b_term_2)
        b2 = torch.subtract(b_term_1, b_term_2)

        e_b1 = torch.exp(torch.mul(-b1, t))
        e_b2 = torch.exp(torch.mul(-b2, t))

        c_term_1 = torch.divide(
            torch.add(k12, torch.subtract(k21, b1)),
            torch.subtract(b2, b1),
        )
        c_term_2 = torch.divide(
            torch.add(k12, torch.subtract(k21, b2)),
            torch.subtract(b1, b2),
        )

        c_summand_1 = torch.mul(c_term_1, e_b1)
        c_summand_2 = torch.mul(c_term_2, e_b2)

        return torch.mul(c0, torch.add(c_summand_1, c_summand_2))


class SFORBPrepare(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.relu()


class LitTimeCourseGIN(L.LightningModule):
    """Lightning model for predicting the time course."""

    def __init__(
        self,
        kinetics: str = "SFO",
        node_dim: int = 9,
        hidden_channels: int = 64,
        hidden_dim: int = 512,
        hidden_dim_conv_mlp: int = 64,
        batch_norm: bool = False,  # noqa: FBT001, FBT002
        n_conv: int = 3,
        n_lin: int = 2,
        activation: str = "ReLU",
        learning_rate: float = 0.001,
        weight_decay: float = 0,
    ) -> None:
        super().__init__()
        self.kinetics = kinetics
        self.node_dim = node_dim
        self.hidden_channels = hidden_channels
        self.hidden_dim = hidden_dim
        self.hidden_dim_conv_mlp = hidden_dim_conv_mlp
        self.batch_norm = batch_norm
        self.n_conv = n_conv
        self.n_lin = n_lin
        self.activation = activation

        match kinetics:
            case "SFO":
                self.kinetics_model = SFO()
                self.num_parameters_out = 1
            case "DFOP":
                self.kinetics_model = DFOP()
                self.num_parameters_out = 3
            case "SFORB":
                self.kinetics_model = SFORB()
                self.num_parameters_out = 3
            case _:
                msg = "No such model exists. Use one of: 'SFO', 'DFOP', 'SFORB'."
                raise ValueError(msg)

        self.structure_model = GIN(
            node_dim=self.node_dim,
            output_dim=self.num_parameters_out,
            hidden_channels=self.hidden_channels,
            hidden_dim_conv_mlp=self.hidden_dim_conv_mlp,
            hidden_dim=self.hidden_dim,
            batch_norm=self.batch_norm,
            n_conv=self.n_conv,
            n_lin=self.n_lin,
            activation=self.activation,
        )

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        self.mse_train = MSELoss()
        self.mse_val = MSELoss()
        self.mae_train = MeanAbsoluteError()
        self.mae_val = MeanAbsoluteError()
        self.r2_train = R2Score()
        self.r2_val = R2Score()

        self.save_hyperparameters()

    def forward(self, batch, batch_idx=None) -> torch.Tensor:
        return self.kinetics_model(self.structure_model(batch), t=batch.t, c0=batch.c0)

    def training_step(self, batch, batch_idx):
        y_pred = self.forward(batch=batch, batch_idx=batch_idx)
        y_pred = y_pred.flatten()
        y_true = batch.y.flatten()

        loss = self.mse_train(y_pred, y_true)
        self.log("train_mse", loss, batch_size=batch.num_graphs)
        self.mae_train(y_pred, y_true)
        self.r2_train(y_pred, y_true)

        self.log("train_loss", loss, batch_size=batch.num_graphs)
        self.log("train_mae", self.mae_train, batch_size=batch.num_graphs)
        self.log("train_r2", self.r2_train, batch_size=batch.num_graphs)
        return loss

    def validation_step(self, batch, batch_idx) -> None:
        y_pred = self.forward(batch=batch, batch_idx=batch_idx)
        y_pred = y_pred.flatten()
        y_true = batch.y.flatten()

        loss = self.mse_val(y_pred, y_true)
        self.log("val_mse", loss, batch_size=batch.num_graphs)
        self.mae_val(y_pred, y_true)
        self.r2_val(y_pred, y_true)

        self.log("val_loss", loss, batch_size=batch.num_graphs)
        self.log("val_mae", self.mae_val, batch_size=batch.num_graphs)
        self.log("val_r2", self.r2_val, batch_size=batch.num_graphs)

    def predict_step(self, batch, batch_idx) -> torch.Tensor:
        return self.forward(batch=batch, batch_idx=batch_idx).flatten()

    def configure_optimizers(self) -> AdamW:
        return AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )


class LitParameterGIN(L.LightningModule):
    def __init__(
        self,
        kinetics: str = "SFO",
        node_dim: int = 9,
        hidden_channels: int = 64,
        hidden_dim: int = 512,
        hidden_dim_conv_mlp: int = 64,
        batch_norm: bool = False,  # noqa: FBT001, FBT002
        n_conv: int = 3,
        n_lin: int = 2,
        activation: str = "ReLU",
        learning_rate: float = 0.001,
        weight_decay: float = 0,
    ) -> None:
        super().__init__()
        self.kinetics = kinetics
        self.node_dim = node_dim
        self.hidden_channels = hidden_channels
        self.hidden_dim = hidden_dim
        self.hidden_dim_conv_mlp = hidden_dim_conv_mlp
        self.batch_norm = batch_norm
        self.n_conv = n_conv
        self.n_lin = n_lin
        self.activation = activation

        match kinetics:
            case "SFO":
                self.kinetics_model = SFO()
                self.num_parameters_out = 1
                self.prepare = SFOPrepare()
            case "DFOP":
                self.kinetics_model = DFOP()
                self.num_parameters_out = 3
                self.prepare = DFOPPrepare()
            case "SFORB":
                self.kinetics_model = SFORB()
                self.num_parameters_out = 3
                self.prepare = SFORBPrepare()
            case _:
                msg = "No such model exists. Use one of: 'SFO', 'DFOP', 'SFORB'."
                raise ValueError(msg)

        self.structure_model = GIN(
            node_dim=self.node_dim,
            output_dim=self.num_parameters_out,
            hidden_channels=self.hidden_channels,
            hidden_dim_conv_mlp=self.hidden_dim_conv_mlp,
            hidden_dim=self.hidden_dim,
            batch_norm=self.batch_norm,
            n_conv=self.n_conv,
            n_lin=self.n_lin,
            activation=self.activation,
        )
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        self.mse_train = MSELoss()
        self.mse_val = MSELoss()
        self.mae_train = MeanAbsoluteError()
        self.mae_val = MeanAbsoluteError()
        self.r2_train = R2Score()
        self.r2_val = R2Score()

        self.save_hyperparameters()

    def forward(self, batch, batch_idx=None) -> torch.Tensor:
        return self.prepare(self.structure_model(batch))

    def training_step(self, batch, batch_idx):
        y_pred = self.forward(batch=batch, batch_idx=batch_idx)
        y_true = batch.y.reshape(batch.num_graphs, self.num_parameters_out)

        loss = self.mse_train(y_pred, y_true)
        self.log("train_mse", loss, batch_size=batch.num_graphs)
        mae = self.mae_train(y_pred, y_true)
        r2 = self.r2_train(y_pred, y_true)

        self.log("train_loss", loss, batch_size=batch.num_graphs)
        self.log("train_mae", mae, batch_size=batch.num_graphs)
        self.log("train_r2", r2, batch_size=batch.num_graphs)
        return loss

    def validation_step(self, batch, batch_idx) -> None:
        y_pred = self.forward(batch=batch, batch_idx=batch_idx)
        y_true = batch.y.reshape(batch.num_graphs, self.num_parameters_out)

        loss = self.mse_val(y_pred, y_true)
        self.log("val_mse", loss, batch_size=batch.num_graphs)
        mae = self.mae_val(y_pred, y_true)
        r2 = self.r2_val(y_pred, y_true)

        self.log("val_loss", loss, batch_size=batch.num_graphs)
        self.log("val_mae", mae, batch_size=batch.num_graphs)
        self.log("val_r2", r2, batch_size=batch.num_graphs)

    def predict_step(self, batch, batch_idx) -> torch.Tensor:
        return self.forward(batch=batch, batch_idx=batch_idx).flatten()

    def predict_time_course(self, batch, batch_idx) -> torch.Tensor:
        return self.kinetics_model(
            self.structure_model(batch=batch),
            t=batch.t,
            c0=batch.c0,
        ).flatten()

    def configure_optimizers(self) -> AdamW:
        return AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )


def setup_loggers(
    exp_dir: os.PathLike,
) -> tuple[loggers.TensorBoardLogger, loggers.CSVLogger]:
    tensorboard_dir = Path(exp_dir) / "tensorboard"
    tb_logger = loggers.TensorBoardLogger(
        save_dir=tensorboard_dir,
        name="",
    )
    csv_logger = loggers.CSVLogger(
        save_dir=exp_dir,
        name="",
    )
    return (tb_logger, csv_logger)


def setup_callbacks(
    exp_dir: os.PathLike,
    csv_logger_version: str,
) -> tuple[ModelCheckpoint, LearningRateMonitor]:
    dirpath = Path(exp_dir) / f"version_{csv_logger_version}"
    model_checkpoint_loss = ModelCheckpoint(
        dirpath=dirpath,
        filename="k1_loss_{epoch}-mse_{val_loss:.2f}-r2_{val_r2:.2f}",
        monitor="val_loss",
        save_last=True,
        save_top_k=1,
        mode="min",
    )
    learning_rate_monitor = LearningRateMonitor(logging_interval="step")
    return model_checkpoint_loss, learning_rate_monitor


def setup_model_tc(
    trial: optuna.Trial,
    kinetics: str,
    node_dim: int,
) -> LitTimeCourseGIN:
    return LitTimeCourseGIN(
        kinetics=kinetics,
        node_dim=node_dim,
        hidden_channels=trial.suggest_int("hidden_channels", 16, 128),
        hidden_dim=trial.suggest_int("hidden_dim", 32, 1024),
        hidden_dim_conv_mlp=trial.suggest_int("hidden_dim_conv_mlp", 32, 256),
        batch_norm=True,
        n_conv=trial.suggest_int("n_conv", 1, 4),
        n_lin=trial.suggest_int("n_lin", 1, 4),
        activation=trial.suggest_categorical(
            "activation",
            ["ReLU", "ELU", "LeakyReLU"],
        ),
        learning_rate=trial.suggest_float("learning_rate", 1e-5, 1e-2),
        weight_decay=trial.suggest_float("weight_decay", 1e-4, 1e-1),
    )


def setup_model_param(
    trial: optuna.trial,
    kinetics: str,
    num_node_features: int,
) -> LitParameterGIN:
    return LitParameterGIN(
        kinetics=kinetics,
        node_dim=num_node_features,
        hidden_channels=trial.suggest_int("hidden_channels", 16, 128),
        hidden_dim=trial.suggest_int(
            "hidden_dim",
            32,
            1024,
        ),
        hidden_dim_conv_mlp=trial.suggest_int(
            "hidden_dim_conv_mlp",
            32,
            256,
        ),
        batch_norm=True,
        n_conv=trial.suggest_int("n_conv", 1, 4),
        n_lin=trial.suggest_int("n_lin", 1, 4),
        activation=trial.suggest_categorical(
            "activation",
            ["ReLU", "ELU", "LeakyReLU"],
        ),
        learning_rate=trial.suggest_float("learning_rate", 1e-5, 1e-2),
        weight_decay=trial.suggest_float("weight_decay", 1e-4, 1e-1),
    )
