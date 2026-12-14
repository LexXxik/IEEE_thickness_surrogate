"""Shared helpers for the notebooks."""

import numpy as np
import torch
import rtdl_revisiting_models as rtdl
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class TabularNet(RegressorMixin, BaseEstimator):
    """scikit-learn wrapper around the rtdl networks (MLP, ResNet, FT-Transformer).

    Works with fit/predict, clone() and cross-validation like any scikit-learn regressor.
    Inputs and targets are standardised internally (mean 0, standard deviation 1), using
    the training data only; predictions are returned in the original units.

    Parameters
    ----------
    architecture : "mlp", "resnet" or "ft_transformer"
    n_blocks : number of layers (blocks) of the network
    d_block : width of each block. Ignored by "ft_transformer", which uses the rtdl defaults for n_blocks
    dropout : dropout rate ("mlp" and "resnet")
    lr, weight_decay : settings of the AdamW optimizer
    batch_size, n_epochs : training rows per step, and passes over all training rows
    random_state : seed for the initial weights, dropout and shuffling: the same seed gives the same model
    device : "auto" (the GPU if there is one, otherwise the CPU), "cpu" or "cuda"
    """

    def __init__(self, architecture="mlp", n_blocks=3, d_block=256, dropout=0.0,
                 lr=1e-3, weight_decay=1e-5, batch_size=256, n_epochs=200,
                 random_state=0, device="auto"):
        self.architecture = architecture
        self.n_blocks = n_blocks
        self.d_block = d_block
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.random_state = random_state
        self.device = device

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True   # predicts several targets at once (u, v, w)
        return tags

    def _make_network(self, d_in, d_out):
        if self.architecture == "mlp":
            return rtdl.MLP(d_in=d_in, d_out=d_out, n_blocks=self.n_blocks,
                            d_block=self.d_block, dropout=self.dropout)
        if self.architecture == "resnet":
            return rtdl.ResNet(d_in=d_in, d_out=d_out, n_blocks=self.n_blocks, d_block=self.d_block,
                               d_hidden=None, d_hidden_multiplier=2.0,
                               dropout1=self.dropout, dropout2=0.0)
        if self.architecture == "ft_transformer":
            return rtdl.FTTransformer(n_cont_features=d_in, cat_cardinalities=[], d_out=d_out,
                                      **rtdl.FTTransformer.get_default_kwargs(self.n_blocks))
        raise ValueError(f"Unknown architecture: {self.architecture!r}")

    def _forward(self, x):
        if self.architecture == "ft_transformer":
            return self.network_(x, None)   # all inputs are continuous: no categorical features
        return self.network_(x)

    def fit(self, X, y):
        X, y = validate_data(self, X, y, multi_output=True, y_numeric=True)
        y = np.asarray(y, dtype=np.float64)
        self.single_output_ = y.ndim == 1
        y = y.reshape(len(y), -1)

        # Standardise with the training data only
        self.x_mean_, self.x_std_ = X.mean(axis=0), X.std(axis=0) + 1e-12
        self.y_mean_, self.y_std_ = y.mean(axis=0), y.std(axis=0) + 1e-12
        self.device_ = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        x = torch.as_tensor((X - self.x_mean_) / self.x_std_, dtype=torch.float32, device=self.device_)
        t = torch.as_tensor((y - self.y_mean_) / self.y_std_, dtype=torch.float32, device=self.device_)

        # Own random state (CPU and GPU), so that fitting does not depend on (or change) the global one
        gpus = [torch.device(self.device_).index or 0] if self.device_.startswith("cuda") else []
        with torch.random.fork_rng(devices=gpus):
            torch.manual_seed(self.random_state)   # seeds the CPU and the GPU
            self.network_ = self._make_network(x.shape[1], t.shape[1]).to(self.device_)
            parameters = (self.network_.make_parameter_groups()
                          if self.architecture == "ft_transformer" else self.network_.parameters())
            optimizer = torch.optim.AdamW(parameters, lr=self.lr, weight_decay=self.weight_decay)

            self.loss_curve_ = []   # mean training loss (standardised MSE) of every epoch
            self.network_.train()
            for _ in range(self.n_epochs):
                epoch_loss = 0.0
                for batch in torch.randperm(len(x), device=self.device_).split(self.batch_size):
                    optimizer.zero_grad()
                    loss = torch.nn.functional.mse_loss(self._forward(x[batch]), t[batch])
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item() * len(batch)
                self.loss_curve_.append(epoch_loss / len(x))
        return self

    def predict(self, X):
        check_is_fitted(self, "network_")
        X = validate_data(self, X, reset=False)
        x = torch.as_tensor((X - self.x_mean_) / self.x_std_, dtype=torch.float32, device=self.device_)

        self.network_.eval()
        with torch.no_grad():
            out = torch.cat([self._forward(batch) for batch in x.split(4096)]).cpu().double().numpy()
        y = out * self.y_std_ + self.y_mean_
        return y.ravel() if self.single_output_ else y
