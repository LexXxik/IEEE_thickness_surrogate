"""Shared helpers for the notebooks."""

import copy
from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import display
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

    def __getstate__(self):
        """Saved (joblib, pickle) with the network on the CPU, so it also loads on a machine without a GPU."""
        state = dict(super().__getstate__())   # a copy: the model itself stays on its device
        if "network_" in state:
            state["network_"] = copy.deepcopy(self.network_).cpu()
            state["device_"] = "cpu"
        return state

    def __setstate__(self, state):
        """Loaded onto the GPU if there is one (device="auto"), otherwise onto the CPU."""
        super().__setstate__(state)
        if hasattr(self, "network_"):
            self.device_ = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
            self.network_.to(self.device_)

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

    def fit(self, X, y, eval_set=None, epoch_callback=None):
        """Train the network.

        eval_set : optional (X_val, y_val). Its loss is computed after every epoch, only to
            monitor training (in validation_loss_curve_); it is never used to train or select the model.
        epoch_callback : optional function(epoch, training_loss, validation_loss), called after every
            epoch, e.g. to plot the losses live (see LossPlot). validation_loss is None without eval_set.
        """
        X, y = validate_data(self, X, y, multi_output=True, y_numeric=True)
        y = np.asarray(y, dtype=np.float64)
        self.single_output_ = y.ndim == 1
        y = y.reshape(len(y), -1)

        # Standardise with the training data only
        self.x_mean_, self.x_std_ = X.mean(axis=0), X.std(axis=0) + 1e-12
        self.y_mean_, self.y_std_ = y.mean(axis=0), y.std(axis=0) + 1e-12
        self.device_ = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        train_set = self._to_tensors(X, y)
        val_set = None
        if eval_set is not None:
            val_set = self._to_tensors(validate_data(self, eval_set[0], reset=False), eval_set[1])
        for name in ["best_epoch_", "best_validation_loss_", "best_weights_"]:   # left by an earlier continue_fit
            vars(self).pop(name, None)

        with self._own_random_state(self.random_state):
            self.network_ = self._make_network(X.shape[1], y.shape[1]).to(self.device_)
            self.loss_curve_ = []              # mean training loss (MSE of the standardised target) of every epoch
            self.validation_loss_curve_ = []   # the same for eval_set, after every epoch
            self._train(self.n_epochs, train_set, val_set, epoch_callback)
        return self

    def continue_fit(self, X, y, n_epochs, eval_set, epoch_callback=None):
        """Train an already trained network for n_epochs more, starting from its current weights.

        Give it the same training data as fit: the standardisation of fit is kept. The loss curves are
        continued, and epoch_callback gets epoch numbers that count on from the epochs already done.
        Only the optimizer starts afresh (its running averages are not saved with the network).

        eval_set=(X_val, y_val) is never trained on, but it decides which weights are kept as the best:
        best_weights_ are those with the lowest validation loss (best_validation_loss_), reached after
        best_epoch_ epochs. The weights at the start count too. predict uses the weights of the last
        epoch; call use_best_weights() to switch to the best ones.
        """
        check_is_fitted(self, "network_")
        X, y = validate_data(self, X, y, reset=False, multi_output=True, y_numeric=True)
        train_set = self._to_tensors(X, y)
        val_set = self._to_tensors(validate_data(self, eval_set[0], reset=False), eval_set[1])

        def keep_if_best(epoch, validation_loss):
            if validation_loss < getattr(self, "best_validation_loss_", np.inf):
                self.best_epoch_, self.best_validation_loss_ = epoch, validation_loss
                self.best_weights_ = {name: value.detach().cpu().clone()
                                      for name, value in self.network_.state_dict().items()}

        def after_epoch(epoch, training_loss, validation_loss):
            keep_if_best(epoch, validation_loss)
            if epoch_callback is not None:
                epoch_callback(epoch, training_loss, validation_loss)

        epochs_done = len(self.loss_curve_)
        keep_if_best(epochs_done, self._loss(*val_set))
        with self._own_random_state(self.random_state + epochs_done):   # not the shuffling of the first epochs again
            self._train(n_epochs, train_set, val_set, after_epoch)
        return self

    def use_best_weights(self):
        """Switch the network to the weights with the lowest validation loss (see continue_fit)."""
        self.network_.load_state_dict(self.best_weights_)
        return self

    def _to_tensors(self, X, y):
        """Standardised inputs and targets, on the device of the network."""
        y = np.asarray(y, dtype=np.float64).reshape(len(X), -1)
        return (torch.as_tensor((X - self.x_mean_) / self.x_std_, dtype=torch.float32, device=self.device_),
                torch.as_tensor((y - self.y_mean_) / self.y_std_, dtype=torch.float32, device=self.device_))

    @contextmanager
    def _own_random_state(self, seed):
        """Own random state (CPU and GPU), so that training does not depend on (or change) the global one."""
        gpus = [torch.device(self.device_).index or 0] if self.device_.startswith("cuda") else []
        with torch.random.fork_rng(devices=gpus):
            torch.manual_seed(seed)   # seeds the CPU and the GPU
            yield

    def _train(self, n_epochs, train_set, val_set, epoch_callback):
        """Train the network for n_epochs from its current weights, and continue the loss curves."""
        x, t = train_set
        parameters = (self.network_.make_parameter_groups()
                      if self.architecture == "ft_transformer" else self.network_.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=self.lr, weight_decay=self.weight_decay)

        self.network_.train()
        epochs_done = len(self.loss_curve_)
        for epoch in range(epochs_done + 1, epochs_done + n_epochs + 1):
            epoch_loss = 0.0
            for batch in torch.randperm(len(x), device=self.device_).split(self.batch_size):
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(self._forward(x[batch]), t[batch])
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(batch)

            validation_loss = None if val_set is None else self._loss(*val_set)
            self.loss_curve_.append(epoch_loss / len(x))
            if validation_loss is not None:
                self.validation_loss_curve_.append(validation_loss)
            if epoch_callback is not None:
                epoch_callback(epoch, self.loss_curve_[-1], validation_loss)

    def _loss(self, x, t):
        """MSE of the standardised target, without training (evaluation mode)."""
        self.network_.eval()
        with torch.no_grad():
            squared_error = sum(torch.nn.functional.mse_loss(self._forward(xb), tb, reduction="sum").item()
                                for xb, tb in zip(x.split(4096), t.split(4096)))
        self.network_.train()
        return squared_error / t.numel()

    def predict(self, X):
        check_is_fitted(self, "network_")
        X = validate_data(self, X, reset=False)
        x = torch.as_tensor((X - self.x_mean_) / self.x_std_, dtype=torch.float32, device=self.device_)

        self.network_.eval()
        with torch.no_grad():
            out = torch.cat([self._forward(batch) for batch in x.split(4096)]).cpu().double().numpy()
        y = out * self.y_std_ + self.y_mean_
        return y.ravel() if self.single_output_ else y


class LossPlot:
    """Live plot of the training and validation loss against the epoch, on log-log axes.

    One figure, one colour per training run (e.g. per fold): solid = training, dashed = validation.
    Updated in place while training runs in a notebook.

    single_run=True: for one long training run. Training and validation loss have different colours,
    and the epoch axis is linear, so that the last epochs are not squeezed together."""

    def __init__(self, title, update_every=5, single_run=False):
        self.update_every = update_every
        self.single_run = single_run
        self.fig, self.ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        self.ax.set(xscale="linear" if single_run else "log", yscale="log", title=title, xlabel="epoch",
                    ylabel="loss (MSE of the standardised target)")
        self.ax.grid(True, which="both", alpha=0.3)
        if not single_run:
            self.ax.plot([], [], color="black", label="training")
            self.ax.plot([], [], color="black", linestyle="--", label="validation")
        plt.close(self.fig)   # shown only through the display handle, not a second time at the end of the cell
        self.handle = display(self.fig, display_id=True)

    def add_run(self, label=None, training=(), validation=()):
        """Start a new pair of curves; returns the epoch_callback for TabularNet.fit.

        label : name of the run in the legend (not used with single_run)
        training, validation : losses of the epochs already done, for a network that is trained further
            (TabularNet.continue_fit)."""
        if self.single_run:
            training_line, = self.ax.plot([], [], color="tab:blue", linewidth=1, label="training")
            validation_line, = self.ax.plot([], [], color="tab:orange", linewidth=1, label="validation")
        else:
            color = plt.cm.tab10(len(self.ax.lines) // 2 - 1)
            training_line, = self.ax.plot([], [], color=color, label=label)
            validation_line, = self.ax.plot([], [], color=color, linestyle="--")
        training, validation = list(training), list(validation)
        epochs = list(range(1, len(training) + 1))
        training_line.set_data(epochs, training)
        validation_line.set_data(epochs[:len(validation)], validation)

        def epoch_callback(epoch, training_loss, validation_loss):
            epochs.append(epoch)
            training.append(training_loss)
            training_line.set_data(epochs, training)
            if validation_loss is not None:
                validation.append(validation_loss)
                validation_line.set_data(epochs, validation)
            if epoch % self.update_every == 0:
                self.refresh()
        return epoch_callback

    def refresh(self):
        """Redraw the figure with all data so far."""
        self.ax.relim()
        self.ax.autoscale_view()
        self.ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize="small")
        if self.handle is not None:   # None outside a notebook
            self.handle.update(self.fig)
