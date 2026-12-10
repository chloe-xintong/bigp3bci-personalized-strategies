"""EEGNet-8,2 training under the frozen protocol in docs/eegnet_protocol.md.

Everything here sees only the arrays a caller passes in. Callers must pass the
current model's training characters for fitting, and use the fixed validation
characters only for the final, single evaluation.
"""
import os
import numpy as np
import torch
from torch import nn

from bigp3bci_flash_early_stopping import FlashLogLossEarlyStopping
from bigp3bci_probability import binary_class_weights, balanced_log_loss
from bigp3bci_swlda import auc_rank


def set_determinism(threads=1, device='cpu'):
    """Single-threaded deterministic torch; on CUDA also deterministic cuBLAS and no cuDNN autotuning.

    Call before any CUDA work: the cuBLAS workspace setting is read when the CUDA context starts.
    """
    device = torch.device(device)
    if device.type == 'cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        if os.environ['CUBLAS_WORKSPACE_CONFIG'] not in (':4096:8', ':16:8'):
            raise ValueError('CUBLAS_WORKSPACE_CONFIG must be :4096:8 or :16:8 for deterministic cuBLAS')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA device requested but torch.cuda.is_available() is False')
        torch.backends.cudnn.benchmark = False
    elif device.type != 'cpu':
        raise ValueError('Only cpu and cuda devices are supported')
    torch.set_num_threads(int(threads))
    torch.use_deterministic_algorithms(True)
    return device


class EEGNet(nn.Module):
    """EEGNet-8,2 (Lawhern et al., 2018) for 1 x channels x samples flash epochs."""

    def __init__(self, n_channels=16, n_samples=205, f1=8, d=2, f2=16, temporal_kernel=128,
                 separable_kernel=32, pool1=4, pool2=8, dropout=.5, depthwise_max_norm=1.,
                 dense_max_norm=.25, bn_momentum=.01, bn_eps=1e-3, n_classes=2):
        super().__init__()
        self.depthwise_max_norm = float(depthwise_max_norm)
        self.dense_max_norm = float(dense_max_norm)
        self.temporal = nn.Conv2d(1, f1, (1, temporal_kernel), padding='same', bias=False)
        self.bn1 = nn.BatchNorm2d(f1, momentum=bn_momentum, eps=bn_eps)
        self.depthwise = nn.Conv2d(f1, f1 * d, (n_channels, 1), groups=f1, bias=False)
        self.bn2 = nn.BatchNorm2d(f1 * d, momentum=bn_momentum, eps=bn_eps)
        self.pool1 = nn.AvgPool2d((1, pool1))
        self.drop1 = nn.Dropout(dropout)
        self.separable_depth = nn.Conv2d(f1 * d, f1 * d, (1, separable_kernel), padding='same',
                                         groups=f1 * d, bias=False)
        self.separable_point = nn.Conv2d(f1 * d, f2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(f2, momentum=bn_momentum, eps=bn_eps)
        self.pool2 = nn.AvgPool2d((1, pool2))
        self.drop2 = nn.Dropout(dropout)
        self.n_features = f2 * ((n_samples // pool1) // pool2)
        self.classifier = nn.Linear(self.n_features, n_classes)
        self.elu = nn.ELU()

    def forward(self, x):
        x = self.bn1(self.temporal(x))
        x = self.drop1(self.pool1(self.elu(self.bn2(self.depthwise(x)))))
        x = self.separable_point(self.separable_depth(x))
        x = self.drop2(self.pool2(self.elu(self.bn3(x))))
        return self.classifier(x.flatten(1))

    @torch.no_grad()
    def apply_max_norm(self):
        # Per output filter / output unit, as Keras max_norm on these kernels.
        w = self.depthwise.weight
        w.copy_(torch.renorm(w, 2, 0, self.depthwise_max_norm))
        w = self.classifier.weight
        w.copy_(torch.renorm(w, 2, 0, self.dense_max_norm))


def build_model(cfg, n_channels, n_samples):
    a = cfg['architecture']
    return EEGNet(n_channels=n_channels, n_samples=n_samples, f1=a['F1'], d=a['D'], f2=a['F2'],
                  temporal_kernel=a['temporal_kernel'], separable_kernel=a['separable_kernel'],
                  pool1=a['pool1'], pool2=a['pool2'], dropout=a['dropout'],
                  depthwise_max_norm=a['depthwise_max_norm'], dense_max_norm=a['dense_max_norm'],
                  bn_momentum=a['batchnorm_momentum'], bn_eps=a['batchnorm_eps'])


def inner_folds(keys, session_of, n_folds=3):
    """Character i (0-based, acquisition order within its Session) goes to fold i mod n_folds.

    `keys` must already be in acquisition order within each Session.
    """
    counters, folds = {}, {}
    for key in keys:
        if key in folds:
            raise ValueError('Duplicate training character')
        session = session_of[key]
        i = counters.get(session, 0)
        folds[key] = i % n_folds
        counters[session] = i + 1
    return folds


def channel_standardizer(x_train):
    """Per-channel mean and SD over all retained training epochs and samples."""
    x = np.asarray(x_train, float)
    if x.ndim != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Pass finite training epochs shaped epochs x channels x samples')
    mean = x.mean(axis=(0, 2))
    sd = x.std(axis=(0, 2))
    if (sd <= 0).any():
        raise ValueError('Constant training channel')
    return mean, sd


def standardize(x, mean, sd):
    return ((np.asarray(x, float) - mean[None, :, None]) / sd[None, :, None]).astype(np.float32)


@torch.no_grad()
def predict_proba(model, x, batch_size=512):
    """Target-class softmax probability; batches run on the model's device, results return to CPU."""
    model.eval()
    device = next(model.parameters()).device
    out = []
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(1)
    for start in range(0, len(t), batch_size):
        out.append(torch.softmax(model(t[start:start + batch_size].to(device)), dim=1)[:, 1].cpu())
    return torch.cat(out).double().numpy() if out else np.zeros(0)


def train_network(x_train, y_train, cfg, seed, max_epochs, monitor=None, device='cpu'):
    """Train from a fresh seeded network.

    x_train is already standardized (epochs x channels x samples, float32).
    monitor=(x_held, y_held) runs early stopping on the held-out characters;
    without it, training runs exactly max_epochs and keeps the last weights.
    device: the network is initialised on the CPU from the seed, then moved; the batch order
    always comes from a seeded CPU generator. On 'cpu' the computation is unchanged.
    Returns (model, history, best_epoch) with epochs counted from 1.
    """
    device = torch.device(device)
    y = np.asarray(y_train, int)
    weights = binary_class_weights(y)
    torch.manual_seed(seed)
    model = build_model(cfg, x_train.shape[1], x_train.shape[2])
    model.apply_max_norm()
    model.to(device)
    o = cfg['optimizer']
    optimizer = torch.optim.Adam(model.parameters(), lr=o['learning_rate'], betas=tuple(o['betas']),
                                 weight_decay=o['weight_decay'])
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([weights[0], weights[1]], dtype=torch.float32, device=device))
    xt = torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32)).unsqueeze(1).to(device)
    yt = torch.from_numpy(y.astype(np.int64)).to(device)
    batch = int(o['batch_size'])
    if len(yt) < batch:
        raise ValueError('Training set smaller than one batch')
    generator = torch.Generator().manual_seed(seed)
    stopper = None
    if monitor is not None:
        s = cfg['stopping']
        stopper = FlashLogLossEarlyStopping(patience=s['patience'], min_delta=s['min_delta'])
        x_held, y_held = monitor
        y_held = np.asarray(y_held, int)
    history = []
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        order = torch.randperm(len(yt), generator=generator).to(device)
        total = 0.
        n_batches = len(yt) // batch  # drop_last=True
        for b in range(n_batches):
            idx = order[b * batch:(b + 1) * batch]
            optimizer.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            optimizer.step()
            model.apply_max_norm()
            total += loss.item()
        row = dict(epoch=epoch, train_loss=total / n_batches)
        if stopper is not None:
            p = predict_proba(model, x_held)
            state = stopper.update(y_held, p, epoch)
            row.update(held_weighted_log_loss=state['weighted_flash_log_loss'], held_flash_roc_auc=auc_rank(y_held, p))
            history.append(row)
            if state['should_stop']:
                break
        else:
            history.append(row)
    best = stopper.best_epoch if stopper is not None else int(max_epochs)
    return model, history, best


def select_epoch_count(fold_best_epochs):
    """E is the median of the inner folds' best epochs (an integer for 3 folds)."""
    e = np.median(np.asarray(fold_best_epochs, float))
    if e != int(e):
        raise ValueError('Median best epoch is not an integer; expected an odd number of folds')
    return int(e)


def evaluate_scores(labels, probabilities):
    """Flash ROC-AUC and class-balanced log-loss on scored (finite) validation flashes."""
    y = np.asarray(labels, int)
    p = np.asarray(probabilities, float)
    scored = np.isfinite(p)
    auc = auc_rank(y, p)
    ll = balanced_log_loss(y[scored], p[scored]) if scored.any() and len(np.unique(y[scored])) == 2 else np.nan
    return dict(flash_roc_auc=auc, weighted_log_loss=ll)
