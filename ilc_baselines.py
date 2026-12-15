"""Single-floor evaluation, scalar baselines and the official TALENT regressor."""
from dataclasses import dataclass
from copy import deepcopy
import math

import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.svm import SVR
import torch
from torch import nn
from torch.nn.functional import mse_loss
from third_party.talent_modernnca.official_model import ModernNCA

SEED = 42


@dataclass(frozen=True)
class Fold:
    number: int
    outer: np.ndarray
    fit: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    purged_outer: np.ndarray
    purged_inner: np.ndarray


def grouped_cv_splits(groups, profile_ids=None):
    groups = np.asarray(groups)
    outer_split = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for number, (outer, test) in enumerate(outer_split.split(groups, groups=groups), start=1):
        duplicate_outer = (np.isin(profile_ids[outer], profile_ids[test]) if profile_ids is not None
                           else np.zeros(len(outer), dtype=bool))
        purged_outer, outer = outer[duplicate_outer], outer[~duplicate_outer]
        inner_split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED + number)
        fit, validation = next(inner_split.split(outer, groups=groups[outer]))
        fit, validation = outer[fit], outer[validation]
        duplicate_inner = (np.isin(profile_ids[fit], profile_ids[validation]) if profile_ids is not None
                           else np.zeros(len(fit), dtype=bool))
        purged_inner, fit = fit[duplicate_inner], fit[~duplicate_inner]
        if np.isin(groups[outer], groups[test]).any() or np.isin(groups[fit], groups[validation]).any():
            raise AssertionError("A group crossed a training/validation/test boundary")
        yield Fold(number, outer, fit, validation, test, purged_outer, purged_inner)


def planar_scores(actual, predicted):
    if actual.shape != predicted.shape or actual.ndim != 2 or actual.shape[1] != 2:
        raise ValueError('Expected matching (n, 2) actual and predicted coordinates')
    squared = np.square(predicted - actual).sum(axis=1)
    scores = {'rmse': np.sqrt(squared.mean()), 'mae': np.sqrt(squared).mean(),
              'r2': r2_score(actual, predicted, multioutput='variance_weighted', force_finite=False)}
    if not np.isfinite(list(scores.values())).all():
        raise FloatingPointError('Non-finite positioning metric')
    return scores


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    patience: int
    batch_size: int
    lr: float = 0.0015
    weight_decay: float = 0.001



def as_tensor(x, device):
    return torch.as_tensor(x, dtype=torch.float32, device=device)


class VanillaMLP(nn.Module):
    def __init__(self, input_width):
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(input_width, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.1),
        )
        self.output = nn.Linear(128, 1)

    def forward(self, x):
        return self.output(self.hidden(x)).squeeze(-1)



def fit_svr(x_fit, y_fit, x_val, y_val, x_outer, y_outer):
    def model(c):
        return SVR(kernel='rbf', gamma='scale', cache_size=256, C=c)

    def score(c):
        prediction = model(c).fit(x_fit, y_fit).predict(x_val)
        return np.mean(np.square(prediction - y_val))

    best = min((1., 10., 50.), key=score)
    return model(best).fit(x_outer, y_outer), {'C': best}


def train_mlp(factory, train_x, train_y, config, device, seed, *,
              validation=None, refit_epochs=None):
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    generator = torch.Generator(device=device).manual_seed(seed + 19)
    model = factory().to(device)
    x, y = as_tensor(train_x, device), as_tensor(train_y, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    epochs = config.epochs if refit_epochs is None else refit_epochs
    if validation is not None:
        val_x, val_y = validation
        val_x = as_tensor(val_x, device)
    best_score, best_epoch, best_state = math.inf, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x), device=device, generator=generator)
        for ids in order.split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = mse_loss(model(x[ids]), y[ids])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite MLP loss at epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
            optimizer.step()
        if validation is None:
            continue
        with torch.inference_mode():
            model.eval()
            prediction = model(val_x).cpu().numpy()
        score = np.mean(np.square(prediction - val_y), dtype=np.float64)
        if not np.isfinite(score):
            raise FloatingPointError(f'Non-finite validation MSE at epoch {epoch}')
        if score < best_score - 1e-6:
            best_score, best_epoch, best_state = score, epoch, deepcopy(model.state_dict())
        if epoch - best_epoch >= config.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch if validation is not None else epochs


MODERN_PRESETS = {'high-dimensional-plr': {'model': {'dim': 64,
                                    'dropout': 0.1,
                                    'd_block': 512,
                                    'n_blocks': 0,
                                    'temperature': 0.35,
                                    'num_embeddings': {'type': 'PLREmbeddings',
                                                       'n_frequencies': 8,
                                                       'frequency_scale': 0.1,
                                                       'd_embedding': 8,
                                                       'lite': True},
                                    'sample_rate': 0.5},
                          'training': {'lr': 0.005, 'weight_decay': 0.0002}},
 'raw-deep': {'model': {'dim': 128,
                        'dropout': 0.1,
                        'd_block': 128,
                        'n_blocks': 1,
                        'temperature': 0.35,
                        'num_embeddings': None,
                        'sample_rate': 0.5},
              'training': {'lr': 0.004, 'weight_decay': 0.0002}}}


@torch.inference_mode()
def predict_modern(model, query, ref_x, ref_y):
    model.eval()
    return torch.cat([
        model(batch, None, ref_x, ref_y, False).reshape(-1)
        for batch in query.split(512)
    ])


def fit_modern(train, numeric_width, config, device, seed, *, validation=None, refit_epochs=None, options=None):
    torch.manual_seed(seed)
    x, y = (as_tensor(values, device) for values in train)
    if options is None:
        raise ValueError("Choose a ModernNCA preset")
    model = ModernNCA(d_in=x.shape[1], d_num=numeric_width, d_out=1, **options["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), **options["training"])
    generator = torch.Generator(device=device).manual_seed(seed + 19)
    best_score, best_epoch, best_state = math.inf, 0, None
    if validation is not None:
        val_x, val_y = (as_tensor(values, device) for values in validation)
    epochs = config.epochs if refit_epochs is None else refit_epochs
    ids = torch.arange(len(x), device=device)
    # Keep a disjoint candidate pool before the official model applies SNS.
    batch_size = min(config.batch_size, len(x) - 2)
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x), device=device, generator=generator)
        losses = []
        batches = order.split(batch_size)
        if model.n_blocks > 0 and len(batches[-1]) == 1:
            batches = (*batches[:-2], torch.cat(batches[-2:]))
        for batch in batches:
            mask = torch.ones_like(ids, dtype=torch.bool)
            mask[batch] = False
            prediction = model(x[batch], y[batch], x[mask], y[mask], True).reshape(-1)
            loss = mse_loss(prediction, y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        if not torch.isfinite(torch.stack(losses)).all():
            raise FloatingPointError(f"Non-finite ModernNCA training loss at epoch {epoch}")
        if validation is None:
            continue
        score = mse_loss(predict_modern(model, val_x, x, y), val_y).item()
        if not math.isfinite(score):
            raise FloatingPointError(f"Non-finite ModernNCA validation loss at epoch {epoch}")
        if score < best_score:
            best_score, best_epoch, best_state = score, epoch, deepcopy(model.state_dict())
        if epoch - best_epoch >= config.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch if validation is not None else epochs
