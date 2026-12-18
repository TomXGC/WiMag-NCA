"""WiMag-NCA: same-floor regression from sparse Wi-Fi and magnetic fingerprints."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

EPOCHS = 35
BATCH = 256
MAX_REFERENCES = 1280
WI_FI_WIDTH = 8  # Seven radio similarities and a same-device indicator.
WIDTH = WI_FI_WIDTH + 3
COMPACT_WIDTH = WIDTH - 4


@dataclass
class Scan:
    rss: torch.Tensor
    magnetic: torch.Tensor
    floor: torch.Tensor
    phone: torch.Tensor

    @classmethod
    def from_frame(cls, frame, device):
        def values(block):
            return torch.as_tensor(block.to_numpy(dtype=np.float32), device=device)

        rss = values(frame.filter(regex=r'^WAP\d+$'))
        magnetic = values(frame[['GeoX', 'GeoY', 'GeoZ']])
        if not torch.isfinite(rss).all() or not torch.isfinite(magnetic).all():
            raise ValueError('Nonfinite sensor input')
        phone, _ = frame.Model.factorize()
        return cls(rss, magnetic, values(frame.FloorID), torch.as_tensor(phone, device=device))


def pair_evidence(scan, queries, references, *, compact=False):
    """No labels, cohort statistics or transforms learned from query rows."""
    qr, rr = scan.rss[queries], scan.rss[references]
    qmask, rmask = qr > -110, rr > -110
    qraw = (qr + 100).clamp_min(0)
    rraw = (rr + 100).clamp_min(0)
    qa = (F.normalize(qmask.float()), F.normalize(qraw), F.normalize(qraw.square()))
    ra = (F.normalize(rmask.float()), F.normalize(rraw), F.normalize(rraw.square()))
    out = [a @ b.T for a, b in zip(qa, ra)]
    # A missing channel contributes zero even if absent from both fingerprints.
    # In compact mode the four per-AP agreement channels never exist.
    if not compact:
        sq_diff = (qr[:, None, :] - rr[None, :, :]).square()
        for width in (3., 8.):
            agreement = (-sq_diff / (width * width)).exp()
            for a, b in zip(qa[:2], ra[:2]):
                out.append((agreement * a[:, None, :] * b[None, :, :]).sum(dim=-1))
    out.append((scan.phone[queries, None] == scan.phone[references]).float())
    qg, rg = scan.magnetic[queries], scan.magnetic[references]
    displacement = torch.linalg.vector_norm(qg[:, None] - rg[None], dim=-1)
    horizontal = torch.abs(qg[:, None, :2].norm(dim=2) - rg[None, :, :2].norm(dim=2))
    vertical = torch.abs(qg[:, None, 2] - rg[None, :, 2])
    out.extend([torch.log1p(delta) for delta in (displacement, horizontal, vertical)])
    return torch.stack(out, dim=-1)


@torch.no_grad()
def evidence_matrix(scan, ids, *, compact=False):
    # These are per-pair functions. Slice by reference IDs before a model sees them.
    width = COMPACT_WIDTH if compact else WIDTH
    features = torch.empty((len(ids), len(ids), width), dtype=torch.float32, device=ids.device)
    size = 256 if ids.device.type == 'cuda' else 32
    for start in range(0, len(ids), size):
        rows = ids[start:start + size]
        for col in range(0, start + 1, size):
            cols = ids[col:col + size]
            evidence = pair_evidence(scan, rows, cols, compact=compact)
            features[start:start + len(rows), col:col + len(cols)] = evidence
            if col != start:
                features[col:col + len(cols), start:start + len(rows)] = evidence.transpose(0, 1)
    return features


class FingerprintNCA(nn.Module):
    """Learn a joint planar neighbor distribution from sensor-pair evidence."""
    def __init__(self, width=WIDTH, adaptive=True):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, 1, bias=False))
        self.adaptive = adaptive
        if adaptive:
            self.temperature = nn.Sequential(nn.Linear(width, 8), nn.SiLU(), nn.Linear(8, 1))

    def forward(self, evidence, allowed):
        score = self.scorer(evidence).squeeze(-1)
        if self.adaptive:
            closest = score.masked_fill(~allowed, -torch.inf).argmax(1)
            best_match = evidence[torch.arange(len(evidence), device=score.device), closest]
            # Scale finite logits first. Applying a learnable scale to -inf breaks gradients.
            score = score * (0.25 + 1.75 * self.temperature(best_match).sigmoid())
        return score.masked_fill(~allowed, -torch.inf).softmax(dim=-1)


def training_mask(floors, groups, queries, references):
    same_floor = floors[queries, None] == floors[references]
    other_site = groups[queries, None] != groups[references]
    return same_floor & other_site


def spatial_loss(weights, ref_coords, actual, *, mse_only):
    """Encourage nearby references, even if distant votes could average to the truth."""
    squared_error = (weights @ ref_coords - actual).square().sum(1)
    if mse_only:
        return squared_error.mean()
    # A one-metre Gaussian provides graded supervision for neighbour selection.
    proximity = (-torch.cdist(actual, ref_coords).square() / 2).exp()
    local_mass = (weights * proximity).sum(1)
    distance_penalty = (squared_error + 0.25).sqrt()
    return (-torch.log(local_mass + 1e-10) + 0.4 * distance_penalty).mean()


def make_matcher(input_width, adaptive, linear, device):
    net = FingerprintNCA(input_width, adaptive).to(device)
    if linear:
        # Match the original control's temperature initialization and batch order.
        with torch.random.fork_rng(devices=[]):
            net.scorer = nn.Linear(input_width, 1, bias=False).to(device)
    return net


def fit_predict(features, floors, train, test, train_coords, train_groups, seed,
                *, use_magnet=True, adaptive=True, mse_only=False, linear=False,
                return_weights=False, matcher_factory=None):
    """Fit on training references alone. Test coordinates and group IDs are not inputs."""
    device = features.device
    torch.manual_seed(seed)
    if features.ndim != 3 or features.shape[-1] not in (WIDTH, COMPACT_WIDTH, 6):
        raise ValueError('Expected a pair matrix with 6, 7 or 11 channels.')
    # All layouts put the three magnetic features last.
    width = features.shape[-1] - (0 if use_magnet else 3)
    factory = make_matcher if matcher_factory is None else matcher_factory
    net = factory(width, adaptive, linear, device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.025)
    x = features[..., :width]
    coords = torch.as_tensor(train_coords, dtype=torch.float32, device=device)
    groups = torch.as_tensor(train_groups, device=device)
    local_floors = floors[train]
    all_ids = torch.arange(len(train), device=device)
    if coords.shape != (len(train), 2) or len(groups) != len(train):
        raise ValueError('Expected two coordinates and a group for every training scan.')
    for _ in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for batch in order.split(BATCH):
            refs = all_ids
            if len(train) > MAX_REFERENCES:
                refs = torch.randperm(len(train), device=device)[:MAX_REFERENCES]
            valid = training_mask(local_floors, groups, batch, refs)
            if not valid.any(1).all():
                refs = all_ids
                valid = training_mask(local_floors, groups, batch, refs)
                if not valid.any(1).all():
                    raise ValueError('A training floor needs at least two physical sites.')
            weights = net(x[train[batch, None], train[refs]], valid)
            loss = spatial_loss(weights, coords[refs], coords[batch], mse_only=mse_only)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite neighborhood loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    net.eval()
    predictions = []
    weights = []
    with torch.inference_mode():
        for chunk in test.split(BATCH):
            valid = floors[chunk, None] == local_floors
            if not valid.any(1).all():
                raise ValueError('A query floor is absent from the reference bank.')
            w = net(x[chunk[:, None], train], valid)
            if not torch.isfinite(w).all() or not torch.allclose(w.sum(1), torch.ones_like(w[:, 0]), atol=1e-5):
                raise FloatingPointError('Invalid neighborhood distribution')
            predictions.append(w @ coords)
            if return_weights:
                weights.append(w.cpu())
    result = torch.cat(predictions).cpu().numpy().astype(float)
    if return_weights:
        return result, torch.cat(weights).numpy()
    return result
