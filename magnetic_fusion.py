"""Seven inputs. Wi-Fi proposes reference scores, bounded magnetic evidence adjusts them."""
import torch
from torch import nn

import fingerprint_nca as fm

RADIUS_M = 5.0  # Gaussian standard deviation in the reference map, fixed for all folds.
MAG_CHANNELS = ('field_norm', 'xy_norm', 'device_z')


def amplitudes(m):
    """First component ignores orientation. Last two ignore rotation about device Z."""
    return torch.stack((m.norm(dim=1), m[:, :2].norm(dim=1), m[:, 2]), dim=1)


@torch.no_grad()
def magnetic_bank(scan, train_xy, train_groups, radius=RADIUS_M):
    """All rows are queries. Only the first n (training) rows may supply references.

    Return raw and spatially averaged agreement (query x training reference x 3).
    Training queries have every same-location scan removed before any averaging.
    Held-out coordinates, locations and other held-out sensor rows are never inputs
    to a query. Map smoothing uses known training reference positions only.
    """
    device = scan.magnetic.device
    m = amplitudes(scan.magnetic)
    xy = torch.as_tensor(train_xy, device=device, dtype=torch.float32)
    site = torch.as_tensor(train_groups, device=device)
    n = len(xy)
    if not (0 < n < len(m)) or xy.shape != (n, 2) or site.shape != (n,) or radius <= 0:
        raise ValueError('Expected training references followed by held-out scans')
    if not torch.isfinite(xy).all() or not torch.isfinite(m).all():
        raise ValueError('Non-finite field or training coordinate')
    # CUDA median(dim) cannot return deterministic indices. Reduce the small
    # training matrix on CPU and keep deterministic mode enabled throughout.
    ref = m[:n].cpu()
    center = ref.median(0).values
    # Robust channel scale. A 1 microtesla floor avoids division by 0.
    scale = (1.4826 * (ref-center).abs().median(0).values).clamp_min(1.).to(device)
    diff = (m[:, None, :] - m[None, :n, :]) / scale
    raw = (1. + diff.square()).reciprocal()
    allowed = scan.floor[:, None] == scan.floor[None, :n]
    allowed[:n] &= site[:, None] != site[None, :]
    if not allowed.any(1).all():
        raise ValueError('No non-self reference for a query')
    # K[j,l] is independent of the query, and includes j itself for a valid j.
    delta = xy[:, None, :] - xy[None, :, :]
    kernel = (-delta.square().sum(-1) / (2 * radius**2)).exp()
    raw.masked_fill_(~allowed[..., None], 0.)
    denom = (allowed.float() @ kernel.T).clamp_min(1e-8)
    mean = torch.stack([(raw[..., k].contiguous() @ kernel.T)/denom for k in range(3)], dim=2)
    mean.masked_fill_(~allowed[..., None], 0.)
    if not torch.isfinite(mean).all():
        raise FloatingPointError('Invalid magnetic evidence')
    return raw, mean.clamp_(0., 1.), scale.cpu().tolist()


@torch.no_grad()
def fuse_inputs(original, magnetic, dropped=(), gate=True):
    """Mask groups before calculating the gate, so no discarded feature can leak."""
    q, n, d = magnetic.shape
    if d != 3 or original.shape != (q, q, 7) or n >= q:
        raise ValueError('Inconsistent reference bank')
    keep = [i for i in range(3) if i not in dropped]
    if not keep or not set(dropped).issubset({0, 1, 2}):
        raise ValueError('Expected a non-empty subset of the three radio channels')
    x = original.new_zeros(original.shape)
    x[:, :n, :4] = original[:, :n, :4]
    if dropped:
        x[:, :n, list(dropped)] = 0.
    support = x[:, :n, keep].mean(2, keepdim=True).clamp(0., 1.) if gate else 1.
    x[:, :n, 4:] = support * (magnetic - .5)
    return x


class MagneticResidual(nn.Module):
    """Use the identical Wi-Fi scorer/temperature and RNG as the no-magnet control."""
    def __init__(self, width, adaptive, linear, device):
        super().__init__()
        if width not in (6, 7):
            raise ValueError('Expected 3 or 4 Wi-Fi/device and 3 magnetic channels')
        self.radio_width = width - 3
        self.wifi = fm.make_matcher(self.radio_width, adaptive, linear, device)
        self.gains = nn.Parameter(torch.zeros(3, device=device))

    def forward(self, evidence, allowed):
        radio = evidence[..., :self.radio_width]
        score = self.wifi.scorer(radio).squeeze(-1)
        if self.wifi.adaptive:
            best = score.masked_fill(~allowed, -torch.inf).argmax(1)
            match = radio[torch.arange(len(radio), device=radio.device), best]
            score = score * (.25 + 1.75 * self.wifi.temperature(match).sigmoid())
        # Three signed terms each contribute at most 0.5 logit. Beta cannot amplify them.
        residual = (evidence[..., self.radio_width:] * self.gains.sigmoid()).sum(2)
        return (score + residual).masked_fill(~allowed, -torch.inf).softmax(dim=1)

