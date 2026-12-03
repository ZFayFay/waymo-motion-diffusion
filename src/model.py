"""Scene encoder, regression decoder and diffusion denoiser (PyTorch).

All models see the same inputs (src/data.py) through the same SceneEncoder. Sizes are chosen to train on one laptop.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL, HEADS, ENC_LAYERS, DEC_LAYERS = 128, 4, 3, 3
FUT, K = 80, 6


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class SceneEncoder(nn.Module):
    """Tokens: target agent (1), neighbors (32), map segments (128), traffic lights (16), then a transformer."""

    def __init__(self, d=D_MODEL):
        super().__init__()
        self.agent = mlp(11 * 7 + 4, d, d)                     # history + one-hot type
        self.nei = mlp(11 * 10, d, d)
        self.pt = mlp(12, d, d)                                # per map point, then max-pooled (PointNet)
        self.poly = nn.Linear(d, d)
        self.tl = mlp(11, d, d)
        self.kind = nn.Embedding(4, d)                          # token kind: agent, neighbor, map, light
        layer = nn.TransformerEncoderLayer(d, HEADS, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, ENC_LAYERS)

    def forward(self, b):
        B = b["hist"].shape[0]
        typ = F.one_hot(b["type"].long().clamp(0, 3), 4).float()
        a = self.agent(torch.cat([b["hist"].reshape(B, -1), typ], 1))[:, None]
        n = self.nei(b["nei"].reshape(B, 32, -1))
        n_mask = b["nei"][:, :, -1, 6] == 0                    # neighbor not valid now
        p = self.pt(b["poly"].float())
        pt_valid = b["poly"][..., 4:].float().sum(-1) > 0
        p = self.poly(p.masked_fill(~pt_valid[..., None], -1e4).max(2).values)
        p_mask = ~pt_valid.any(2)
        p = p.masked_fill(p_mask[..., None], 0)
        t = self.tl(b["tl"])
        t_mask = b["tl"][:, :, 2:].sum(-1) == 0
        x = torch.cat([a + self.kind.weight[0], n + self.kind.weight[1], p + self.kind.weight[2], t + self.kind.weight[3]], 1)
        mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), n_mask, p_mask, t_mask], 1)
        return self.tf(x, src_key_padding_mask=mask), mask


class Regressor(nn.Module):
    """K learned queries attend to the scene and each output a full 8 s trajectory and a score."""

    def __init__(self, d=D_MODEL):
        super().__init__()
        self.enc = SceneEncoder(d)
        self.q = nn.Parameter(torch.randn(K, d) * 0.02)
        layer = nn.TransformerDecoderLayer(d, HEADS, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, DEC_LAYERS)
        self.traj = mlp(d, d, FUT * 2)
        self.score = mlp(d, d, 1)

    def forward(self, b):
        ctx, mask = self.enc(b)
        q = self.q[None].expand(ctx.shape[0], -1, -1) + ctx[:, :1]
        h = self.dec(q, ctx, memory_key_padding_mask=mask)
        return self.traj(h).reshape(-1, K, FUT, 2), self.score(h).squeeze(-1)


def regression_loss(traj, score, fut, valid):
    """Winner-take-all: regress only the mode closest to the truth, classify which mode that is."""
    v = valid.float()[:, None, :, None]
    err = (F.smooth_l1_loss(traj, fut[:, None], reduction="none") * v).sum((2, 3)) / v.sum((2, 3)).clamp(min=1)
    best = err.argmin(1)
    return err.gather(1, best[:, None]).mean() + F.cross_entropy(score, best)


class FourierSigma(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.register_buffer("w", torch.randn(d // 2) * 4.0)

    def forward(self, s):
        x = torch.log(s)[:, None] / 4 * self.w[None] * 2 * math.pi
        return torch.cat([x.sin(), x.cos()], 1)


class Denoiser(nn.Module):
    """F(c_in x; scene, c_noise) of an EDM-preconditioned diffusion model over a trajectory vector of size `dim`.
    The noisy trajectory is cut into `tokens` tokens that attend to each other and to the scene."""

    def __init__(self, dim, d=D_MODEL, tokens=8):
        super().__init__()
        self.dim, self.tokens = dim, tokens
        self.chunk = math.ceil(dim / tokens)
        self.inp = nn.Linear(self.chunk, d)
        self.pos = nn.Parameter(torch.randn(tokens, d) * 0.02)
        self.sig = nn.Sequential(FourierSigma(d), nn.Linear(d, d), nn.ReLU())
        layer = nn.TransformerDecoderLayer(d, HEADS, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, DEC_LAYERS)
        self.out = nn.Linear(d, self.chunk)

    def forward(self, x, c_noise, ctx, mask):
        B = x.shape[0]
        xp = F.pad(x, (0, self.chunk * self.tokens - self.dim)).reshape(B, self.tokens, self.chunk)
        h = self.inp(xp) + self.pos[None] + self.sig(c_noise)[:, None] + ctx[:, :1]
        h = self.dec(h, ctx, memory_key_padding_mask=mask)
        return self.out(h).reshape(B, -1)[:, :self.dim]


class Diffusion(nn.Module):
    """EDM (Karras et al. 2022). The trajectory lives in a standardized space of size `dim`: either 10 whitened PCA
    coefficients or 160 standardized coordinates. `to_xy` maps it back to (80, 2) meters."""

    SIGMA_DATA, P_MEAN, P_STD = 1.0, -1.2, 1.2

    def __init__(self, dim, basis):
        super().__init__()
        self.enc = SceneEncoder()
        self.den = Denoiser(dim)
        self.dim = dim
        self.register_buffer("mean", torch.as_tensor(basis["mean"], dtype=torch.float32))     # (160,)
        self.register_buffer("W", torch.as_tensor(basis["W"], dtype=torch.float32))           # (dim, 160): z -> xy offset

    def to_xy(self, z):
        return (z @ self.W + self.mean).reshape(*z.shape[:-1], FUT, 2)

    def to_z(self, xy):
        return torch.linalg.lstsq(self.W.T, (xy.reshape(xy.shape[0], -1) - self.mean).T).solution.T

    def denoise(self, x, sigma, ctx, mask):
        sd = self.SIGMA_DATA
        c_skip = sd ** 2 / (sigma ** 2 + sd ** 2)
        c_out = sigma * sd / (sigma ** 2 + sd ** 2).sqrt()
        c_in = 1 / (sigma ** 2 + sd ** 2).sqrt()
        return c_skip[:, None] * x + c_out[:, None] * self.den(c_in[:, None] * x, sigma / 4, ctx, mask)

    def loss(self, b, z0):
        ctx, mask = self.enc(b)
        sigma = (torch.randn(z0.shape[0], device=z0.device) * self.P_STD + self.P_MEAN).exp()
        w = (sigma ** 2 + self.SIGMA_DATA ** 2) / (sigma * self.SIGMA_DATA) ** 2
        D = self.denoise(z0 + torch.randn_like(z0) * sigma[:, None], sigma, ctx, mask)
        return (w[:, None] * (D - z0) ** 2).mean()

    @torch.no_grad()
    def sample(self, b, n=64, steps=32, guide=None, guide_w=0.0, smax=80.0, smin=0.002, rho=7.0, x0=None):
        """Heun sampler. Returns (B, n, 80, 2). `guide(xy) -> cost per sample` steers by the gradient of the cost on the
        denoised estimate, clipped as in MotionDiffuser. x0: optional unit-variance starting noise (B * n, dim)."""
        ctx, mask = self.enc(b)
        B = ctx.shape[0]
        ctx = ctx.repeat_interleave(n, 0)
        mask = mask.repeat_interleave(n, 0)
        dev = ctx.device
        i = torch.arange(steps, device=dev, dtype=torch.float32)
        t = (smax ** (1 / rho) + i / (steps - 1) * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
        t = torch.cat([t, torch.zeros(1, device=dev)])
        x = (x0.to(dev) if x0 is not None else torch.randn(B * n, self.dim, device=dev)) * t[0]

        def d_hat(x, s):
            sig = torch.full((x.shape[0],), float(s), device=dev)
            D = self.denoise(x, sig, ctx, mask)
            if guide is not None and guide_w > 0:
                with torch.enable_grad():
                    Dg = D.detach().requires_grad_(True)
                    g = torch.autograd.grad(guide(self.to_xy(Dg)).sum(), Dg)[0]
                g = (float(s) * g).clamp(-1, 1) / max(float(s), 1e-3)
                D = D - guide_w * float(s) ** 2 * g
            return (x - D) / float(s)

        for k in range(steps):
            d = d_hat(x, t[k])
            x_next = x + (t[k + 1] - t[k]) * d
            if t[k + 1] > 0:
                x_next = x + (t[k + 1] - t[k]) * 0.5 * (d + d_hat(x_next, t[k + 1]))
            x = x_next
        return self.to_xy(x).reshape(B, n, FUT, 2)


def offroad_cost(lane, thresh=3.0, step=5, cover=None):
    """Cost for guidance: mean amount (m) by which points at 2 Hz lie farther than `thresh` from any lane-center point.
    lane: (B, P, 2) lane points per agent, repeated per sample by the caller. cover: (B,) radius beyond which the lane
    map is incomplete; points outside it add no cost."""
    def cost(xy):
        p = xy[:, step - 1::step]                                         # (N, 16, 2)
        d = F.relu(torch.cdist(p, lane).min(-1).values - thresh)
        if cover is not None:
            d = d * (p.norm(dim=-1) <= cover[:, None])
        return d.mean(-1)
    return cost
