"""Three-class, array-based World-GAN adaptation (Awiszus et al., CoG 2021)."""

import hashlib
from itertools import product
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SOURCE_REVISION = "6e09278c5cef5d40f4faae37e22f92899c88113f"
SCALES = (0.25, 0.5, 0.75, 1.0)


def _block_embeddings(grid, steps, generator, device):
    """Fit a weighted skip-gram model on directed 26-neighbor pairs."""
    classes, mapped = np.unique(grid, return_inverse=True)
    tokens = mapped.reshape(grid.shape)
    n = len(classes)
    counts = np.zeros((n, n), dtype=np.float32)
    for delta in product((-1, 0, 1), repeat=3):
        if delta == (0, 0, 0):
            continue
        source = tuple(slice(max(0, -v), d - max(0, v)) for v, d in zip(delta, grid.shape))
        target = tuple(slice(max(0, v), d - max(0, -v)) for v, d in zip(delta, grid.shape))
        pairs = tokens[source] * n + tokens[target]
        counts += np.bincount(pairs.ravel(), minlength=n * n).reshape(n, n)
    frequencies = np.bincount(tokens.ravel()) / tokens.size
    keep = np.minimum(1.0, np.sqrt(frequencies / 0.001 + 1) * 0.001 / frequencies)
    weights = torch.as_tensor(counts * keep[:, None], device=device, dtype=torch.float32)
    weights /= weights.sum()
    embeddings = nn.Parameter(torch.randn(n, 32, device=device, generator=generator) * 0.1)
    context = nn.Parameter(torch.zeros(n, 32, device=device))
    optimizer = torch.optim.Adam((embeddings, context), lr=0.03)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = -(weights * (embeddings @ context.T).log_softmax(dim=1)).sum()
        loss.backward()
        optimizer.step()
    return torch.as_tensor(classes, device=device), embeddings.detach(), tokens


def _patch_model(channels, width, output, seed, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv3d(channels, width, 3), nn.BatchNorm3d(width), nn.LeakyReLU(0.2),
            nn.Conv3d(width, width, 3), nn.BatchNorm3d(width), nn.LeakyReLU(0.2),
            nn.Conv3d(width, output, 3),
        )
        for layer in model:
            if isinstance(layer, nn.Conv3d):
                nn.init.normal_(layer.weight, 0, 0.02)
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.BatchNorm3d):
                nn.init.normal_(layer.weight, 1, 0.02)
    return model.to(device)


def _resize(volume, shape):
    return F.interpolate(volume, size=shape, mode="trilinear", align_corners=True)


def _generate(model, previous, noise, amplitude):
    return previous + model(F.pad(previous + amplitude * noise, (3,) * 6, mode="replicate"))


def _gradient_penalty(critic, real, fake, rng):
    mix = torch.rand((1, 1, 1, 1, 1), device=real.device, generator=rng)
    mixed = (mix * real + (1 - mix) * fake).requires_grad_()
    scores = critic(mixed)
    gradients, = torch.autograd.grad(scores, mixed, torch.ones_like(scores), create_graph=True)
    return (gradients.norm(2, dim=1) - 1).square().mean()


class WorldGAN:
    def __init__(self, state, device):
        self.state = state
        self.device = torch.device(device)
        self.generators = []
        for params in state["generators"]:
            model = _patch_model(32, state["settings"]["width"], 32, 0, self.device)
            model.load_state_dict(params)
            self.generators.append(model.eval().requires_grad_(False))

    @torch.no_grad()
    def _draw(self, count, rng=None):
        volume = None
        for i, model in enumerate(self.generators):
            fixed_noise = self.state["noise"][i]
            shape = fixed_noise.shape
            previous = torch.zeros_like(fixed_noise).expand(count, *shape[1:]) if volume is None else _resize(volume, shape[2:])
            noise = fixed_noise if rng is None else torch.randn(
                (count, *shape[1:]), device=self.device, generator=rng
            )
            volume = _generate(model, previous, noise, self.state["amplitudes"][i])
        return volume

    @torch.no_grad()
    def sample(self, seed):
        rng = torch.Generator(device=self.device).manual_seed(seed)
        vectors = self._draw(1, rng)[0].movedim(0, -1)
        embeddings = self.state["embeddings"]
        if not torch.isfinite(vectors).all():
            return None
        # The squared norm of each voxel cancels in the nearest-embedding comparison.
        indices = (embeddings.square().sum(1) - 2 * vectors @ embeddings.T).argmin(dim=-1)
        return self.state["classes"][indices].cpu().numpy().astype(np.int8)

    @classmethod
    def fit(cls, grid, path, seed, device, settings, log=print):
        """Fit one exemplar and atomically checkpoint each finished scale."""
        start = perf_counter()
        device = torch.device(device)
        if grid.ndim != 3 or min(grid.shape) < 8 or any(value < 1 for value in settings.values()):
            raise ValueError("World-GAN needs a 3D exemplar at least 8 voxels per axis and positive settings")
        identity = dict(
            grid=hashlib.sha256(grid.tobytes()).hexdigest(), shape=list(grid.shape),
            seed=seed, settings=settings, revision=SOURCE_REVISION,
        )
        if path.exists():
            state = torch.load(path, map_location=device, weights_only=True)
            if state["identity"] != identity:
                raise ValueError(f"World-GAN checkpoint settings do not match {path}")
            tokens = np.searchsorted(state["classes"].cpu().numpy(), grid)
        else:
            rng = torch.Generator(device=device).manual_seed(seed)
            classes, embeddings, tokens = _block_embeddings(grid, settings["embedding_steps"], rng, device)
            state = dict(
                identity=identity, settings=settings, classes=classes, embeddings=embeddings,
                generators=[], noise=[], amplitudes=[], fit_seconds=perf_counter() - start,
            )
        fitted = cls(state, device)
        real = state["embeddings"][torch.as_tensor(tokens, device=device)].movedim(-1, 0).unsqueeze(0)
        for i in range(len(fitted.generators), len(SCALES)):
            with torch.backends.cudnn.flags(enabled=device.type == "cuda", deterministic=True):
                fitted._fit_scale(real, i, seed, log)
            tmp = path.with_suffix(".tmp")
            torch.save(state, tmp)
            tmp.replace(path)
        return fitted

    def _fit_scale(self, finest, scale_index, seed, log):
        start = perf_counter()
        options = self.state["settings"]
        size = tuple(max(8, round(n * SCALES[scale_index])) for n in finest.shape[2:])
        real = _resize(finest, size)
        seed = seed + 3 * scale_index + 1
        rng = torch.Generator(device=self.device).manual_seed(seed)
        first = scale_index == 0
        previous = torch.zeros_like(real) if first else _resize(self._draw(1), size)
        fixed = torch.randn(real.shape, device=self.device, generator=rng) if first else torch.zeros_like(real)
        amplitude = 1.0 if first else 0.1 * (previous - real).square().mean().sqrt().item()
        width = options["width"]
        model = _patch_model(32, width, 32, seed + 1, self.device)
        critic = _patch_model(32, width, 1, seed + 2, self.device)
        if not first:
            model.load_state_dict(self.state["generators"][-1])
            critic.load_state_dict(self.state["critic"])
        opt_g = torch.optim.Adam(model.parameters(), lr=5e-4, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(critic.parameters(), lr=5e-4, betas=(0.5, 0.999))
        schedules = [
            torch.optim.lr_scheduler.MultiStepLR(opt, (1600, 2500), gamma=0.1)
            for opt in (opt_g, opt_d)
        ]
        for _ in range(options["steps"]):
            prior = previous if first else _resize(self._draw(1, rng), size)
            noise = torch.randn(real.shape, device=self.device, generator=rng)
            critic.requires_grad_(True)
            for _ in range(options["inner_steps"]):
                opt_d.zero_grad()
                with torch.no_grad():
                    fake = _generate(model, prior, noise, amplitude)
                loss_d = critic(fake).mean() - critic(real).mean()
                loss_d = loss_d + 10.0 * _gradient_penalty(critic, real, fake, rng)
                loss_d.backward()
                opt_d.step()
            critic.requires_grad_(False)
            for _ in range(options["inner_steps"]):
                opt_g.zero_grad()
                fake = _generate(model, prior, noise, amplitude)
                reconstruction = _generate(model, previous, fixed, amplitude)
                loss_g = -critic(fake).mean() + 100.0 * F.mse_loss(reconstruction, real)
                loss_g.backward()
                opt_g.step()
            for schedule in schedules:
                schedule.step()
        if not (torch.isfinite(loss_d) & torch.isfinite(loss_g)):
            raise RuntimeError(f"World-GAN training diverged at scale {scale_index + 1}")
        self.generators.append(model.eval().requires_grad_(False))
        self.state["generators"].append(model.state_dict())
        self.state["critic"] = critic.state_dict()
        self.state["noise"].append(fixed)
        self.state["amplitudes"].append(amplitude)
        seconds = perf_counter() - start
        self.state["fit_seconds"] += seconds
        log(f"World-GAN scale {scale_index + 1}/{len(SCALES)} {size}, {seconds:.1f}s")
