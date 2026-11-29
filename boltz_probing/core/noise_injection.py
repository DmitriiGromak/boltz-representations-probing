from __future__ import annotations

import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from boltz_probing.core.recording import (
    PairRepRecorder,
    _resolve_layer_list,
    _unpack_sz,
    find_pairformer_layer_list,
)

NOISE_MODES = ("gaussian", "shuffle", "mean")
NOISE_TARGETS = ("pair", "single", "both")
NOISE_SCALES = ("per_channel", "global")


@dataclass(frozen=True)
class NoiseSpec:
    pass_idx: int
    layer: int
    mode: str = "gaussian"
    alpha: float = 0.0
    draw: int = 0
    target: str = "pair"
    scale: str = "per_channel"
    seed: int = 0
    split: str = ""

    def __post_init__(self):
        if self.mode not in NOISE_MODES:
            raise ValueError(f"mode must be one of {NOISE_MODES}")
        if self.target not in NOISE_TARGETS:
            raise ValueError(f"target must be one of {NOISE_TARGETS}")
        if self.scale not in NOISE_SCALES:
            raise ValueError(f"scale must be one of {NOISE_SCALES}")
        if self.alpha < 0:
            raise ValueError("alpha must be >= 0")
        if self.mode in ("mean", "shuffle") and self.alpha > 1:
            raise ValueError(f"alpha must be in [0, 1] for mode={self.mode!r}")

    def rng_seed(self, ordinal: int, kind: str) -> int:
        tag = f"{self.seed}|{self.split}|{ordinal}|p{self.pass_idx}|l{self.layer}|{self.mode}|{self.alpha:g}|{self.draw}|{kind}"
        return zlib.crc32(tag.encode())


class Calibration:
    """Per-(pass, layer) channel statistics of the clean activations, written by `--stage calibrate`."""

    def __init__(self, path: str | Path):
        with np.load(path) as f:
            self.arrays = {k: f[k] for k in f.files}
        self._cache = {}

    def has(self, kind: str, p: int, l: int) -> bool:
        return f"{kind}_std__p{p}_l{l}" in self.arrays

    def get(self, kind: str, p: int, l: int, scale: str, device):
        key = (kind, p, l, scale, str(device))
        if key not in self._cache:
            if not self.has(kind, p, l):
                raise KeyError(
                    f"No calibration statistics for kind={kind!r} pass={p} layer={l}. "
                    f"Run `--stage calibrate` on clean checkpoints that include this site."
                )
            mean = self.arrays[f"{kind}_mean__p{p}_l{l}"].astype(np.float32)
            std = self.arrays[f"{kind}_std__p{p}_l{l}"].astype(np.float32)
            if scale == "global":
                std = np.full_like(
                    std, float(np.sqrt(np.mean(std.astype(np.float64) ** 2)))
                )
            self._cache[key] = (
                torch.from_numpy(mean).to(device),
                torch.from_numpy(std).to(device),
            )
        return self._cache[key]


def perturb(
    x: torch.Tensor, spec: NoiseSpec, mean, std, gen: torch.Generator
) -> torch.Tensor:
    """Perturb `x` (..., C). `mean`/`std` are (C,) tensors (ignored by `shuffle`). alpha == 0 -> x unchanged."""
    if spec.alpha == 0:
        return x
    xf = x.float()
    if spec.mode == "gaussian":
        eps = torch.randn(
            xf.shape, generator=gen, device=xf.device, dtype=torch.float32
        )
        out = xf + spec.alpha * std * eps
    elif spec.mode == "mean":
        out = (1.0 - spec.alpha) * xf + spec.alpha * mean
    else:
        c = xf.shape[-1]
        flat = xf.reshape(-1, c)
        sel = torch.rand(flat.shape[0], generator=gen, device=xf.device) < spec.alpha
        idx = sel.nonzero(as_tuple=True)[0]
        perm = idx[torch.randperm(idx.numel(), generator=gen, device=xf.device)]
        out_flat = flat.clone()
        out_flat[idx] = flat[perm]
        out = out_flat.reshape(xf.shape)
    return out.to(x.dtype)


def _repack(out, s, z):
    if isinstance(out, dict):
        new = dict(out)
        for zkey in ("z", "pair", "pair_repr"):
            if zkey in new:
                new[zkey] = z
                break
        if s is not None:
            for skey in ("s", "single", "single_repr"):
                if skey in new:
                    new[skey] = s
                    break
        return new
    if isinstance(out, (tuple, list)):
        if len(out) >= 2:
            return (
                type(out)([s, z, *out[2:]])
                if isinstance(out, list)
                else (s, z, *out[2:])
            )
        return type(out)([z]) if isinstance(out, list) else (z,)
    return z


class NoiseRunState:
    """Shared by the two patched layers; owns per-structure pass counters and the injection ordinal."""

    def __init__(
        self,
        spec: NoiseSpec,
        recorder: PairRepRecorder,
        calibration: Calibration | None,
    ):
        self.spec = spec
        self.recorder = recorder
        self.calibration = calibration
        self.last_layer = -1
        self.call_count = defaultdict(int)
        self.n_injections = 0

    def reset_structure(self):
        self.call_count.clear()

    def reset_run(self):
        self.call_count.clear()
        self.n_injections = 0

    def _record(self, key, s, z):
        dt = self.recorder.storage_dtype
        self.recorder.records[key].append(z.detach().to(dt).cpu())
        if s is not None:
            self.recorder.records_single[key].append(s.detach().to(dt).cpu())

    def _inject(self, s, z):
        sp = self.spec
        ordinal = self.n_injections
        self.n_injections += 1
        if sp.target in ("pair", "both"):
            mean = std = None
            if sp.mode != "shuffle":
                mean, std = self.calibration.get(
                    "z", sp.pass_idx, sp.layer, sp.scale, z.device
                )
            gen = torch.Generator(device=z.device)
            gen.manual_seed(sp.rng_seed(ordinal, "z"))
            z = perturb(z, sp, mean, std, gen)
        if sp.target in ("single", "both"):
            if s is None:
                raise RuntimeError(
                    "noise target includes the single representation, but the layer returned none"
                )
            mean = std = None
            if sp.mode != "shuffle":
                mean, std = self.calibration.get(
                    "s", sp.pass_idx, sp.layer, sp.scale, s.device
                )
            gen = torch.Generator(device=s.device)
            gen.manual_seed(sp.rng_seed(ordinal, "s"))
            s = perturb(s, sp, mean, std, gen)
        return s, z

    def process(self, layer_idx: int, out):
        s, z = _unpack_sz(out)
        p = self.call_count[layer_idx]
        self.call_count[layer_idx] += 1
        sp = self.spec
        if layer_idx == sp.layer and p == sp.pass_idx:
            if sp.alpha != 0:
                s, z = self._inject(s, z)
                out = _repack(out, s, z)
            else:
                self.n_injections += 1
            self._record((p, layer_idx), s, z)
        elif layer_idx == self.last_layer and p >= sp.pass_idx:
            self._record((p, layer_idx), s, z)
        return out


class NoisyRecorder(PairRepRecorder):
    """PairRepRecorder that also keeps the NoiseRunState's per-structure counters in sync."""

    def __init__(self, storage_dtype: torch.dtype = torch.float16):
        super().__init__(storage_dtype=storage_dtype)
        self.noise_state: NoiseRunState | None = None

    def start_new_structure(self):
        super().start_new_structure()
        if self.noise_state is not None:
            self.noise_state.reset_structure()

    def reset(self):
        super().reset()
        if self.noise_state is not None:
            self.noise_state.reset_run()


def make_noise_layer_class(base_cls):
    class NoiseInjectingPairformerLayer(base_cls):
        _state: NoiseRunState | None = None
        _checkpoint_idx = -1

        def forward(self, *args, **kwargs):
            out = super().forward(*args, **kwargs)
            st = NoiseInjectingPairformerLayer._state
            return out if st is None else st.process(self._checkpoint_idx, out)

    return NoiseInjectingPairformerLayer


def attach_noise_hooks(
    model: torch.nn.Module,
    spec: NoiseSpec,
    state: NoiseRunState,
    layer_attr_path: str | None = None,
    name_hint: str = "pairformer",
) -> str:
    if layer_attr_path is None:
        found_path, layer_list = find_pairformer_layer_list(model, name_hint)
    else:
        found_path, layer_list = _resolve_layer_list(model, layer_attr_path)
    last = len(layer_list) - 1
    if not 0 <= spec.layer <= last:
        raise IndexError(
            f"injection layer {spec.layer} out of range for '{found_path}' ({len(layer_list)} layers)"
        )
    state.last_layer = last
    patched = {}
    for idx in sorted({spec.layer, last}):
        layer = layer_list[idx]
        base_cls = type(layer)
        if base_cls not in patched:
            patched[base_cls] = make_noise_layer_class(base_cls)
        cls = patched[base_cls]
        layer.__class__ = cls
        layer._checkpoint_idx = idx
        cls._state = state
    return found_path


def select_keep_keys(keys: Sequence[tuple], pass_idx: int, layer: int) -> list[tuple]:
    """Keep (P, k), (P, last), (final_pass, last) out of everything the recorder captured."""
    keys = list(keys)
    if not keys:
        return []
    last = max(l for _, l in keys)
    passes_at_last = [p for p, l in keys if l == last]
    want = {(pass_idx, layer), (pass_idx, last)}
    if passes_at_last:
        want.add((max(passes_at_last), last))
    return sorted(k for k in keys if k in want)


def run_noise_prediction(
    manifest: dict,
    checkpoint_path: str,
    work_dir,
    spec: NoiseSpec,
    calibration: Calibration | None,
    recycling_steps: int,
    sampling_steps: int,
    layer_attr_path: str | None = None,
    msa: str | None = None,
    use_msa_server: bool = False,
    cache: str | None = None,
    devices: int = 1,
    max_retries: int = 3,
    base_seed: int = 42,
    storage_dtype="float16",
):
    """Mirror of cli_bootstrap.run_instrumented_prediction with the noise-injecting hooks instead of the recorder."""
    from boltz.model.models.boltz2 import Boltz2

    from boltz_probing.core import cli_bootstrap as cb

    if spec.alpha != 0 and spec.mode != "shuffle" and calibration is None:
        raise ValueError(
            "gaussian/mean modes need a Calibration (run --stage calibrate first)"
        )
    cb.STRUCTURE_ORDER.clear()
    recorder = NoisyRecorder(storage_dtype=cb.resolve_storage_dtype(storage_dtype))
    state = NoiseRunState(spec, recorder, calibration)
    recorder.noise_state = state

    yaml_dir = cb.prepare_yaml_inputs(manifest, Path(work_dir) / "yaml_inputs", msa=msa)
    original = Boltz2.load_from_checkpoint

    def patched(*args, **kwargs):
        model = original(*args, **kwargs)
        found = attach_noise_hooks(model, spec, state, layer_attr_path)
        print(
            f"[noise] hooks attached at {found}: inject (pass={spec.pass_idx}, layer={spec.layer}) "
            f"mode={spec.mode} alpha={spec.alpha:g} draw={spec.draw} target={spec.target}; last layer={state.last_layer}"
        )
        return model

    Boltz2.load_from_checkpoint = patched
    ds_cls, orig_getitem = cb._patch_prediction_dataset(recorder)
    try:
        last_err = None
        for attempt in range(max_retries):
            seed = base_seed + attempt
            cb.STRUCTURE_ORDER.clear()
            recorder.reset()
            try:
                cb.run_boltz_predict_cli(
                    yaml_dir,
                    Path(work_dir),
                    checkpoint_path,
                    recycling_steps,
                    sampling_steps=sampling_steps,
                    seed=seed,
                    cache=cache,
                    use_msa_server=use_msa_server,
                    devices=devices,
                )
                last_err = None
                break
            except Exception as e:
                is_svd = "LinAlgError" in type(e).__name__ or "svd" in str(e).lower()
                if is_svd and attempt < max_retries - 1:
                    print(
                        f"[noise] SVD-related failure on seed={seed} ({e}); retrying ({attempt + 1}/{max_retries})"
                    )
                    last_err = e
                    continue
                raise
        if last_err is not None:
            raise last_err
    finally:
        Boltz2.load_from_checkpoint = original
        cb._restore_prediction_dataset(ds_cls, orig_getitem)

    if set(cb.STRUCTURE_ORDER) != set(manifest.keys()):
        print(
            f"[noise][warning] recovered structure ids ({len(cb.STRUCTURE_ORDER)}) differ from the manifest ({len(manifest)})"
        )
    return recorder, list(cb.STRUCTURE_ORDER)
