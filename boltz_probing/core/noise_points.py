from __future__ import annotations

import re
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch

from boltz_probing.core.noise_injection import (
    NoiseSpec,
    NoisyRecorder,
    _repack,
    perturb,
)
from boltz_probing.core.recording import (
    _resolve_layer_list,
    _unpack_sz,
    find_pairformer_layer_list,
)

TENSOR_MODES = ("gaussian", "mean", "shuffle")
MSA_MODES = ("col_shuffle", "row_drop")
TARGETS = ("pair", "single", "both")
_MSA_ROW_KEYS = ("msa", "msa_mask", "has_deletion", "deletion_value", "msa_paired")


def parse_point(name: str):
    """-> (kind, pass_idx, layer). layer == -1 means 'last Pairformer layer'."""
    if name in ("msa", "embed"):
        return name, None, None
    m = re.fullmatch(r"p(\d+)_l(\d+)", name)
    if m:
        return "post", int(m.group(1)), int(m.group(2))
    m = re.fullmatch(r"p(\d+)_end", name)
    if m:
        return "post", int(m.group(1)), -1
    raise ValueError(f"Unknown point {name!r}; use msa, embed, p<P>_l<L> or p<P>_end")


def expected_keys(layers: Sequence[int], recycling_steps: int) -> set:
    return {(p, l) for p in range(recycling_steps + 1) for l in layers}


@dataclass(frozen=True)
class PointSpec:
    point: str
    mode: str
    alpha: float = 0.0
    draw: int = 0
    target: str = "pair"
    seed: int = 0
    split: str = ""

    def __post_init__(self):
        kind, _, _ = parse_point(self.point)
        modes = MSA_MODES if kind == "msa" else TENSOR_MODES
        if self.mode not in modes:
            raise ValueError(
                f"mode {self.mode!r} invalid for point {self.point!r}; choose from {modes}"
            )
        if self.target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}")
        if self.alpha < 0 or (self.mode != "gaussian" and self.alpha > 1):
            raise ValueError("alpha must be >= 0 (and <= 1 except for gaussian)")

    @property
    def kind(self) -> str:
        return parse_point(self.point)[0]

    @property
    def pass_idx(self):
        return parse_point(self.point)[1]

    @property
    def layer(self):
        return parse_point(self.point)[2]

    def rng_seed(self, ordinal: int, tag: str) -> int:
        s = f"{self.seed}|{self.split}|{ordinal}|{self.point}|{self.mode}|{self.alpha:g}|{self.draw}|{tag}"
        return zlib.crc32(s.encode())


def corrupt_msa(feats: dict, spec: PointSpec, ordinal: int) -> dict:
    """Return a shallow copy with the non-query MSA rows shuffled or masked."""
    if "msa" not in feats:
        raise KeyError(
            f"feats has no 'msa' entry; available keys: {sorted(feats.keys())}"
        )
    msa = feats["msa"]
    B, N, L = msa.shape[:3]
    dev = msa.device
    new = dict(feats)
    if N <= 1 or spec.alpha == 0:
        return new
    gen = torch.Generator(device=dev)
    gen.manual_seed(spec.rng_seed(ordinal, "msa"))
    if spec.mode == "col_shuffle":
        keys = torch.rand(B, N, L, generator=gen, device=dev)
        keys[:, 0, :] = -1.0
        col_sel = torch.rand(B, 1, L, generator=gen, device=dev) < spec.alpha
        ident = (
            torch.arange(N, device=dev, dtype=torch.float32)
            .view(1, N, 1)
            .expand(B, N, L)
        )
        perm = torch.where(col_sel, keys, ident).argsort(dim=1)
        for k in _MSA_ROW_KEYS:
            x = feats.get(k)
            if x is None or x.dim() < 3 or tuple(x.shape[:3]) != (B, N, L):
                continue
            idx = (
                perm
                if x.dim() == 3
                else perm.unsqueeze(-1).expand(-1, -1, -1, x.shape[-1])
            )
            new[k] = torch.gather(x, 1, idx)
    else:
        drop = torch.rand(B, N, generator=gen, device=dev) < spec.alpha
        drop[:, 0] = False
        mask = feats["msa_mask"]
        new["msa_mask"] = torch.where(drop[:, :, None], torch.zeros_like(mask), mask)
    return new


class PointRunState:
    """Per-run state shared by the patched Pairformer layers (and the Boltz2.forward wrapper for the msa point)."""

    def __init__(
        self, spec: PointSpec, recorder: NoisyRecorder, record_layers: Sequence[int]
    ):
        self.spec = spec
        self.recorder = recorder
        self.record_layers = set(record_layers)
        self.last_layer = -1
        self.inject_layer = None
        self.call_count = defaultdict(int)
        self.n_inject = 0
        self.n_msa = 0
        self.max_msa_rows = 0

    def reset_structure(self):
        self.call_count.clear()

    def reset_run(self):
        self.call_count.clear()
        self.n_inject = 0
        self.n_msa = 0

    def maybe_corrupt_msa(self, feats: dict) -> dict:
        if self.spec.kind != "msa":
            return feats
        self.max_msa_rows = max(
            self.max_msa_rows, int(feats["msa"].shape[1]) if "msa" in feats else 0
        )
        out = corrupt_msa(feats, self.spec, self.n_msa)
        self.n_msa += 1
        return out

    def _perturb_sz(self, s, z):
        sp = self.spec
        ns = NoiseSpec(pass_idx=0, layer=0, mode=sp.mode, alpha=sp.alpha)
        ordinal = self.n_inject
        self.n_inject += 1

        def one(x, tag):
            flat = x.float().reshape(-1, x.shape[-1])
            gen = torch.Generator(device=x.device)
            gen.manual_seed(sp.rng_seed(ordinal, tag))
            return perturb(x, ns, flat.mean(0), flat.std(0), gen)

        if sp.target in ("pair", "both"):
            z = one(z, "z")
        if sp.target in ("single", "both"):
            if s is None:
                raise RuntimeError(
                    "target includes the single representation but it is None here"
                )
            s = one(s, "s")
        return s, z

    def pre(self, layer_idx: int, args: tuple, kwargs: dict):
        """Called before a patched layer runs; implements the `embed` point (input of layer 0, pass 0)."""
        sp = self.spec
        if (
            sp.kind == "embed"
            and layer_idx == 0
            and self.call_count[0] == 0
            and sp.alpha != 0
        ):
            if len(args) >= 2:
                s, z = self._perturb_sz(args[0], args[1])
                args = (s, z, *args[2:])
            else:
                kwargs = dict(kwargs)
                kwargs["s"], kwargs["z"] = self._perturb_sz(kwargs["s"], kwargs["z"])
        return args, kwargs

    def post(self, layer_idx: int, out):
        s, z = _unpack_sz(out)
        p = self.call_count[layer_idx]
        self.call_count[layer_idx] += 1
        sp = self.spec
        if (
            sp.kind == "post"
            and layer_idx == self.inject_layer
            and p == sp.pass_idx
            and sp.alpha != 0
        ):
            s, z = self._perturb_sz(s, z)
            out = _repack(out, s, z)
        if layer_idx in self.record_layers:
            dt = self.recorder.storage_dtype
            self.recorder.records[(p, layer_idx)].append(z.detach().to(dt).cpu())
            if s is not None:
                self.recorder.records_single[(p, layer_idx)].append(
                    s.detach().to(dt).cpu()
                )
        return out


def make_point_layer_class(base_cls):
    class PointInjectingPairformerLayer(base_cls):
        _state: PointRunState | None = None
        _checkpoint_idx = -1

        def forward(self, *args, **kwargs):
            st = PointInjectingPairformerLayer._state
            if st is not None:
                args, kwargs = st.pre(self._checkpoint_idx, args, kwargs)
            out = super().forward(*args, **kwargs)
            return out if st is None else st.post(self._checkpoint_idx, out)

    return PointInjectingPairformerLayer


def attach_point_hooks(
    model: torch.nn.Module,
    state: PointRunState,
    layer_attr_path: str | None = None,
    name_hint: str = "pairformer",
) -> str:
    if layer_attr_path is None:
        found_path, layer_list = find_pairformer_layer_list(model, name_hint)
    else:
        found_path, layer_list = _resolve_layer_list(model, layer_attr_path)
    last = len(layer_list) - 1
    bad = [l for l in state.record_layers if not 0 <= l <= last]
    if bad:
        raise IndexError(
            f"record layers {bad} out of range for '{found_path}' ({len(layer_list)} layers)"
        )
    sp = state.spec
    state.last_layer = last
    if sp.kind == "post":
        state.inject_layer = last if sp.layer < 0 else sp.layer
        if not 0 <= state.inject_layer <= last:
            raise IndexError(
                f"injection layer {state.inject_layer} out of range (0..{last})"
            )
    patch_idx = set(state.record_layers) | {0}
    if state.inject_layer is not None:
        patch_idx.add(state.inject_layer)
    patched = {}
    for idx in sorted(patch_idx):
        layer = layer_list[idx]
        base_cls = type(layer)
        if base_cls not in patched:
            patched[base_cls] = make_point_layer_class(base_cls)
        cls = patched[base_cls]
        layer.__class__ = cls
        layer._checkpoint_idx = idx
        cls._state = state
    return found_path


def run_point_prediction(
    manifest: dict,
    checkpoint_path: str,
    work_dir,
    spec: PointSpec,
    record_layers: Sequence[int],
    recycling_steps: int,
    sampling_steps: int,
    layer_attr_path: str | None = None,
    msa: str | None = None,
    clean_split_dir: str | None = None,
    use_msa_server: bool = False,
    cache: str | None = None,
    devices: int = 1,
    max_retries: int = 3,
    base_seed: int = 42,
    storage_dtype="float16",
):
    from boltz.model.models.boltz2 import Boltz2

    from boltz_probing.core import cli_bootstrap as cb

    cb.STRUCTURE_ORDER.clear()
    recorder = NoisyRecorder(storage_dtype=cb.resolve_storage_dtype(storage_dtype))
    state = PointRunState(spec, recorder, record_layers)
    recorder.noise_state = state

    if msa == "auto":
        try:
            from boltz_probing.core.noise_injection import _prepare_yaml_with_clean_msa
        except ImportError as e:
            raise ImportError(
                "--msa auto needs _prepare_yaml_with_clean_msa in noise_injection.py "
                "(the MSA-reuse patch)"
            ) from e
        if clean_split_dir is None:
            raise ValueError("--msa auto needs clean_split_dir")
        yaml_dir = _prepare_yaml_with_clean_msa(
            manifest, Path(work_dir) / "yaml_inputs", clean_split_dir
        )
    else:
        yaml_dir = cb.prepare_yaml_inputs(
            manifest, Path(work_dir) / "yaml_inputs", msa=msa
        )

    orig_loader = Boltz2.load_from_checkpoint

    def patched_loader(*args, **kwargs):
        model = orig_loader(*args, **kwargs)
        found = attach_point_hooks(model, state, layer_attr_path)
        print(
            f"[points] hooks at {found}: point={spec.point} mode={spec.mode} alpha={spec.alpha:g} "
            f"draw={spec.draw} target={spec.target}; recording layers {sorted(state.record_layers)} "
            f"(last layer={state.last_layer})"
        )
        return model

    Boltz2.load_from_checkpoint = patched_loader
    orig_forward = Boltz2.forward
    if spec.kind == "msa" and spec.alpha != 0:

        def patched_forward(self, feats, *args, **kwargs):
            return orig_forward(self, state.maybe_corrupt_msa(feats), *args, **kwargs)

        Boltz2.forward = patched_forward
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
                        f"[points] SVD-related failure on seed={seed} ({e}); retrying ({attempt + 1}/{max_retries})"
                    )
                    last_err = e
                    continue
                raise
        if last_err is not None:
            raise last_err
    finally:
        Boltz2.load_from_checkpoint = orig_loader
        Boltz2.forward = orig_forward
        cb._restore_prediction_dataset(ds_cls, orig_getitem)

    if spec.kind == "msa" and spec.alpha != 0 and state.max_msa_rows <= 1:
        print(
            f"[points][warning] MSA point had at most {state.max_msa_rows} row(s): with a single-sequence/empty "
            f"MSA there is nothing to corrupt, so this cell equals the clean run."
        )
    if set(cb.STRUCTURE_ORDER) != set(manifest.keys()):
        print(
            f"[points][warning] recovered structure ids ({len(cb.STRUCTURE_ORDER)}) differ from the manifest "
            f"({len(manifest)})"
        )
    return recorder, list(cb.STRUCTURE_ORDER)
