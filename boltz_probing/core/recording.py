from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import torch


def _unpack_sz(out):
    """
    Assumes the Pairformer layer's forward() returns either:
      - a dict with pair key in ("z", "pair", "pair_repr") and, optionally,
        a single key in ("s", "single", "single_repr"), or
      - a (s, z) tuple/list (the conventional AF-style Pairformer signature), or
      - just the pair tensor `z` on its own (s=None).
    Returns (s_or_None, z).
    """
    if isinstance(out, dict):
        z = None
        for zkey in ("z", "pair", "pair_repr"):
            if zkey in out:
                z = out[zkey]
                break
        if z is None:
            raise KeyError(
                f"Could not find pair representation in output keys: {list(out.keys())}"
            )
        s = None
        for skey in ("s", "single", "single_repr"):
            if skey in out:
                s = out[skey]
                break
        return s, z
    if isinstance(out, (tuple, list)):
        if len(out) >= 2:
            return out[0], out[1]  # conventional (s, z)
        return None, out[0]
    return None, out


def find_pairformer_layer_list(model: torch.nn.Module, name_hint: str = "pairformer"):
    """
    Scans model.named_modules() for nn.ModuleList instances whose element
    class name contains `name_hint`, and returns (dotted_name, module_list)
    for the longest match.
    """
    candidates = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) > 0:
            child_cls = type(module[0]).__name__.lower()
            if name_hint in child_cls or name_hint in name.lower():
                candidates.append((name, module))

    if not candidates:
        available = [
            (name, len(m), type(m[0]).__name__)
            for name, m in model.named_modules()
            if isinstance(m, torch.nn.ModuleList) and len(m) > 0
        ]
        raise RuntimeError(
            "Could not auto-locate the Pairformer layer list (no ModuleList "
            f"matched hint='{name_hint}'). All ModuleLists found in the model:\n"
            + "\n".join(f"  {n}: {ln} x {c}" for n, ln, c in available)
            + "\nPass layer_attr_path explicitly to attach_recorder() once you "
            "identify the right one from this list."
        )

    name, module = max(candidates, key=lambda nc: len(nc[1]))
    return name, module


def _resolve_layer_list(model: torch.nn.Module, layer_attr_path: str | None):
    if layer_attr_path is not None:
        obj = model
        for attr in layer_attr_path.split("."):
            obj = getattr(obj, attr)
        return layer_attr_path, obj
    return find_pairformer_layer_list(model)


class PairRepRecorder:
    """Collect pair and single activations for the selected layers.

    Each layer's call count identifies the current pass. Reset those counts
    at each structure boundary while keeping the accumulated activations.
    """

    def __init__(self, storage_dtype: torch.dtype = torch.float16):
        self.records = defaultdict(list)
        self.records_single = defaultdict(list)
        self._layer_call_count = defaultdict(int)
        self.storage_dtype = storage_dtype

    def record(self, layer_idx: int, s: "torch.Tensor | None", z: torch.Tensor):
        recycle_idx = self._layer_call_count[layer_idx]
        self._layer_call_count[layer_idx] += 1
        key = (recycle_idx, layer_idx)
        self.records[key].append(z.detach().to(self.storage_dtype).cpu())
        if s is not None:
            self.records_single[key].append(s.detach().to(self.storage_dtype).cpu())

    def reset(self):
        self.records.clear()
        self.records_single.clear()
        self._layer_call_count.clear()

    def start_new_structure(self):
        """Reset only the per-layer recycle counters, keeping accumulated records."""
        self._layer_call_count.clear()


def make_recording_layer_class(base_layer_cls):
    class RecordingPairformerLayer(base_layer_cls):
        _recorder: "PairRepRecorder | None" = None
        _checkpoint_idx = -1

        def forward(self, *args, **kwargs):
            out = super().forward(*args, **kwargs)
            if RecordingPairformerLayer._recorder is not None:
                s, z = _unpack_sz(out)
                RecordingPairformerLayer._recorder.record(self._checkpoint_idx, s, z)
            return out

    return RecordingPairformerLayer


def attach_recorder(
    model: torch.nn.Module,
    checkpoint_layers: Sequence[int],
    recorder: PairRepRecorder,
    layer_attr_path: str | None = None,
    name_hint: str = "pairformer",
) -> str:
    """
    Swaps the __class__ of each selected layer instance in place. Returns the
    dotted path where the layer list was found (auto-discovered or given).
    """
    found_path, layer_list = _resolve_layer_list(model, layer_attr_path)
    if layer_attr_path is None:
        found_path, layer_list = find_pairformer_layer_list(model, name_hint)

    max_idx = len(layer_list) - 1
    bad = [i for i in checkpoint_layers if i > max_idx]
    if bad:
        raise IndexError(
            f"checkpoint_layers {bad} out of range; layer list '{found_path}' has {len(layer_list)} layers"
        )

    patched_classes = {}
    for idx, layer in enumerate(layer_list):
        if idx not in checkpoint_layers:
            continue
        base_cls = type(layer)
        if base_cls not in patched_classes:
            patched_classes[base_cls] = make_recording_layer_class(base_cls)
        recording_cls = patched_classes[base_cls]
        layer.__class__ = recording_cls
        layer._checkpoint_idx = idx
        recording_cls._recorder = recorder

    return found_path


def detach_recorder(
    model: torch.nn.Module, layer_attr_path: str, checkpoint_layers: Sequence[int]
):
    """Restores original classes after the experiment, given the path returned by attach_recorder."""
    obj = model
    for attr in layer_attr_path.split("."):
        obj = getattr(obj, attr)
    layer_list = obj

    for idx, layer in enumerate(layer_list):
        if idx not in checkpoint_layers:
            continue
        base_cls = layer.__class__.__bases__[0]
        layer.__class__ = base_cls
