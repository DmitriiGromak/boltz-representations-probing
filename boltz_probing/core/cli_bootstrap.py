from __future__ import annotations

import importlib
from pathlib import Path
from typing import Sequence

import torch
import yaml as _yaml

from boltz_probing.core.native_structures import parse_native_structure
from boltz_probing.core.recording import PairRepRecorder, attach_recorder

STRUCTURE_ORDER = []
DEFAULT_SAMPLING_STEPS = 20
_DTYPE_ALIASES = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
    "full": torch.float32,
}


def resolve_storage_dtype(value) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    try:
        return _DTYPE_ALIASES[str(value).lower()]
    except KeyError:
        raise ValueError(
            f"Unknown storage dtype {value!r}; choose one of {sorted(_DTYPE_ALIASES)}"
        )


def write_boltz_yaml(
    structure_id: str, sequence: str, out_dir: Path, msa: str | None = None
) -> Path:
    """
    msa:
        None                          -> omit the "msa" key entirely (REQUIRED
                                          for --use_msa_server to have any effect).
        "empty"                       -> explicit single-sequence mode.
        "/path/to/{structure_id}.a3m" -> per-structure precomputed MSA path.
        "/path/to/fixed.a3m"          -> same literal path for every structure.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    protein_entry = {"id": "A", "sequence": sequence}

    if msa is None:
        pass
    elif msa == "empty":
        protein_entry["msa"] = "empty"
    else:
        protein_entry["msa"] = (
            msa.format(structure_id=structure_id) if "{structure_id}" in msa else msa
        )

    doc = {"sequences": [{"protein": protein_entry}]}
    path = out_dir / f"{structure_id}.yaml"
    with open(path, "w") as f:
        _yaml.safe_dump(doc, f, sort_keys=False)
    return path


def prepare_yaml_inputs(manifest: dict, out_dir: Path, msa: str | None = None) -> Path:
    """manifest: {structure_id: pdb_path}."""
    out_dir = Path(out_dir)
    for structure_id, pdb_path in manifest.items():
        native = parse_native_structure(pdb_path, structure_id)
        write_boltz_yaml(structure_id, native.sequence, out_dir, msa=msa)
    return out_dir


def _randomize_weights(model: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    prev_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    n_reset, n_skipped = 0, 0
    try:
        for name, module in model.named_modules():
            if hasattr(module, "reset_parameters") and callable(
                module.reset_parameters
            ):
                try:
                    module.reset_parameters()
                    n_reset += 1
                except Exception as e:
                    n_skipped += 1
                    print(
                        f"[cli_bootstrap][random_weights] Skipped '{name}' ({type(module).__name__}): {e}"
                    )
    finally:
        torch.random.set_rng_state(prev_state)
    print(
        f"[cli_bootstrap][random_weights] Re-initialized {n_reset} submodule(s) "
        f"(seed={seed}), skipped {n_skipped}."
    )
    return model


def _patch_checkpoint_loader(
    checkpoint_layers: Sequence[int],
    recorder: PairRepRecorder,
    layer_attr_path,
    random_weights: bool = False,
    random_weights_seed: int = 0,
):
    from boltz.model.models.boltz2 import Boltz2

    original = Boltz2.load_from_checkpoint

    def patched(*args, **kwargs):
        model = original(*args, **kwargs)
        if random_weights:
            model = _randomize_weights(model, seed=random_weights_seed)
        found_path = attach_recorder(
            model, checkpoint_layers, recorder, layer_attr_path=layer_attr_path
        )
        print(
            f"[cli_bootstrap] Recorder attached at: {found_path} "
            f"(random_weights={random_weights}, storage_dtype={recorder.storage_dtype})"
        )
        return model

    Boltz2.load_from_checkpoint = patched
    return Boltz2, original


def _restore_checkpoint_loader(boltz2_cls, original):
    boltz2_cls.load_from_checkpoint = original


def _patch_prediction_dataset(recorder: PairRepRecorder):
    mod = importlib.import_module("boltz.data.module.inferencev2")
    ds_cls = getattr(mod, "PredictionDataset")

    original = ds_cls.__getitem__

    def patched(self, idx, _original=original):
        recorder.start_new_structure()
        item = _original(self, idx)
        record = item.get("record") if isinstance(item, dict) else None
        structure_id = getattr(record, "id", None) if record is not None else None
        STRUCTURE_ORDER.append(structure_id or f"__unknown_idx_{idx}")
        return item

    ds_cls.__getitem__ = patched
    return ds_cls, original


def _restore_prediction_dataset(ds_cls, original):
    ds_cls.__getitem__ = original


def _invoke_cli(args: list[str]):
    from boltz.main import cli
    from click.testing import CliRunner

    runner = CliRunner()
    return runner.invoke(cli, args, catch_exceptions=False)


def run_boltz_predict_cli(
    yaml_dir: Path,
    out_dir: Path,
    checkpoint_path: str,
    recycling_steps: int,
    sampling_steps: int = DEFAULT_SAMPLING_STEPS,
    seed: int | None = None,
    cache: str | None = None,
    use_msa_server: bool = False,
    devices: int = 1,
):
    base_args = [
        "predict",
        str(yaml_dir),
        "--out_dir",
        str(out_dir),
        "--checkpoint",
        str(checkpoint_path),
        "--recycling_steps",
        str(recycling_steps),
        "--diffusion_samples",
        "1",
        "--sampling_steps",
        str(sampling_steps),
        "--devices",
        str(devices),
        "--output_format",
        "pdb",
        "--override",
    ]
    if seed is not None:
        base_args += ["--seed", str(seed)]
    if cache:
        base_args += ["--cache", str(cache)]
    if use_msa_server:
        base_args.append("--use_msa_server")

    for workers_flag in ("--num_workers", "--num-workers"):
        args = [*base_args, workers_flag, "0"]
        result = _invoke_cli(args)
        if result.exit_code == 0:
            print(f"[cli_bootstrap] boltz predict stdout (exit 0):\n{result.output}")
            return
        output_lower = (result.output or "").lower()
        if "no such option" in output_lower and workers_flag == "--num_workers":
            continue
        raise RuntimeError(
            f"`boltz predict` failed (exit {result.exit_code}):\n{result.output}"
        )

    raise RuntimeError(
        "`boltz predict` rejected both --num_workers and --num-workers as unknown options."
    )


def run_instrumented_prediction(
    manifest: dict,
    checkpoint_path: str,
    work_dir: str | Path,
    checkpoint_layers: Sequence[int],
    recycling_steps: int = 3,
    sampling_steps: int = DEFAULT_SAMPLING_STEPS,
    layer_attr_path: str | None = None,
    msa: str | None = None,
    use_msa_server: bool = False,
    cache: str | None = None,
    devices: int = 1,
    max_retries: int = 3,
    base_seed: int = 42,
    random_weights: bool = False,
    random_weights_seed: int = 0,
    storage_dtype="float16",
):
    """
    Writes YAML inputs for every structure in `manifest`, runs the real
    `boltz predict` CLI (with dataloader workers forced to 0) with our
    recorder + structure-id-logging patches active, and returns
    (recorder, structure_ids_in_fetch_order).

    storage_dtype: precision PairRepRecorder stores captured tensors at
    (accepts a torch.dtype or a string alias like "float16"/"bfloat16"/
    "float32"). Defaults to float16 -- the dominant lever on peak RAM for
    this stage, since the recorder holds every (recycle, layer, structure)
    tensor for the whole manifest simultaneously until the caller flattens
    and releases them.
    """
    if use_msa_server and msa is not None:
        print(
            f"[cli_bootstrap][warning] use_msa_server=True but msa={msa!r} (not None). "
            f"--use_msa_server will have NO EFFECT for these structures."
        )

    STRUCTURE_ORDER.clear()
    recorder = PairRepRecorder(storage_dtype=resolve_storage_dtype(storage_dtype))

    yaml_dir = prepare_yaml_inputs(manifest, Path(work_dir) / "yaml_inputs", msa=msa)
    boltz2_cls, orig_loader = _patch_checkpoint_loader(
        checkpoint_layers,
        recorder,
        layer_attr_path,
        random_weights=random_weights,
        random_weights_seed=random_weights_seed,
    )
    ds_cls, orig_getitem = _patch_prediction_dataset(recorder)
    try:
        last_err = None
        for attempt in range(max_retries):
            seed = base_seed + attempt
            STRUCTURE_ORDER.clear()
            recorder.reset()
            try:
                run_boltz_predict_cli(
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
                is_svd_error = (
                    "LinAlgError" in type(e).__name__ or "svd" in str(e).lower()
                )
                if is_svd_error and attempt < max_retries - 1:
                    print(
                        f"[cli_bootstrap] SVD-related failure on seed={seed} "
                        f"({type(e).__name__}: {e}), retrying with a new seed "
                        f"({attempt + 1}/{max_retries})..."
                    )
                    last_err = e
                    continue
                raise
        if last_err is not None:
            raise last_err
    finally:
        _restore_checkpoint_loader(boltz2_cls, orig_loader)
        _restore_prediction_dataset(ds_cls, orig_getitem)

    if not STRUCTURE_ORDER:
        print(
            "[cli_bootstrap][warning] STRUCTURE_ORDER is still empty -- paste back the full stdout."
        )
    elif set(STRUCTURE_ORDER) != set(manifest.keys()):
        print(
            f"[cli_bootstrap][warning] Recovered structure ids ({len(STRUCTURE_ORDER)}) don't match "
            f"the input manifest ({len(manifest)}) -- got: {STRUCTURE_ORDER}"
        )

    return recorder, list(STRUCTURE_ORDER)
