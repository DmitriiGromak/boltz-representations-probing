from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np


def load_holdout_partition(partition_dir: str, split: str) -> dict:
    path = Path(partition_dir) / f"{split}_holdout.json"
    logging.debug(f"[probing] loading holdout partition: {path}")
    with open(path) as f:
        obj = json.load(f)
    return dict(
        train_pool_ids=set(obj["train_pool_ids"]), held_out_ids=set(obj["held_out_ids"])
    )


def _row_membership_mask(
    groups: np.ndarray, structure_ids: list[str], id_set: set
) -> np.ndarray:
    mask = np.zeros(len(groups), dtype=bool)
    for g in np.unique(groups):
        if g < len(structure_ids) and structure_ids[g] in id_set:
            mask[groups == g] = True
    return mask


def _train_test_idx_from_partition(
    groups: np.ndarray, structure_ids: list[str], partition: dict
):
    tr_mask = _row_membership_mask(groups, structure_ids, partition["train_pool_ids"])
    te_mask = _row_membership_mask(groups, structure_ids, partition["held_out_ids"])
    return np.flatnonzero(tr_mask), np.flatnonzero(te_mask)


def _prepare_target_rows(
    y_sl,
    Xb,
    gb,
    y_other_sl=None,
    Xo=None,
    go=None,
    extra_mask=None,
    extra_mask_other=None,
):
    valid = ~np.isnan(y_sl)
    if extra_mask is not None:
        valid = valid & extra_mask
    Xb_v, gb_v, y_v = Xb[valid], gb[valid], y_sl[valid]
    if y_other_sl is None:
        return Xb_v, gb_v, y_v, None, None, None
    valid_o = ~np.isnan(y_other_sl)
    if extra_mask_other is not None:
        valid_o = valid_o & extra_mask_other
    Xo_v = Xo[valid_o] if Xo is not None else None
    go_v = go[valid_o] if go is not None else None
    yo_v = y_other_sl[valid_o]
    return Xb_v, gb_v, y_v, Xo_v, go_v, yo_v


def _prepare_target_rows_flat(y, extra_mask=None):
    valid = ~np.isnan(np.asarray(y, dtype=np.float64))
    if extra_mask is not None:
        valid = valid & extra_mask
    return valid


def build_mixture_data(
    data_by_split: dict[str, dict],
    train_pool_ids_by_split: dict[str, set],
    quota_per_split: int,
    seed: int,
    mixture_name: str = "mixture",
) -> dict:
    splits = sorted(data_by_split)
    any_data = data_by_split[splits[0]]
    recycle, layer = int(any_data["recycle"]), int(any_data["layer"])

    logging.info(
        f"[probing] build_mixture_data START: splits={splits}, quota_per_split={quota_per_split}, "
        f"r{recycle}/l{layer}"
    )

    rng = np.random.default_rng(seed)
    chosen_by_split = {}
    for split in splits:
        pool = sorted(train_pool_ids_by_split[split])
        if len(pool) < quota_per_split:
            raise ValueError(
                f"[mixture] split {split!r} train-pool has only {len(pool)} structure(s), "
                f"fewer than quota_per_split={quota_per_split}."
            )
        idx = rng.choice(len(pool), quota_per_split, replace=False)
        chosen_by_split[split] = {pool[i] for i in idx}
        logging.debug(
            f"[probing] mixture: chose {len(chosen_by_split[split])} structure(s) from "
            f"{split}'s train-pool ({len(pool)} available)"
        )

    # Include the origin split so predicted-coordinate lookups can locate the source file.
    new_structure_ids = []
    old_to_new_group = {}
    for split in splits:
        data = data_by_split[split]
        for old_g, sid in enumerate(data["structure_ids"]):
            if sid in chosen_by_split[split]:
                old_to_new_group[(split, old_g)] = len(new_structure_ids)
                new_structure_ids.append(f"{split}::{sid}")

    def _remap_groups(old_groups: np.ndarray, split: str) -> np.ndarray:
        out = np.full(len(old_groups), -1, dtype=np.int64)
        for old_g in np.unique(old_groups):
            new_g = old_to_new_group.get((split, int(old_g)))
            if new_g is not None:
                out[old_groups == old_g] = new_g
        return out

    pair_keys = [
        "X_pair",
        "y_contact",
        "y_clash",
        "y_distance",
        "y_min_atom_distance",
        "y_min_atom_contact",
        "seqsep_bin",
        "pair_i",
        "pair_j",
        "pair_aa_i",
        "pair_aa_j",
    ]
    residue_keys = [
        "X_residue",
        "y_secondary_structure",
        "y_burial",
        "y_residue_contact_count",
        "residue_aa",
    ]
    residue_keys += sorted(
        k for k in any_data if k.startswith("y_residue_contact_count__")
    )

    pieces_pair = {k: [] for k in pair_keys}
    pieces_pair["groups_pair"] = []
    pieces_residue = {k: [] for k in residue_keys}
    pieces_residue["groups_residue"] = []

    for split in splits:
        data = data_by_split[split]
        pair_mask = _row_membership_mask(
            data["groups_pair"], data["structure_ids"], chosen_by_split[split]
        )
        res_mask = _row_membership_mask(
            data["groups_residue"], data["structure_ids"], chosen_by_split[split]
        )

        for k in pair_keys:
            pieces_pair[k].append(data[k][pair_mask])
        pieces_pair["groups_pair"].append(
            _remap_groups(data["groups_pair"][pair_mask], split)
        )

        for k in residue_keys:
            pieces_residue[k].append(data[k][res_mask])
        pieces_residue["groups_residue"].append(
            _remap_groups(data["groups_residue"][res_mask], split)
        )

    combined = dict(
        split=mixture_name,
        recycle=recycle,
        layer=layer,
        structure_ids=new_structure_ids,
        **{k: np.concatenate(v, axis=0) for k, v in pieces_pair.items()},
        **{k: np.concatenate(v, axis=0) for k, v in pieces_residue.items()},
    )
    logging.info(
        f"[probing] build_mixture_data DONE: {len(new_structure_ids)} structure(s) total, "
        f"{len(combined['y_contact'])} pair row(s), {len(combined['y_burial'])} residue row(s)"
    )
    return combined
