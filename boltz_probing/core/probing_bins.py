from __future__ import annotations

import numpy as np
import torch

DEFAULT_SEQSEP_EDGES = (7, 12, 24)

# Residue-level targets that can be split by sequence-separation bin (--residue-contact-bins).
BINNED_RESIDUE_TARGETS = ("atom_contact_count",)


def pair_valid_mask(L: int) -> torch.Tensor:
    ii, jj = torch.meshgrid(torch.arange(L), torch.arange(L), indexing="ij")
    return ii != jj


def seqsep_bin_map(L: int, edges=DEFAULT_SEQSEP_EDGES) -> torch.Tensor:
    ii, jj = torch.meshgrid(torch.arange(L), torch.arange(L), indexing="ij")
    sep = (ii - jj).abs()
    bins = torch.zeros((L, L), dtype=torch.long)
    for k, edge in enumerate(edges):
        bins[sep >= edge] = k + 1
    return bins


def seqsep_bin_labels(edges=DEFAULT_SEQSEP_EDGES) -> list[str]:
    labels = [f"0-{edges[0]}"]
    for a, b in zip(edges[:-1], edges[1:]):
        labels.append(f"{a}-{b}")
    labels.append(f"{edges[-1]}+")
    return labels


def flatten_pair_features(z: torch.Tensor, valid_mask: torch.Tensor) -> np.ndarray:
    idx = valid_mask.nonzero(as_tuple=True)
    return z[idx[0], idx[1]].numpy()


def flatten_pair_targets(target: torch.Tensor, valid_mask: torch.Tensor) -> np.ndarray:
    idx = valid_mask.nonzero(as_tuple=True)
    return target[idx[0], idx[1]].numpy()


def flatten_pairs(z: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor):
    return flatten_pair_features(z, valid_mask), flatten_pair_targets(
        target, valid_mask
    )


def pooled_token_representation(z: torch.Tensor, mode: str = "row_mean") -> np.ndarray:
    L = z.shape[0]
    idx = torch.arange(L)
    diag = z[idx, idx]
    if mode == "diagonal":
        return diag.numpy()
    if mode == "row_mean":
        row_sum = z.sum(dim=1)
        pooled = (row_sum - diag) / max(L - 1, 1)
        return pooled.numpy()
    raise ValueError(f"Unknown pooling mode: {mode}")


def all_bin_labels(seqsep_edges=DEFAULT_SEQSEP_EDGES) -> list[str]:
    return ["all"] + seqsep_bin_labels(seqsep_edges)


def resolve_only_bins(only_bins, seqsep_edges=DEFAULT_SEQSEP_EDGES):
    """None -> every bin. Otherwise validate against {"all"} + seqsep labels."""
    if not only_bins:
        return None
    valid = all_bin_labels(seqsep_edges)
    bad = [b for b in only_bins if b not in valid]
    if bad:
        raise ValueError(
            f"Unknown bin(s) {bad}; valid bins for edges {tuple(seqsep_edges)}: {valid}"
        )
    return list(dict.fromkeys(only_bins))


def bin_selected(label: str, only_bins) -> bool:
    return only_bins is None or label in only_bins


def residue_contact_key(label: str) -> str:
    """Key in the combined data dict holding the per-residue contact count for a bin."""
    return (
        "y_residue_contact_count"
        if label == "all"
        else f"y_residue_contact_count__{label}"
    )


def expand_residue_targets(
    targets, metrics, only_bins, contact_bins: bool, seqsep_edges=DEFAULT_SEQSEP_EDGES
):
    """
    targets: [(name, y_key, kind, filter)] -> [(name, y_key, kind, filter, bin_label)].
      * contact_bins and name in BINNED_RESIDUE_TARGETS: one entry per selected bin in
        {"all"} + seqsep labels (y_key = residue_contact_key(bin), rows get seqsep_bin=<bin>).
      * otherwise the target is unbinned: bin_label "n/a" (as before), and it runs only when
        only_bins is None or contains "all".
    """
    out = []
    for name, y_key, kind, filt in targets:
        if metrics is not None and name not in metrics:
            continue
        if contact_bins and name in BINNED_RESIDUE_TARGETS:
            out += [
                (name, residue_contact_key(b), kind, filt, b)
                for b in all_bin_labels(seqsep_edges)
                if bin_selected(b, only_bins)
            ]
        elif bin_selected("all", only_bins):
            out.append((name, y_key, kind, filt, "n/a"))
    return out


def expected_bins_for(
    metric: str,
    is_residue: bool,
    only_bins,
    contact_bins: bool,
    seqsep_edges=DEFAULT_SEQSEP_EDGES,
) -> list[str]:
    """Bin labels a run with these options should produce rows / cached models for."""
    if is_residue and not (contact_bins and metric in BINNED_RESIDUE_TARGETS):
        return ["n/a"] if bin_selected("all", only_bins) else []
    return [b for b in all_bin_labels(seqsep_edges) if bin_selected(b, only_bins)]


def _seqsep_bin_index(L: int, seqsep_edges) -> np.ndarray:
    idx = np.arange(L)
    return np.digitize(np.abs(idx[:, None] - idx[None, :]), np.asarray(seqsep_edges))


def residue_counts_by_bin_from_matrix(
    count_matrix: np.ndarray, seqsep_edges=DEFAULT_SEQSEP_EDGES
) -> dict:
    """
    (L, L) pairwise COUNT matrix (e.g. targets.atom_contact_count) -> {"all": (L,), "<label>": (L,), ...}:
    row-sums restricted to partners whose |i-j| lies in the bin. Diagonal zeroed, NaN ignored, so "all"
    equals combine's existing y_residue_contact_count and the bins sum to it exactly.
    """
    mat = np.array(count_matrix, dtype=np.float64, copy=True)
    np.fill_diagonal(mat, 0.0)
    mat = np.nan_to_num(mat, nan=0.0)
    bins = _seqsep_bin_index(mat.shape[0], seqsep_edges)
    out = {"all": mat.sum(axis=1).astype(np.float32)}
    for b, label in enumerate(seqsep_bin_labels(seqsep_edges)):
        out[label] = np.where(bins == b, mat, 0.0).sum(axis=1).astype(np.float32)
    return out


def residue_contact_counts_by_bin(
    dist_map: np.ndarray,
    seqsep_edges=DEFAULT_SEQSEP_EDGES,
    distance: float = 4.0,
    require_positive: bool = True,
) -> dict:
    """
    (L, L) residue-residue distance map (min heavy-atom or CA-CA) -> same layout, but each entry counts
    CONTACTING RESIDUES j (dist < distance) per residue i, by |i-j| bin. require_positive drops exact
    zeros (compute_all_atom_pair_metrics leaves 0 for atom-less residues).
    """
    d = np.asarray(dist_map)
    contact = d < distance
    if require_positive:
        contact &= d > 0
    np.fill_diagonal(contact, False)
    bins = _seqsep_bin_index(d.shape[0], seqsep_edges)
    out = {"all": contact.sum(axis=1).astype(np.float32)}
    for b, label in enumerate(seqsep_bin_labels(seqsep_edges)):
        out[label] = (contact & (bins == b)).sum(axis=1).astype(np.float32)
    return out
