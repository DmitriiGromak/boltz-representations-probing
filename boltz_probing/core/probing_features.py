from __future__ import annotations

import logging

import numpy as np

from boltz_probing.core.probing_options import keep_analysis

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ALPHABET)}
AA_UNKNOWN_IDX = len(AA_ALPHABET)
N_AA_CLASSES = len(AA_ALPHABET) + 1


def onehot_aa_pair_features(aa_i_idx: np.ndarray, aa_j_idx: np.ndarray) -> np.ndarray:
    def _onehot(idx):
        idx = np.clip(np.asarray(idx, dtype=np.int64), 0, N_AA_CLASSES - 1)
        oh = np.zeros((len(idx), N_AA_CLASSES), dtype=np.float32)
        oh[np.arange(len(idx)), idx] = 1.0
        return oh

    return np.concatenate([_onehot(aa_i_idx), _onehot(aa_j_idx)], axis=1)


def onehot_aa_single_features(aa_idx: np.ndarray) -> np.ndarray:
    idx = np.clip(np.asarray(aa_idx, dtype=np.int64), 0, N_AA_CLASSES - 1)
    oh = np.zeros((len(idx), N_AA_CLASSES), dtype=np.float32)
    oh[np.arange(len(idx)), idx] = 1.0
    return oh


class _LazyPairFeatures:
    def __init__(self, idx: np.ndarray):
        self.idx = np.asarray(idx)

    def __len__(self):
        return len(self.idx)

    def _resolve_key(self, key):
        key = np.asarray(key)
        if key.dtype == bool:
            key = np.flatnonzero(key)
        return self.idx[key]


class LazySeqPositionOnly(_LazyPairFeatures):
    def __init__(
        self,
        pair_aa_i: np.ndarray,
        pair_aa_j: np.ndarray,
        idx: np.ndarray | None = None,
    ):
        self.pair_aa_i = pair_aa_i
        self.pair_aa_j = pair_aa_j
        super().__init__(np.arange(len(pair_aa_i)) if idx is None else idx)
        self.dtype = np.float32

    @property
    def shape(self):
        return (len(self.idx), 2 * N_AA_CLASSES)

    def __getitem__(self, key):
        return LazySeqPositionOnly(
            self.pair_aa_i, self.pair_aa_j, self._resolve_key(key)
        )

    def toarray(self) -> np.ndarray:
        return onehot_aa_pair_features(
            self.pair_aa_i[self.idx], self.pair_aa_j[self.idx]
        )


class LazySingleConcat(_LazyPairFeatures):
    def __init__(
        self,
        X_residue_single: np.ndarray,
        groups_pair: np.ndarray,
        pair_i: np.ndarray,
        pair_j: np.ndarray,
        residue_offset_by_group: np.ndarray,
        idx: np.ndarray | None = None,
    ):
        self.X_residue_single = X_residue_single
        self.groups_pair = groups_pair
        self.pair_i = pair_i
        self.pair_j = pair_j
        self.residue_offset_by_group = residue_offset_by_group
        super().__init__(np.arange(len(groups_pair)) if idx is None else idx)
        self.dtype = X_residue_single.dtype

    @property
    def shape(self):
        return (len(self.idx), 2 * self.X_residue_single.shape[1])

    def __getitem__(self, key):
        return LazySingleConcat(
            self.X_residue_single,
            self.groups_pair,
            self.pair_i,
            self.pair_j,
            self.residue_offset_by_group,
            self._resolve_key(key),
        )

    def toarray(self) -> np.ndarray:
        idx = self.idx
        g = self.groups_pair[idx]
        offs = self.residue_offset_by_group[g]
        if (offs < 0).any():
            raise ValueError(
                "LazySingleConcat.toarray() received row(s) whose structure has no single-rep "
                "coverage (offset == -1) -- this should have been filtered out by "
                "build_baseline_features(); this is a bug, not an expected runtime condition."
            )
        gi = offs + self.pair_i[idx]
        gj = offs + self.pair_j[idx]
        return np.concatenate(
            [self.X_residue_single[gi], self.X_residue_single[gj]], axis=1
        )


def _to_dense(X) -> np.ndarray:
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def build_baseline_features(data: dict, apply_filter: bool = True) -> dict:
    feats = {"aligned": data["X_pair"]}
    if "pair_aa_i" in data and "pair_aa_j" in data and len(data["pair_aa_i"]):
        feats["seq_position_only"] = LazySeqPositionOnly(
            data["pair_aa_i"], data["pair_aa_j"]
        )
    if "X_residue_single" in data and "residue_offset_by_group" in data:
        offsets = data["residue_offset_by_group"]
        gp = data["groups_pair"]
        valid_group = offsets[gp] >= 0
        idx0 = np.flatnonzero(valid_group)
        n_excluded = len(gp) - len(idx0)
        if n_excluded:
            logging.info(
                f"[probing] single_concat: excluding {n_excluded}/{len(gp)} pair row(s) "
                f"whose structure has no captured single representation for this checkpoint."
            )
        if len(idx0) > 0:
            feats["single_concat"] = LazySingleConcat(
                data["X_residue_single"],
                gp,
                data["pair_i"],
                data["pair_j"],
                offsets,
                idx=idx0,
            )
    if apply_filter:
        feats = {k: v for k, v in feats.items() if keep_analysis(k)}
    return feats


def build_residue_baseline_features(data: dict, apply_filter: bool = True) -> dict:
    feats = {"aligned": data["X_residue"]}
    if "residue_aa" in data and len(data["residue_aa"]):
        feats["seq_position_only"] = onehot_aa_single_features(data["residue_aa"])
    if "X_residue_single" in data:
        feats["single_repr"] = data["X_residue_single"]
    if apply_filter:
        feats = {k: v for k, v in feats.items() if keep_analysis(k)}
    return feats
