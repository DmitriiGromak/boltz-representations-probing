from __future__ import annotations

import csv as _csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1


@dataclass
class StructureAtoms:
    """Native coordinates ordered by residue and by atom.

    The three backbone arrays have shape (residues, 3). The all-atom
    coordinate rows align with the element symbols, PDB atom names,
    and zero-based residue indices.
    """

    structure_id: str
    sequence: str
    ca_coords: torch.Tensor
    n_coords: np.ndarray
    c_coords: np.ndarray
    atom_coords: np.ndarray
    atom_elements: object
    atom_res_idx: np.ndarray
    length: int
    atom_names: object = None
    res_names: object = None


_cif_parser = MMCIFParser(QUIET=True)

SUBDIRS = ("post_cutoff", "pre_cutoff")

CATEGORY_SPLITS = [
    "similar_both",
    "seq_novel_but_struct_hit",
    "novel_both",
]


def resolve_pdb_path(pdb_id: str, structures_dir: str) -> str:
    """
    Checks {structures_dir}/post_cutoff/{pdb_id}.cif and
    {structures_dir}/pre_cutoff/{pdb_id}.cif (in that order), with a couple
    of case-variant fallbacks in case a file was saved with different casing.
    """
    base = Path(structures_dir)
    candidates = []
    for subdir in SUBDIRS:
        for variant in (pdb_id, pdb_id.lower(), pdb_id.upper()):
            candidates.append(base / subdir / f"{variant}.cif")

    for c in candidates:
        if c.exists():
            return str(c)

    raise FileNotFoundError(
        f"Could not locate {pdb_id}.cif under {base / 'post_cutoff'} or {base / 'pre_cutoff'}. "
        f"Tried: {[str(c) for c in candidates]}."
    )


def parse_native_structure(
    pdb_path: str, structure_id: str | None = None
) -> StructureAtoms:
    """Read backbone and all-atom coordinates from a single-chain CIF.

    Require one polypeptide chain and at least two standard residues
    with resolved Cα atoms.
    """
    structure = _cif_parser.get_structure(structure_id or pdb_path, pdb_path)
    model0 = next(structure.get_models())

    chains = [c for c in model0.get_chains() if any(is_aa(r, standard=True) for r in c)]
    if len(chains) != 1:
        raise ValueError(
            f"{pdb_path}: expected exactly 1 polypeptide chain (monomer-only split), found {len(chains)}"
        )
    chain = chains[0]
    residues = [r for r in chain if is_aa(r, standard=True) and "CA" in r]
    if len(residues) < 2:
        raise ValueError(f"{pdb_path}: fewer than 2 resolved residues with CA atoms")

    ca, n, c, seq_chars = [], [], [], []
    atom_coords, atom_elements, atom_res_idx = [], [], []
    atom_names, res_names = [], []

    for i, res in enumerate(residues):
        res_names.append(res.get_resname())
        ca.append(res["CA"].coord)
        # NaN marks missing backbone atoms so dihedral calculations skip them.
        n.append(
            res["N"].coord
            if "N" in res
            else np.array([np.nan, np.nan, np.nan], dtype=np.float32)
        )
        c.append(
            res["C"].coord
            if "C" in res
            else np.array([np.nan, np.nan, np.nan], dtype=np.float32)
        )
        try:
            seq_chars.append(seq1(res.get_resname()))
        except Exception:
            seq_chars.append("X")
        for atom in res:
            elem = (atom.element or "C").strip().capitalize()
            atom_coords.append(atom.coord)
            atom_elements.append(elem)
            atom_names.append(atom.get_id())
            atom_res_idx.append(i)

    return StructureAtoms(
        structure_id=structure_id or pdb_path,
        sequence="".join(seq_chars),
        ca_coords=torch.tensor(np.asarray(ca, dtype=np.float32)),
        n_coords=np.asarray(n, dtype=np.float32),
        c_coords=np.asarray(c, dtype=np.float32),
        atom_coords=np.asarray(atom_coords, dtype=np.float32),
        atom_elements=atom_elements,
        atom_res_idx=np.asarray(atom_res_idx, dtype=np.int64),
        length=len(residues),
        atom_names=atom_names,
        res_names=res_names,
    )


def load_novelty_report(csv_path: str) -> list[dict]:
    with open(csv_path, newline="") as f:
        return list(_csv.DictReader(f))


def build_manifests_from_report(
    csv_path: str,
    structures_dir: str,
    skip_missing: bool = True,
    max_structures: int | None = None,
    sample_seed: int = 42,
) -> dict:
    """Group report entries into selected novelty splits and resolve their CIF paths.

    The report's category column supplies the split. By default, entries
    with missing CIFs are skipped and reported.
    """
    rows = load_novelty_report(csv_path)
    manifests = {name: {} for name in CATEGORY_SPLITS}
    missing = set()
    unexpected_categories = set()

    for row in rows:
        pdb_id = row["pdb_id"]
        category = row.get("category", "").strip()
        if category not in manifests:
            unexpected_categories.add(category or "<empty>")
            continue

        try:
            path = resolve_pdb_path(pdb_id, structures_dir)
        except FileNotFoundError:
            missing.add(pdb_id)
            if not skip_missing:
                raise
            continue

        manifests[category][pdb_id] = path

    if unexpected_categories:
        print(
            f"[build_manifests_from_report] Skipped rows with unrecognized category values not in "
            f"{CATEGORY_SPLITS}: {sorted(unexpected_categories)}"
        )
    if missing:
        print(
            f"[build_manifests_from_report] Skipped {len(missing)} pdb_ids with no .cif found "
            f"under {structures_dir}/{{post_cutoff,pre_cutoff}} (first 10: {sorted(missing)[:10]})"
        )

    if max_structures is not None:
        rng = random.Random(sample_seed)
        for name, manifest in manifests.items():
            if len(manifest) > max_structures:
                sampled_ids = rng.sample(list(manifest.keys()), max_structures)
                manifests[name] = {pdb_id: manifest[pdb_id] for pdb_id in sampled_ids}

    for name, manifest in manifests.items():
        print(f"[build_manifests_from_report] {name}: {len(manifest)} structures")

    return manifests


def build_manifests_from_exp_dir(exp_dir, data_dir="data") -> dict:
    """Discover structure CIFs in the configured experiment splits."""
    exp_dir = Path(exp_dir)
    manifests = {}
    for split in CATEGORY_SPLITS:
        split_dir = exp_dir / Path(data_dir) / split
        files = sorted(split_dir.glob("*.cif")) if split_dir.exists() else []
        manifests[split] = {p.stem: str(p) for p in files}
        print(
            f"[build_manifests_from_exp_dir] {split}: {len(manifests[split])} structures "
            f"found under {split_dir}"
        )
    return manifests
