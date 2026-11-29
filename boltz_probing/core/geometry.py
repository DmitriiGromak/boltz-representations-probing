from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from boltz_probing.core.geometry_chem import atom_class_code, compute_chem_contact_modes  # noqa: F401
from boltz_probing.core.geometry_orient import (  # noqa: F401
    _angle_rad,
    _dihedral_rad,
    compute_frame_angles,
    compute_sidechain_angles,
    gamma_atom_name,
    residue_anchor_points,
)

_ROSETTA_INITIALIZED = [False]

ALL_GEOMETRY_FIELDS = (
    "contact_map",
    "clash_map",
    "distance_map",
    "secondary_structure",
    "burial",
    "min_atom_distance",
    "atom_contact_count",
    "min_atom_contact",
    "radius_of_gyration",
    "frame_angles",
    "sidechain_angles",
    "chem_class_present",
    "chem_contact_pairs",
    "chem_contact_modes",
)


# Geometry cache signatures hash the source of these functions.
# fmt: off
def contact_map_from_ca(ca_coords: torch.Tensor, threshold: float = 8.0) -> torch.Tensor:
    """ca_coords: (L, 3) -> (L, L) binary contact map (Ca-Ca distance < threshold)."""
    dist = distance_map_from_ca(ca_coords)
    contacts = (dist < threshold).float()
    contacts.fill_diagonal_(0.0)
    return contacts


def distance_map_from_ca(ca_coords: torch.Tensor, cap: float | None = None) -> torch.Tensor:
    """
    ca_coords: (L, 3) -> (L, L) continuous Ca-Ca Euclidean distance map.
    UNCAPPED by default (cap=None) -- pass cap=<value> explicitly to clip,
    matching the old (pre-this-revision) hardcoded 40A behavior if needed
    elsewhere.
    """
    diff = ca_coords.unsqueeze(1) - ca_coords.unsqueeze(0)
    dist = diff.norm(dim=-1)
    return dist.clamp(max=cap) if cap is not None else dist


def compute_all_atom_pair_metrics(
    atom_coords: np.ndarray, atom_res_idx: np.ndarray, n_res: int, contact_threshold: float = 4.0,
):
    """
    atom_coords: (N, 3) all-atom coordinates (native_structures.StructureAtoms.atom_coords).
    atom_res_idx: (N,) which residue (0..n_res-1) each atom belongs to.

    Returns (min_dist_map, contact_count_map), both (n_res, n_res):
      min_dist_map[i,j]      = min distance between any atom of residue i
                                and any atom of residue j (i != j).
      contact_count_map[i,j] = number of atom PAIRS (a in i, b in j) with
                                distance(a,b) < contact_threshold.
    Both are symmetric; diagonal (i==j) is left at 0 (not meaningful here,
    same convention as contact_map/distance_map).

    Computes the full (N,N) all-atom distance matrix ONCE via scipy's
    cdist, then derives both maps from it per residue-pair submatrix --
    O(N^2) total work either way (same order as a single cdist call), no
    redundant distance computation between the two outputs.
    """
    atom_dist = cdist(atom_coords, atom_coords)
    n_res = int(n_res)
    res_atom_indices = [np.flatnonzero(atom_res_idx == r) for r in range(n_res)]
    contact_mask = atom_dist < contact_threshold

    min_dist_map = np.zeros((n_res, n_res), dtype=np.float32)
    contact_count_map = np.zeros((n_res, n_res), dtype=np.int32)

    for i in range(n_res):
        idx_i = res_atom_indices[i]
        if len(idx_i) == 0:
            continue
        for j in range(i + 1, n_res):
            idx_j = res_atom_indices[j]
            if len(idx_j) == 0:
                continue
            sub_idx = np.ix_(idx_i, idx_j)
            m = float(atom_dist[sub_idx].min())
            c = int(contact_mask[sub_idx].sum())
            min_dist_map[i, j] = min_dist_map[j, i] = m
            contact_count_map[i, j] = contact_count_map[j, i] = c

    return min_dist_map, contact_count_map


def min_atom_contact_map(min_dist_map: np.ndarray, threshold: float = 4.0) -> np.ndarray:
    """Binary all-atom contact map derived from min_dist_map: 1 if < threshold, off-diagonal."""
    contacts = (min_dist_map < threshold).astype(np.float32)
    np.fill_diagonal(contacts, 0.0)
    return contacts
# fmt: on


def _ensure_rosetta_initialized():
    if _ROSETTA_INITIALIZED[0]:
        return
    try:
        import pyrosetta
    except ImportError as e:
        raise ImportError(
            "clash_map_from_fa_rep() requires PyRosetta. Install it (e.g. "
            '`pip install pyrosetta-installer && python -c "import pyrosetta_installer; '
            'pyrosetta_installer.install_pyrosetta()"`) -- see https://www.pyrosetta.org '
            "for academic/non-commercial licensing and installation instructions."
        ) from e
    pyrosetta.init(
        "-mute all -ignore_unrecognized_res true -ignore_zero_occupancy false "
        "-in:file:silent_struct_type binary"
    )
    _ROSETTA_INITIALIZED[0] = True


# fmt: off
def _clean_residues_for_rosetta(pdb_or_cif_path: str):
    from Bio.PDB import MMCIFParser, PDBParser
    from Bio.PDB.Polypeptide import is_aa

    path = str(pdb_or_cif_path)
    parser = MMCIFParser(QUIET=True) if path.lower().endswith(".cif") else PDBParser(QUIET=True)
    structure = parser.get_structure("x", path)
    model0 = next(structure.get_models())

    chains = [c for c in model0.get_chains() if any(is_aa(r, standard=True) for r in c)]
    if len(chains) != 1:
        raise ValueError(f"{path}: expected exactly 1 polypeptide chain (monomer-only split), "
                          f"found {len(chains)}")
    chain = chains[0]
    residues = [r for r in chain if is_aa(r, standard=True) and "CA" in r]
    if len(residues) < 2:
        raise ValueError(f"{path}: fewer than 2 resolved residues with CA atoms")
    return structure, residues
# fmt: on


def _write_clean_pdb_for_rosetta(pdb_or_cif_path: str, out_path: str) -> None:
    from Bio.PDB import PDBIO, Select

    structure, keep_residues = _clean_residues_for_rosetta(pdb_or_cif_path)
    keep_ids = {id(r) for r in keep_residues}

    chain = keep_residues[0].get_parent()
    chain.id = "A"

    class _OnlyKept(Select):
        def accept_residue(self, residue):
            return id(residue) in keep_ids

        def accept_atom(self, atom):
            return not atom.is_disordered() or atom.get_altloc() in ("A", " ")

    io = PDBIO()
    io.set_structure(structure)
    io.save(out_path, select=_OnlyKept())


def _load_rosetta_pose(pdb_or_cif_path: str):
    import tempfile

    import pyrosetta

    path = str(pdb_or_cif_path)
    with tempfile.NamedTemporaryFile(suffix=".pdb", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        _write_clean_pdb_for_rosetta(path, tmp_path)
        return pyrosetta.pose_from_file(tmp_path)
    except Exception as e:
        raise RuntimeError(
            f"Failed to build/score a cleaned Rosetta pose from '{path}' "
            f"(cleaned temp file: {tmp_path}): {type(e).__name__}: {e}"
        ) from e


# fmt: off
def clash_map_from_fa_rep(pdb_path: str, n_res: int, exclude_bonded_sep: int = 1) -> np.ndarray:
    _ensure_rosetta_initialized()
    import pyrosetta
    from pyrosetta.rosetta.core.scoring import ScoreType

    pose = _load_rosetta_pose(pdb_path)
    scorefxn = pyrosetta.create_score_function("ref2015")
    scorefxn(pose)

    energy_graph = pose.energies().energy_graph()
    clash_map = np.zeros((n_res, n_res), dtype=np.float32)

    n_use = min(pose.total_residue(), n_res)
    if pose.total_residue() != n_res:
        print(f"[clash_map_from_fa_rep] cleaned pose has {pose.total_residue()} residues, expected "
              f"n_res={n_res} -- only filling the overlapping [1,{n_use}] range for {pdb_path}.")

    for i in range(1, n_use + 1):
        for j in range(i + 1, n_use + 1):
            if abs(i - j) <= exclude_bonded_sep:
                continue
            edge = energy_graph.find_energy_edge(i, j)
            if edge is None:
                continue
            emap = edge.fill_energy_map()
            fa_rep = float(emap[ScoreType.fa_rep])
            clash_map[i - 1, j - 1] = fa_rep
            clash_map[j - 1, i - 1] = fa_rep

    return clash_map
# fmt: on


def _dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return np.degrees(np.arctan2(y, x))


def compute_phi_psi(n_coords: np.ndarray, ca_coords: np.ndarray, c_coords: np.ndarray):
    L = len(ca_coords)
    phi = np.full(L, np.nan)
    psi = np.full(L, np.nan)
    for i in range(1, L):
        phi[i] = _dihedral(c_coords[i - 1], n_coords[i], ca_coords[i], c_coords[i])
    for i in range(L - 1):
        psi[i] = _dihedral(n_coords[i], ca_coords[i], c_coords[i], n_coords[i + 1])
    return phi, psi


def secondary_structure_from_dihedrals(phi: np.ndarray, psi: np.ndarray) -> np.ndarray:
    L = len(phi)
    ss = np.full(L, 2, dtype=int)
    for i in range(L):
        p, ps = phi[i], psi[i]
        if np.isnan(p) or np.isnan(ps):
            continue
        if -100 <= p <= -30 and -67 <= ps <= 15:
            ss[i] = 0
        elif (-150 <= p <= -45) and (ps >= 90 or ps <= -150):
            ss[i] = 1
    return ss


# fmt: off
def contact_number_burial(ca_coords: torch.Tensor, radius: float = 10.0, min_seq_sep: int = 2) -> np.ndarray:
    coords = ca_coords.numpy() if isinstance(ca_coords, torch.Tensor) else ca_coords
    L = len(coords)
    tree = cKDTree(coords)
    neighbor_lists = tree.query_ball_tree(tree, r=radius)
    burial = np.zeros(L, dtype=np.float32)
    for i, nbrs in enumerate(neighbor_lists):
        burial[i] = sum(1 for j in nbrs if j != i and abs(j - i) >= min_seq_sep)
    return burial


def radius_of_gyration(ca_coords) -> float:
    """RMS distance of every Ca atom from the chain's centroid -- a
    scalar per-structure compactness summary. NOT a probing target; used
    only to balance hold-out sample selection across splits (see
    build_balanced_holdout.py, which combines this with length and
    secondary-structure composition)."""
    coords = ca_coords.numpy() if isinstance(ca_coords, torch.Tensor) else np.asarray(ca_coords)
    centroid = coords.mean(axis=0)
    return float(np.sqrt(np.sum((coords - centroid) ** 2, axis=1).mean()))
# fmt: on


class GeometricTargets:
    """Container bundling all geometric ground-truth features for one structure."""

    __slots__ = (
        "contact_map",
        "clash_map",
        "distance_map",
        "secondary_structure",
        "burial",
        "sequence",
        "min_atom_distance",
        "atom_contact_count",
        "min_atom_contact",
        "radius_of_gyration",
        "frame_angles",
        "sidechain_angles",
        "chem_class_present",
        "chem_contact_pairs",
        "chem_contact_modes",
    )

    def __init__(
        self,
        contact_map,
        clash_map,
        distance_map,
        secondary_structure,
        burial,
        sequence=None,
        min_atom_distance=None,
        atom_contact_count=None,
        min_atom_contact=None,
        radius_of_gyration=None,
        frame_angles=None,
        sidechain_angles=None,
        chem_class_present=None,
        chem_contact_pairs=None,
        chem_contact_modes=None,
    ):
        self.contact_map = contact_map
        self.clash_map = clash_map
        self.distance_map = distance_map
        self.secondary_structure = secondary_structure
        self.burial = burial
        self.sequence = sequence
        self.min_atom_distance = min_atom_distance
        self.atom_contact_count = atom_contact_count
        self.min_atom_contact = min_atom_contact
        self.radius_of_gyration = radius_of_gyration
        self.frame_angles = frame_angles
        self.sidechain_angles = sidechain_angles
        self.chem_class_present = chem_class_present
        self.chem_contact_pairs = chem_contact_pairs
        self.chem_contact_modes = chem_contact_modes


def compute_geometric_targets(
    ca_coords: torch.Tensor,
    n_coords: np.ndarray,
    c_coords: np.ndarray,
    pdb_path: str,
    n_res: int,
    contact_threshold: float = 8.0,
    fa_rep_exclude_bonded_sep: int = 1,
    sequence: str | None = None,
    atom_coords: np.ndarray | None = None,
    atom_res_idx: np.ndarray | None = None,
    atom_contact_threshold: float = 4.0,
    only_fields: "set[str] | None" = None,
    atom_names=None,
    res_names=None,
) -> GeometricTargets:
    """
    Computes ground-truth targets for one structure. `only_fields`
    (subset of ALL_GEOMETRY_FIELDS) restricts computation to just those
    fields -- everything else stays None on the returned GeometricTargets
    -- used by geometry_cache.py to avoid recomputing fields whose cached
    value is still valid (in particular, avoiding an expensive Rosetta
    fa_rep rescoring when only unrelated fields changed, e.g. when
    backfilling radius_of_gyration alone into an existing cache).

    atom_coords/atom_res_idx (native_structures.StructureAtoms' all-atom
    arrays) are REQUIRED if any of min_atom_distance/atom_contact_count/
    min_atom_contact are in `only_fields` (or if only_fields is None,
    i.e. "compute everything").
    """
    fields = set(only_fields) if only_fields is not None else set(ALL_GEOMETRY_FIELDS)
    chem_class_present = chem_contact_pairs = chem_contact_modes = None
    frame_angles = sidechain_angles = None

    contact_map = clash_map = distance_map = ss = burial = None
    min_atom_distance = atom_contact_count = min_atom_contact = None
    rg = None

    if "distance_map" in fields:
        distance_map = distance_map_from_ca(ca_coords)
    if "contact_map" in fields:
        contact_map = contact_map_from_ca(ca_coords, contact_threshold)
    if "clash_map" in fields:
        clash_map = torch.from_numpy(
            clash_map_from_fa_rep(
                pdb_path, n_res, exclude_bonded_sep=fa_rep_exclude_bonded_sep
            )
        ).float()
    if "secondary_structure" in fields:
        phi, psi = compute_phi_psi(n_coords, ca_coords.numpy(), c_coords)
        ss = secondary_structure_from_dihedrals(phi, psi)
    if "burial" in fields:
        burial = contact_number_burial(ca_coords)
    if "radius_of_gyration" in fields:
        rg = radius_of_gyration(ca_coords)
    if fields & {"min_atom_distance", "atom_contact_count", "min_atom_contact"}:
        if atom_coords is None or atom_res_idx is None:
            raise ValueError(
                "min_atom_distance/atom_contact_count/min_atom_contact require atom_coords and "
                "atom_res_idx (native_structures.StructureAtoms' all-atom arrays)."
            )
        min_atom_distance, atom_contact_count = compute_all_atom_pair_metrics(
            atom_coords,
            atom_res_idx,
            n_res,
            contact_threshold=atom_contact_threshold,
        )
        min_atom_contact = min_atom_contact_map(
            min_atom_distance, threshold=atom_contact_threshold
        )

    if fields & {"frame_angles", "sidechain_angles"}:
        if atom_names is None or res_names is None:
            raise ValueError(
                "frame_angles/sidechain_angles require atom_names and res_names "
                "(native_structures.StructureAtoms.atom_names / res_names)."
            )
        anchors = residue_anchor_points(
            n_coords,
            ca_coords.numpy() if hasattr(ca_coords, "numpy") else ca_coords,
            atom_coords,
            atom_res_idx,
            atom_names,
            res_names,
        )
        if "frame_angles" in fields:
            frame_angles = compute_frame_angles(anchors)
        if "sidechain_angles" in fields:
            sidechain_angles = compute_sidechain_angles(anchors)

    if fields & {"chem_class_present", "chem_contact_pairs", "chem_contact_modes"}:
        if (
            atom_names is None
            or res_names is None
            or atom_coords is None
            or atom_res_idx is None
        ):
            raise ValueError(
                "chem_* fields require atom_coords, atom_res_idx, atom_names and res_names."
            )
        chem_class_present, chem_contact_pairs, chem_contact_modes = (
            compute_chem_contact_modes(
                atom_coords,
                atom_res_idx,
                atom_names,
                res_names,
                n_res,
                atom_contact_threshold,
            )
        )

    return GeometricTargets(
        contact_map,
        clash_map,
        distance_map,
        ss,
        burial,
        sequence=sequence,
        min_atom_distance=min_atom_distance,
        atom_contact_count=atom_contact_count,
        min_atom_contact=min_atom_contact,
        radius_of_gyration=rg,
        frame_angles=frame_angles,
        sidechain_angles=sidechain_angles,
        chem_class_present=chem_class_present,
        chem_contact_pairs=chem_contact_pairs,
        chem_contact_modes=chem_contact_modes,
    )
