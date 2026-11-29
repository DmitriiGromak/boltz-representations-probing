#!/usr/bin/env python
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import difflib
import multiprocessing as mp
import tempfile
import time
import traceback
import zlib
from pathlib import Path

from Bio.PDB import MMCIFIO, PDBIO, MMCIFParser, PDBParser, Select
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB.Residue import DisorderedResidue, Residue
from Bio.PDB.Structure import Structure
from Bio.SeqUtils import seq1

_MP_CONTEXT = mp.get_context("spawn")
SPLITS = (
    "similar_both",
    "seq_novel_but_struct_hit",
    "seq_similar_struct_novel",
    "novel_both",
)
LOG_FIELDS = [
    "split",
    "sid",
    "status",
    "length",
    "start_score",
    "best_score",
    "all_scores",
    "seconds",
    "note",
    "error",
]


class _CleanSelect(Select):
    def __init__(self, keep_h: bool = True):
        self.keep_h = keep_h

    def accept_residue(self, residue):
        return is_aa(residue, standard=True)

    def accept_atom(self, atom):
        if not self.keep_h and (atom.element or "").strip().upper() in ("H", "D"):
            return False
        return True


def _protein_residues(structure) -> list:
    """Residues of the single polypeptide chain, filtered exactly like parse_native_structure."""
    model0 = next(structure.get_models())
    chains = [c for c in model0.get_chains() if any(is_aa(r, standard=True) for r in c)]
    if len(chains) != 1:
        raise ValueError(f"expected exactly 1 polypeptide chain, found {len(chains)}")
    residues = [r for r in chains[0] if is_aa(r, standard=True) and "CA" in r]
    if len(residues) < 2:
        raise ValueError("fewer than 2 resolved residues with CA atoms")
    return residues


def _flatten_residue(res, new_id: int) -> Residue:
    """One concrete residue: selected child of a DisorderedResidue, selected atom of each DisorderedAtom."""
    base = res.disordered_get() if isinstance(res, DisorderedResidue) else res
    new = Residue((" ", new_id, " "), base.get_resname(), " ")
    for atom in base:
        a = atom.disordered_get() if atom.is_disordered() else atom
        new.add(
            Atom(
                a.get_name(),
                a.coord.copy(),
                a.get_bfactor(),
                1.0,
                " ",
                a.get_fullname(),
                a.get_serial_number(),
                element=a.element,
            )
        )
    return new


def _make_structure(residues: list, sid: str) -> Structure:
    chain = Chain("A")
    for i, r in enumerate(residues, start=1):
        c = r.copy()
        c.detach_parent()
        c.id = (" ", i, " ")
        chain.add(c)
    model = Model(0)
    model.add(chain)
    st = Structure(sid)
    st.add(model)
    return st


def _flat_residues(structure) -> list:
    return [
        _flatten_residue(r, i)
        for i, r in enumerate(_protein_residues(structure), start=1)
    ]


def _seq_of(residues: list) -> str:
    return "".join(seq1(r.get_resname()) for r in residues)


def _sequence(structure) -> str:
    return _seq_of(_protein_residues(structure))


def _first_diffs(a: str, b: str, k: int = 8) -> str:
    ops = [
        (t, i1 + 1, a[i1:i2], b[j1:j2])
        for t, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, a, b, autojunk=False
        ).get_opcodes()
        if t != "equal"
    ]
    return f"len {len(a)}->{len(b)}; edits (type, pos, in, out): {ops[:k]}"


def _pose_sequence(pose) -> str:
    """One-letter sequence of a pose, skipping virtual residues (e.g. the constraint root added by FastRelax)."""
    return "".join(
        pose.residue(i).name1()
        for i in range(1, pose.total_residue() + 1)
        if not pose.residue(i).is_virtual_residue()
    )


def _relax_one(job: dict) -> dict:
    split, sid, src, dst = job["split"], job["sid"], job["src"], job["dst"]
    t0 = time.time()
    try:
        import pyrosetta
        from pyrosetta import pose_from_pdb
        from pyrosetta.rosetta.protocols.relax import FastRelax

        seed = zlib.crc32(f"{split}/{sid}".encode()) % (2**31 - 1) + job["seed"]
        opts = [
            "-mute all",
            "-ex1",
            "-ex2aro",
            "-use_input_sc",
            "-ignore_zero_occupancy false",
            f"-run:constant_seed -run:jran {seed}",
        ]
        if job["constrain"]:
            opts.append(
                "-relax:constrain_relax_to_start_coords -relax:ramp_constraints false"
            )
        pyrosetta.init(" ".join(opts), silent=True)

        flat = _flat_residues(MMCIFParser(QUIET=True).get_structure(sid, src))
        L = len(flat)
        in_seq = _seq_of(flat)

        complete_idx = [i for i, r in enumerate(flat) if "N" in r and "C" in r]
        held = [i for i in range(L) if i not in set(complete_idx)]
        if len(complete_idx) < 2:
            raise ValueError("fewer than 2 residues with complete backbone")
        core = [flat[i] for i in complete_idx]
        core_seq = _seq_of(core)
        note = (
            (
                f"held at crystal coords: {len(held)} residue(s) "
                f"{[f'{i + 1}:{flat[i].get_resname()}' for i in held[:10]]}"
            )
            if held
            else ""
        )

        with tempfile.TemporaryDirectory() as tmp:
            clean_pdb = os.path.join(tmp, "clean.pdb")
            io = PDBIO()
            io.set_structure(_make_structure(core, sid))
            io.save(clean_pdb, _CleanSelect(keep_h=True))

            start_pose = pose_from_pdb(clean_pdb)
            start_seq = _pose_sequence(start_pose)
            if start_seq != core_seq:
                raise ValueError(
                    f"Rosetta LOAD changed sequence: {_first_diffs(core_seq, start_seq)}"
                )

            scorefxn = pyrosetta.create_score_function("ref2015")
            start_score = scorefxn(start_pose)

            best_pose, best_score, scores = None, float("inf"), []
            for _ in range(job["n_relax"]):
                pose = start_pose.clone()
                fr = FastRelax(scorefxn, job["repeats"])
                if job["constrain"]:
                    fr.constrain_relax_to_start_coords(True)
                    fr.ramp_down_constraints(False)
                fr.apply(pose)
                s = scorefxn(pose)
                scores.append(s)
                if s < best_score:
                    best_pose, best_score = pose, s

            pose_seq = _pose_sequence(best_pose)
            if pose_seq != start_seq:
                raise ValueError(
                    f"RELAX changed sequence: {_first_diffs(start_seq, pose_seq)}"
                )

            out_pdb = os.path.join(tmp, "relaxed.pdb")
            best_pose.dump_pdb(out_pdb)
            relaxed_core = _protein_residues(
                PDBParser(QUIET=True).get_structure(sid, out_pdb)
            )
            out_seq = _seq_of(relaxed_core)
            if out_seq != pose_seq:
                raise ValueError(
                    f"DUMP/REPARSE changed sequence: {_first_diffs(pose_seq, out_seq)}"
                )

            rc = [r.copy() for r in relaxed_core]
            for r in rc:
                r.detach_parent()
            held_set = set(held)
            for k, i in enumerate(complete_idx):
                if (i + 1) in held_set and "OXT" in rc[
                    k
                ]:  # Rosetta-added terminal atom at an artificial cut
                    rc[k].detach_child("OXT")
            relaxed_by_idx = dict(zip(complete_idx, rc))
            merged = [relaxed_by_idx.get(i, flat[i]) for i in range(L)]

            final = _make_structure(merged, sid)
            if _sequence(final) != in_seq:
                raise ValueError(
                    f"ASSEMBLY changed sequence: {_first_diffs(in_seq, _sequence(final))}"
                )

            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            cif = MMCIFIO()
            cif.set_structure(final)
            tmp_dst = dst + ".tmp"
            cif.save(tmp_dst, _CleanSelect(keep_h=job["keep_h"]))
            os.replace(tmp_dst, dst)

        return dict(
            split=split,
            sid=sid,
            status="ok",
            length=L,
            start_score=start_score,
            best_score=best_score,
            all_scores=";".join(f"{s:.2f}" for s in scores),
            seconds=round(time.time() - t0, 1),
            note=note,
            error="",
        )
    except Exception as e:
        return dict(
            split=split,
            sid=sid,
            status="failed",
            length="",
            start_score="",
            best_score="",
            all_scores="",
            seconds=round(time.time() - t0, 1),
            note="",
            error=f"{type(e).__name__}: {e} | {traceback.format_exc(limit=2)!r}",
        )


def _verify_one(job: dict) -> dict:
    try:
        a = _sequence(MMCIFParser(QUIET=True).get_structure("a", job["src"]))
        b = _sequence(MMCIFParser(QUIET=True).get_structure("b", job["dst"]))
        return dict(
            split=job["split"],
            sid=job["sid"],
            ok=(a == b),
            len_in=len(a),
            len_out=len(b),
        )
    except Exception as e:
        return dict(
            split=job["split"],
            sid=job["sid"],
            ok=False,
            len_in=-1,
            len_out=-1,
            error=f"{type(e).__name__}: {e}",
        )


def collect_jobs(
    data_dir: Path, out_dir: Path, args, only_missing: bool = True
) -> list[dict]:
    jobs = []
    for split in SPLITS:
        for src in sorted((data_dir / split).glob("*.cif")):
            dst = out_dir / split / src.name
            if only_missing and dst.exists() and not args.no_resume:
                continue
            jobs.append(
                dict(
                    split=split,
                    sid=src.stem,
                    src=str(src),
                    dst=str(dst),
                    n_relax=args.n_relax,
                    repeats=args.repeats,
                    constrain=not args.no_constrain,
                    keep_h=args.keep_hydrogens,
                    seed=args.seed,
                )
            )
    return jobs[: args.limit] if args.limit else jobs


def make_relaxed_exp(exp_dir: Path, data_relaxed: Path) -> Path:
    new_exp = exp_dir.parent / f"{exp_dir.name}_relaxed"
    new_exp.mkdir(exist_ok=True)
    for name, target in (("data", data_relaxed), ("sampling", exp_dir / "sampling")):
        link = new_exp / name
        if not link.exists() and target.exists():
            link.symlink_to(target.resolve(), target_is_directory=True)
    (new_exp / "results").mkdir(exist_ok=True)
    return new_exp


def run_verify(data_dir: Path, out_dir: Path, args):
    jobs = [
        j
        for j in collect_jobs(data_dir, out_dir, args, only_missing=False)
        if Path(j["dst"]).exists()
    ]
    n_workers = max(1, min(args.n_workers, len(jobs))) if jobs else 1
    bad = []
    with _MP_CONTEXT.Pool(processes=n_workers) as pool:
        for r in pool.imap_unordered(_verify_one, jobs, chunksize=4):
            if not r["ok"]:
                bad.append(r)
    print(
        f"[verify] checked {len(jobs)} relaxed file(s) with {n_workers} worker(s); mismatches/errors: {len(bad)}"
    )
    for r in bad[:20]:
        print("   ", r)
    if bad:
        print(
            "[verify] Delete the listed outputs from data_relaxed/ and rerun to redo them."
        )


def _open_log(log_path: Path):
    if log_path.exists():
        with open(log_path, newline="") as f:
            header = next(csv.reader(f), [])
        if header != LOG_FIELDS:
            log_path.rename(log_path.with_name("relax_log_old.csv"))
    new_file = not log_path.exists()
    f = open(log_path, "a", newline="")
    w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
    if new_file:
        w.writeheader()
    return f, w


def main():
    ap = argparse.ArgumentParser(
        description="Relax this experiment's data/ structures (multiprocess)."
    )
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--data-dir", default=None, help="Default: {exp-dir}/data")
    ap.add_argument("--out-dir", default=None, help="Default: {exp-dir}/data_relaxed")
    ap.add_argument(
        "--n-workers", type=int, required=True, help="Number of CPU processes."
    )
    ap.add_argument("--n-relax", type=int, default=3)
    ap.add_argument(
        "--repeats", type=int, default=5, help="FastRelax repeats per trajectory."
    )
    ap.add_argument("--no-constrain", action="store_true")
    ap.add_argument("--keep-hydrogens", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--no-resume",
        action="store_true",
        help="Redo everything, even finished structures.",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Do not relax; check relaxed vs original sequence for existing outputs.",
    )
    ap.add_argument(
        "--make-relaxed-exp",
        action="store_true",
        help="Create {exp-dir}_relaxed/ with data -> data_relaxed and sampling -> original sampling.",
    )
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir)
    data_dir = Path(args.data_dir) if args.data_dir else exp_dir / "data"
    out_dir = Path(args.out_dir) if args.out_dir else exp_dir / "data_relaxed"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        run_verify(data_dir, out_dir, args)
        return

    jobs = collect_jobs(data_dir, out_dir, args)
    n_workers = max(1, min(args.n_workers, len(jobs))) if jobs else 1
    print(
        f"[relax] {len(jobs)} structure(s) to relax from {data_dir} -> {out_dir} | "
        f"{n_workers} worker(s), n_relax={args.n_relax}, constrain={not args.no_constrain}"
    )

    if jobs:
        log_path = out_dir / "relax_log.csv"
        f, w = _open_log(log_path)
        n_ok = n_fail = 0
        with f, _MP_CONTEXT.Pool(processes=n_workers, maxtasksperchild=1) as pool:
            for i, res in enumerate(
                pool.imap_unordered(_relax_one, jobs, chunksize=1), 1
            ):
                w.writerow(res)
                f.flush()
                if res["status"] == "ok":
                    n_ok += 1
                    print(
                        f"[{i}/{len(jobs)}] {res['split']}/{res['sid']} L={res['length']} "
                        f"{res['start_score']:.1f} -> {res['best_score']:.1f} ({res['seconds']}s) {res['note']}"
                    )
                else:
                    n_fail += 1
                    print(
                        f"[{i}/{len(jobs)}] {res['split']}/{res['sid']} FAILED: {res['error'][:300]}"
                    )
        print(f"[done] ok={n_ok} failed={n_fail}. Log: {log_path}")

    for split in SPLITS:
        n_in = len(list((data_dir / split).glob("*.cif")))
        n_out = len(list((out_dir / split).glob("*.cif")))
        print(f"[check] {split}: {n_out}/{n_in} relaxed")

    if args.make_relaxed_exp:
        new_exp = make_relaxed_exp(exp_dir, out_dir)
        print(
            f"[relax] Relaxed experiment dir ready: {new_exp}\n"
            f"        next: python -m boltz_probing.experiments.compute_geometry --exp-dir {new_exp} --n-workers {args.n_workers}"
        )


if __name__ == "__main__":
    main()
