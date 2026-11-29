#!/usr/bin/env python3
import argparse
import concurrent.futures as cf
import csv
import gzip
import logging
import shutil
import time
from pathlib import Path

import requests

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

RCSB_SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_ASSEMBLY_URL = "https://files.rcsb.org/download/{pdb_id}-assembly1.cif.gz"
RCSB_ENTRY_URL = "https://files.rcsb.org/download/{pdb_id}.cif.gz"

CUTOFF_DATE = "2023-06-01"
VAL_WINDOW_END = "2024-01-01"
MIN_RESIDUES_USER = 50
MAX_RESIDUES_TRAIN = 5000
MAX_RESIDUES_CANDIDATE = 1024
CANDIDATE_MAX_RESOLUTION = 4.5
MIN_RESOLVED_RESIDUES = 4
PAGE_SIZE = 1000
MAX_WORKERS = 24


def build_query(
    released_before: bool,
    cutoff: str,
    min_len: int,
    max_len: int,
    max_res: float | None,
    window_end: str | None,
) -> dict:
    nodes = [
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_accession_info.initial_release_date",
                "operator": "less" if released_before else "greater_or_equal",
                "value": cutoff,
            },
        },
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                "operator": "equals",
                "value": 1,
            },
        },
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_entry_info.polymer_entity_count",
                "operator": "equals",
                "value": 1,
            },
        },
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_assembly_info.polymer_entity_instance_count",
                "operator": "equals",
                "value": 1,
            },
        },
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_entry_info.deposited_polymer_monomer_count",
                "operator": "greater_or_equal",
                "value": min_len,
            },
        },
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_entry_info.deposited_polymer_monomer_count",
                "operator": "less_or_equal",
                "value": max_len,
            },
        },
    ]
    if max_res is not None:
        nodes.append(
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_entry_info.resolution_combined",
                    "operator": "less_or_equal",
                    "value": max_res,
                },
            }
        )
    if window_end is not None:
        nodes.append(
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_accession_info.initial_release_date",
                    "operator": "less_or_equal",
                    "value": window_end,
                },
            }
        )
    return {
        "query": {"type": "group", "logical_operator": "and", "nodes": nodes},
        "return_type": "entry",
        "request_options": {
            "results_content_type": ["experimental"],
            "paginate": {"start": 0, "rows": PAGE_SIZE},
            "results_verbosity": "minimal",
        },
    }


def fetch_ids(
    released_before: bool,
    cutoff: str,
    min_len: int,
    max_len: int,
    max_res: float | None,
    window_end: str | None = None,
) -> list[str]:
    ids, start = [], 0
    while True:
        query = build_query(
            released_before, cutoff, min_len, max_len, max_res, window_end
        )
        query["request_options"]["paginate"] = {"start": start, "rows": PAGE_SIZE}
        resp = requests.post(RCSB_SEARCH_URL, json=query, timeout=60)
        if resp.status_code != 200:
            log.warning("RCSB query failed at offset %d: %s", start, resp.text[:300])
            break
        data = resp.json()
        results = data.get("result_set", [])
        if not results:
            break
        for r in results:
            ids.append(r["identifier"] if isinstance(r, dict) else r)
        start += PAGE_SIZE
        if start >= data.get("total_count", 0):
            break
        time.sleep(0.15)
    log.info(
        "Fetched %d entries (before_cutoff=%s, max_res=%s, max_len=%d)",
        len(ids),
        released_before,
        max_res,
        max_len,
    )
    return ids


def download_one(
    pdb_id: str, outdir: Path, max_retries: int = 3
) -> tuple[str, Path | None]:
    dest = outdir / f"{pdb_id.lower()}.cif"
    if dest.exists():
        log.debug("Skipping %s - already downloaded", pdb_id)
        return pdb_id, dest

    for url_template in (RCSB_ASSEMBLY_URL, RCSB_ENTRY_URL):
        url = url_template.format(pdb_id=pdb_id.lower())
        for attempt in range(max_retries):
            try:
                resp = requests.get(url, timeout=30)
                if resp.status_code == 200:
                    gz = dest.with_suffix(".cif.gz")
                    gz.write_bytes(resp.content)
                    with gzip.open(gz, "rb") as f_in, open(dest, "wb") as f_out:
                        shutil.copyfileobj(f_in, f_out)
                    gz.unlink()
                    return pdb_id, dest
                elif resp.status_code == 404:
                    break
            except requests.RequestException as e:
                log.debug("Retry %d for %s: %s", attempt, pdb_id, e)
                time.sleep(1)
    log.warning("Failed to download %s", pdb_id)
    return pdb_id, None


def download_concurrent(
    pdb_ids: list[str], outdir: Path, max_workers: int = MAX_WORKERS
) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    already = {p.stem for p in outdir.glob("*.cif")}
    to_fetch = [pid for pid in pdb_ids if pid.lower() not in already]
    log.info(
        "%d/%d already present on disk - fetching remaining %d",
        len(already & {p.lower() for p in pdb_ids}),
        len(pdb_ids),
        len(to_fetch),
    )

    paths = [outdir / f"{pid.lower()}.cif" for pid in pdb_ids if pid.lower() in already]
    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(download_one, pid, outdir): pid for pid in to_fetch}
        for fut in cf.as_completed(futures):
            _, result = fut.result()
            if result is not None:
                paths.append(result)
    log.info(
        "Total available: %d/%d structures in %s", len(paths), len(pdb_ids), outdir
    )
    return paths


def passes_strict_monomer_qc(
    cif_path: Path, min_resolved: int = MIN_RESOLVED_RESIDUES
) -> tuple[bool, str]:
    """
    Returns (passed, reason). A structure passes only if it contains
    EXACTLY one distinct protein chain, with >= min_resolved resolved
    residues, not composed entirely of unknown residues. Structures with
    more than one chain are disregarded outright - no chain is picked.
    """
    from Bio.PDB.MMCIFParser import MMCIFParser
    from Bio.PDB.Polypeptide import is_aa

    try:
        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure(cif_path.stem, str(cif_path))
        model = next(iter(structure))

        protein_chains = []
        for chain in model:
            residues = [res for res in chain if is_aa(res, standard=False)]
            if residues:
                protein_chains.append((chain, residues))

        if len(protein_chains) != 1:
            return False, f"multi_chain ({len(protein_chains)} protein chains)"

        _, residues = protein_chains[0]
        if len(residues) < min_resolved:
            return False, f"too_few_resolved_residues ({len(residues)})"

        non_unk = [r for r in residues if r.get_resname() not in ("UNK", "X")]
        if not non_unk:
            return False, "all_unknown_residues"

        return True, "ok"
    except Exception as e:
        return False, f"parse_error ({e})"


def apply_qc_and_sort(
    cif_paths: list[Path], base_outdir: Path, max_workers: int = MAX_WORKERS
) -> tuple[list[Path], list[tuple[Path, str]]]:
    disregarded_dir = base_outdir.parent / "disregarded" / base_outdir.name
    disregarded_dir.mkdir(parents=True, exist_ok=True)

    kept, disregarded = [], []
    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(passes_strict_monomer_qc, p): p for p in cif_paths}
        for fut in cf.as_completed(futures):
            path = futures[fut]
            passed, reason = fut.result()
            if passed:
                kept.append(path)
            else:
                target = disregarded_dir / path.name
                if not target.exists():
                    shutil.move(str(path), str(target))
                disregarded.append((target, reason))
    log.info(
        "Kept %d, disregarded %d (moved to %s)",
        len(kept),
        len(disregarded),
        disregarded_dir,
    )
    return kept, disregarded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, default=Path("./boltz2_data"))
    ap.add_argument("--cutoff", default=CUTOFF_DATE)
    ap.add_argument("--min-len", type=int, default=MIN_RESIDUES_USER)
    ap.add_argument("--use-boltz2-val-window", action="store_true")
    ap.add_argument("--max-workers", type=int, default=MAX_WORKERS)
    args = ap.parse_args()

    outdir = args.outdir
    (outdir / "ids").mkdir(parents=True, exist_ok=True)
    window_end = VAL_WINDOW_END if args.use_boltz2_val_window else None

    log.info("=== Fetching pre-cutoff (training pool) IDs ===")
    pre_ids = fetch_ids(
        True, args.cutoff, args.min_len, MAX_RESIDUES_TRAIN, max_res=None
    )

    log.info("=== Fetching post-cutoff (candidate pool) IDs ===")
    post_ids = fetch_ids(
        False,
        args.cutoff,
        args.min_len,
        MAX_RESIDUES_CANDIDATE,
        max_res=CANDIDATE_MAX_RESOLUTION,
        window_end=window_end,
    )

    (outdir / "ids" / "pre_cutoff_ids.csv").write_text("\n".join(pre_ids))
    (outdir / "ids" / "post_cutoff_ids.csv").write_text("\n".join(post_ids))

    log.info("=== Downloading pre-cutoff structures ===")
    pre_paths = download_concurrent(
        pre_ids, outdir / "structures" / "pre_cutoff", args.max_workers
    )

    log.info("=== Downloading post-cutoff structures ===")
    post_paths = download_concurrent(
        post_ids, outdir / "structures" / "post_cutoff", args.max_workers
    )

    log.info("=== Applying strict single-chain QC (pre-cutoff) ===")
    pre_kept, pre_disregarded = apply_qc_and_sort(
        pre_paths, outdir / "structures" / "pre_cutoff", args.max_workers
    )

    log.info("=== Applying strict single-chain QC (post-cutoff) ===")
    post_kept, post_disregarded = apply_qc_and_sort(
        post_paths, outdir / "structures" / "post_cutoff", args.max_workers
    )

    with open(outdir / "manifest.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pdb_id", "pool", "status", "reason"])
        for p in pre_kept:
            writer.writerow([p.stem, "pre_cutoff", "kept", "ok"])
        for p, reason in pre_disregarded:
            writer.writerow([p.stem, "pre_cutoff", "disregarded", reason])
        for p in post_kept:
            writer.writerow([p.stem, "post_cutoff", "kept", "ok"])
        for p, reason in post_disregarded:
            writer.writerow([p.stem, "post_cutoff", "disregarded", reason])

    log.info(
        "Done. Pre-cutoff kept: %d, disregarded: %d. Post-cutoff kept: %d, disregarded: %d. "
        "Manifest: %s",
        len(pre_kept),
        len(pre_disregarded),
        len(post_kept),
        len(post_disregarded),
        outdir / "manifest.csv",
    )


if __name__ == "__main__":
    main()
