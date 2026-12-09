"""
Script for running Chainsaw

Created by: Jude Wells 2023-04-19

User can provide any of the following as an input to get predictions:
    - a single uniprot id (alphafold model will be downloaded and parsed)
    - a list of uniprot ids (alphafold model will be downloaded and parsed)
    - a list of pdb ids (alphafold model will be downloaded and parsed)
    - a path to a directory with PDBs or MMCIF files
"""

import argparse
import csv
import datetime
import hashlib
import logging
import multiprocessing as mp
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import List, Optional

import Bio.PDB
import numpy as np
import torch

from src import constants, featurisers
from src.domain_assignment.util import convert_domain_dict_strings
from src.factories import pairwise_predictor
from src.models.results import PredictionResult
from src.prediction_result_file import PredictionResultsFile
from src.utils import common as common_utils
from src.utils.pymol_3d_visuals import generate_pymol_image

LOG = logging.getLogger(__name__)
OUTPUT_COLNAMES = ['chain_id', 'sequence_md5', 'nres', 'ndom', 'chopping', 'uncertainty']
ACCEPTED_STRUCTURE_FILE_SUFFIXES = ['.pdb', '.cif']


def get_memory_metrics_mb():
    metrics = {}
    try:
        with open('/proc/self/status') as handle:
            for line in handle:
                key = line.split(':', 1)[0]
                field = {
                    'VmRSS': 'rss_mb',
                    'VmSize': 'vms_mb',
                    'VmHWM': 'peak_rss_mb',
                    'VmPeak': 'peak_vms_mb',
                }.get(key)
                if field:
                    metrics[field] = int(line.split()[1]) / 1024
    except OSError:
        pass

    if 'rss_mb' not in metrics or 'peak_rss_mb' not in metrics:
        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        maxrss_mb = maxrss / (1024 * 1024) if sys.platform == 'darwin' else maxrss / 1024
        metrics.setdefault('rss_mb', maxrss_mb)
        metrics.setdefault('peak_rss_mb', maxrss_mb)
    return metrics


def log_model_memory(program, file_index, file_name, nres, runtime, device, status='complete'):
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    memory = get_memory_metrics_mb()
    memory_fields = (
        f"rss_mb={memory['rss_mb']:.1f}\t"
        f"peak_rss_mb={memory['peak_rss_mb']:.1f}\t"
    )
    for field in ('vms_mb', 'peak_vms_mb'):
        if field in memory:
            memory_fields += f"{field}={memory[field]:.1f}\t"
    LOG.info(
        "TED_MEMORY\t"
        f"timestamp={timestamp}\t"
        f"program={program}\t"
        f"status={status}\t"
        f"file_index={file_index}\t"
        f"file_name={file_name}\t"
        f"nres={nres}\t"
        f"{memory_fields}"
        f"runtime_s={runtime:.3f}\t"
        f"device={device}"
        + (
            f"\tcuda_allocated_mb={torch.cuda.memory_allocated(device) / (1024 * 1024):.1f}"
            f"\tcuda_reserved_mb={torch.cuda.memory_reserved(device) / (1024 * 1024):.1f}"
            f"\tcuda_peak_allocated_mb={torch.cuda.max_memory_allocated(device) / (1024 * 1024):.1f}"
            f"\tcuda_peak_reserved_mb={torch.cuda.max_memory_reserved(device) / (1024 * 1024):.1f}"
            if device.type == 'cuda' else ''
        )
    )


def setup_logging():
    loglevel = os.environ.get('LOGLEVEL', 'INFO').upper()
    logging.basicConfig(
        level=loglevel,
        stream=sys.stderr,
        format='%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%m/%d/%Y %I:%M:%S %p',
    )


def get_model_structure_sequence(structure_model: Bio.PDB.Structure, chain='A') -> str:
    """Returns the sequence of a given PDB or MMCIF structure."""
    residues = [c for c in structure_model[chain].child_list]
    _3to1 = Bio.PDB.Polypeptide.protein_letters_3to1_extended
    return ''.join([_3to1.get(r.get_resname(), 'X') for r in residues])


def get_structure_length(pdb_path: str) -> int:
    return featurisers.fast_structure_length(pdb_path, chain='A')


def get_null_prediction(pdb_path: str, pdbchain='A') -> PredictionResult:
    model_structure = featurisers.get_model_structure(pdb_path)
    sequence = featurisers.get_model_structure_sequence(model_structure, chain=pdbchain)
    return PredictionResult(
        pdb_path=pdb_path,
        sequence_md5=hashlib.md5(sequence.encode('utf-8')).hexdigest(),
        nres=len(sequence),
        ndom=0,
        chopping=None,
        uncertainty=0.0,
    )


def get_input_method(args):
    number_of_input_methods = sum([
        args.uniprot_id is not None,
        args.uniprot_id_list_file is not None,
        args.structure_directory is not None,
        args.structure_file is not None,
        args.pdb_id_list_file is not None,
        args.pdb_id is not None,
    ])
    if number_of_input_methods != 1:
        raise ValueError('Exactly one input method must be provided')
    if args.uniprot_id is not None:
        return 'uniprot_id'
    elif args.uniprot_id_list_file is not None:
        return 'uniprot_id_list_file'
    elif args.structure_directory is not None:
        return 'structure_directory'
    elif args.structure_file is not None:
        return 'structure_file'
    else:
        raise ValueError('No input method provided')


def _pin_host_threads_for_gpu(model) -> None:
    """Use one ATen thread on the host process feeding CUDA to avoid thread contention on large nodes."""
    device = getattr(model, "device", None)
    if device is not None and device.type == "cuda":
        torch.set_num_threads(1)


def load_model(*,
               model_dir: str,
               remove_disordered_domain_threshold: float = 0.35,
               min_ss_components: int = 2,
               min_domain_length: int = 30,
               ss_mod: bool = False,
               force_cpu: bool = False,
               load_weights: bool = True):
    config = common_utils.load_json(os.path.join(model_dir, "config.json"))
    config["learner"]["remove_disordered_domain_threshold"] = remove_disordered_domain_threshold
    config["learner"]["post_process_domains"] = True
    config["learner"]["min_ss_components"] = min_ss_components
    config["learner"]["min_domain_length"] = min_domain_length
    learner = pairwise_predictor(config["learner"], force_cpu=force_cpu, output_dir=model_dir)
    if ss_mod:
        learner.ss_mod = True
    learner.eval()
    if load_weights:
        learner.load_checkpoints()
    return learner


@dataclass
class PreparedFeatures:
    """CPU-prepared inputs and metadata for one chain (picklable across worker processes)."""

    pdb_path: str
    sequence_md5: str
    nres: int
    x: Optional[np.ndarray]
    elapsed: float
    null_result: Optional[PredictionResult] = None
    missing_ca_error: Optional[str] = None


def prepare_features(
    pdb_path: str,
    *,
    renumber_pdbs: bool = True,
    ss_mod: bool = False,
    pdbchain: str = "A",
    add_recycling: bool = False,
) -> PreparedFeatures:
    """Parse structure, compute inverse distance matrix and STRIDE features."""
    start = time.time()
    seq, dist_matrix = featurisers.load_chain(pdb_path, chain=pdbchain)
    seq_md5 = hashlib.md5(seq.encode('utf-8')).hexdigest()
    x = featurisers.inference_time_create_features(
        pdb_path,
        chain=pdbchain,
        secondary_structure=True,
        renumber_pdbs=renumber_pdbs,
        ss_mod=ss_mod,
        add_recycling=add_recycling,
        dist_matrix=dist_matrix,
    )
    return PreparedFeatures(
        pdb_path=pdb_path,
        sequence_md5=seq_md5,
        nres=len(seq),
        x=x.numpy(),
        elapsed=time.time() - start,
    )


def _make_result(pdb_path: str, sequence_md5: str, nres: int, domain_dict, uncertainty_array) -> PredictionResult:
    """Format domain assignment into a PredictionResult (0-indexed bounds matching TED segment.sh)."""
    names_str, bounds_str = convert_domain_dict_strings(domain_dict[0])
    uncertainty = uncertainty_array[0]

    if names_str == "":
        names = bounds = ()
    else:
        names = names_str.split('|')
        bounds = bounds_str.split('|')

    assert len(names) == len(bounds)

    chopping_segs_by_domain = {}
    for domain_id, chopping in zip(names, bounds):
        chopping_segs_by_domain.setdefault(domain_id, []).append(chopping)

    chopping_str_by_domain = {domid: '_'.join(segs) for domid, segs in chopping_segs_by_domain.items()}
    sorted_domain_chopping_strs = sorted(chopping_str_by_domain.values(), key=lambda s: int(s.split('-')[0]))
    chopping_str = ','.join(sorted_domain_chopping_strs)

    num_domains = len(chopping_str_by_domain)
    if num_domains == 0:
        chopping_str = None

    return PredictionResult(
        pdb_path=pdb_path,
        sequence_md5=sequence_md5,
        nres=nres,
        ndom=num_domains,
        chopping=chopping_str,
        uncertainty=uncertainty,
    )


def predict(model, pdb_path, renumber_pdbs=True, ss_mod=False, pdbchain="A") -> PredictionResult:
    """Make a domain prediction for one structure file."""
    start = time.time()
    prepared = prepare_features(
        pdb_path,
        renumber_pdbs=renumber_pdbs,
        ss_mod=ss_mod,
        pdbchain=pdbchain,
        add_recycling=model.max_recycles > 0,
    )
    _, domain_dict, uncertainty_array = model.predict(torch.from_numpy(prepared.x))
    result = _make_result(pdb_path, prepared.sequence_md5, prepared.nres, domain_dict, uncertainty_array)
    runtime = time.time() - start
    LOG.info(f"Runtime: {round(runtime, 3)}s")
    return result


# --- Multiprocessing worker state & helpers for parallel / batched directory inference ---

_WORKER_MODEL = None


def _init_prep_worker():
    torch.set_num_threads(1)


def _init_decode_worker(model_kwargs: dict):
    torch.set_num_threads(1)
    global _WORKER_MODEL
    _WORKER_MODEL = load_model(**model_kwargs, force_cpu=True, load_weights=False)


def _init_cpu_worker(model_kwargs: dict):
    torch.set_num_threads(1)
    global _WORKER_MODEL
    _WORKER_MODEL = load_model(**model_kwargs, force_cpu=True, load_weights=True)


def _prep_worker(pdb_path: str, renumber_pdbs: bool, ss_mod: bool, add_recycling: bool) -> PreparedFeatures:
    try:
        return prepare_features(
            pdb_path,
            renumber_pdbs=renumber_pdbs,
            ss_mod=ss_mod,
            add_recycling=add_recycling,
        )
    except featurisers.MissingCalphaError as error:
        null_res = get_null_prediction(pdb_path)
        return PreparedFeatures(
            pdb_path=pdb_path,
            sequence_md5=null_res.sequence_md5,
            nres=null_res.nres,
            x=None,
            elapsed=0.0,
            null_result=null_res,
            missing_ca_error=str(error),
        )


def _decode_worker(task) -> tuple[PredictionResult, Optional[str]]:
    pdb_path, sequence_md5, nres, y_np, ss_u8 = task
    ss_mod = getattr(_WORKER_MODEL, "ss_mod", False)
    features = np.zeros((1, 5 if ss_mod else 3, nres, nres), dtype=np.float32)
    features[0, 1:3] = ss_u8
    if ss_mod:
        features[0, 3] = featurisers.make_boundary_matrix(features[0, 1])
        features[0, 4] = featurisers.make_boundary_matrix(features[0, 2])
    dd, unc = _WORKER_MODEL.assign_domains(torch.from_numpy(y_np), torch.from_numpy(features))
    return _make_result(pdb_path, sequence_md5, nres, dd, unc), None


def _cpu_predict_worker(pdb_path: str, ss_mod: bool) -> tuple[PredictionResult, Optional[str]]:
    try:
        return predict(_WORKER_MODEL, pdb_path, ss_mod=ss_mod), None
    except featurisers.MissingCalphaError as error:
        return get_null_prediction(pdb_path), str(error)


def _run_gpu_superbatch(model, valid_items: list[PreparedFeatures], batch: bool) -> list[np.ndarray]:
    """Run network forward pass over a superbatch using exact-length batches when `batch=True`."""
    y_out = [None] * len(valid_items)
    with torch.no_grad():
        if not batch:
            for idx, item in enumerate(valid_items):
                y_pred, _ = model.predict_network(torch.from_numpy(item.x))
                y_out[idx] = y_pred.cpu().numpy()
            return y_out

        by_len: dict[int, list[int]] = {}
        for idx, item in enumerate(valid_items):
            by_len.setdefault(item.nres, []).append(idx)

        for L, idxs in by_len.items():
            bs = 32 if L <= 250 else (16 if L <= 450 else (8 if L <= 700 else (4 if L <= 1100 else 2)))
            for s in range(0, len(idxs), bs):
                sub = idxs[s : s + bs]
                xb = torch.from_numpy(np.concatenate([valid_items[i].x for i in sub], axis=0))
                yb, _ = model.predict_network(xb)
                yb_np = yb.cpu().numpy()
                for j, orig_i in enumerate(sub):
                    y_out[orig_i] = yb_np[j : j + 1]
    return y_out


def _run_directory_parallel(
    model,
    model_kwargs: dict,
    pending_entries: list[tuple[str, int]],
    *,
    workers: int,
    batch: bool,
    superbatch: int,
    ss_mod: bool,
):
    """Pipelined multi-worker directory inference with split prep/decode pools."""
    if model.device.type != 'cuda':
        # CPU-only host: run full prediction in parallel workers (no GPU to feed)
        n_workers = max(1, min(workers, len(pending_entries)))
        ctx = mp.get_context("forkserver") if "forkserver" in mp.get_all_start_methods() else mp.get_context("spawn")
        fn = partial(_cpu_predict_worker, ss_mod=ss_mod)
        paths = [p for p, _ in pending_entries]
        with ctx.Pool(n_workers, initializer=_init_cpu_worker, initargs=(model_kwargs,)) as pool:
            for res, err in pool.imap(fn, paths, chunksize=4):
                yield res, err
        return

    # CUDA host: overlap CPU feature prep (prep_pool), exact-length GPU forward pass, and CPU decode (dec_pool)
    if batch:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    _pin_host_threads_for_gpu(model)

    superbatches: list[list[str]] = []
    i = 0
    while i < len(pending_entries):
        L0 = max(nres for _, nres in pending_entries[i : i + superbatch])
        sb = superbatch if L0 <= 450 else (min(superbatch, 1000) if L0 <= 800 else min(superbatch, 400))
        superbatches.append([p for p, _ in pending_entries[i : i + sb]])
        i += sb

    ctx = mp.get_context("forkserver") if "forkserver" in mp.get_all_start_methods() else mp.get_context("spawn")
    n_prep = max(1, workers // 2)
    n_dec = max(1, workers - n_prep)
    prep_fn = partial(_prep_worker, renumber_pdbs=True, ss_mod=ss_mod, add_recycling=model.max_recycles > 0)

    with (
        ctx.Pool(n_prep, initializer=_init_prep_worker) as prep_pool,
        ctx.Pool(n_dec, initializer=_init_decode_worker, initargs=(model_kwargs,)) as dec_pool,
        ThreadPoolExecutor(max_workers=2) as coord,
    ):
        def prep_sb(sb_paths):
            return list(prep_pool.imap(prep_fn, sb_paths, chunksize=16))

        def dec_sb(dtasks, null_slots):
            decoded = dec_pool.imap(_decode_worker, dtasks, chunksize=16)
            return [next(decoded) if slot is None else slot for slot in null_slots]

        fut_prep = coord.submit(prep_sb, superbatches[0]) if superbatches else None
        fut_dec = None

        for idx in range(len(superbatches)):
            prepped = fut_prep.result()
            fut_prep = coord.submit(prep_sb, superbatches[idx + 1]) if idx + 1 < len(superbatches) else None

            valid_items = [item for item in prepped if item.null_result is None]
            null_slots = [
                (item.null_result, item.missing_ca_error) if item.null_result is not None else None
                for item in prepped
            ]

            y_out = _run_gpu_superbatch(model, valid_items, batch=batch) if valid_items else []
            if model.device.type == 'cuda':
                torch.cuda.synchronize()

            # Extract compact (2, L, L) uint8 helix/strand channels and release full feature arrays immediately
            dec_tasks = [
                (
                    item.pdb_path,
                    item.sequence_md5,
                    item.nres,
                    y_out[k],
                    (item.x[0, 1:3] > 0).astype(np.uint8),
                )
                for k, item in enumerate(valid_items)
            ]
            del prepped, valid_items, y_out

            if fut_dec is not None:
                yield from fut_dec.result()

            fut_dec = coord.submit(dec_sb, dec_tasks, null_slots)

        if fut_dec is not None:
            yield from fut_dec.result()


def write_csv_results(csv_writer, prediction_results: List[PredictionResult]):
    """Render list of PredictionResult results to file pointer."""
    for res in prediction_results:
        row = {
            'chain_id': res.chain_id,
            'sequence_md5': res.sequence_md5,
            'nres': res.nres,
            'ndom': res.ndom,
            'chopping': res.chopping if res.chopping is not None else 'NULL',
            'uncertainty': f'{res.uncertainty:.3g}' if res.uncertainty is not None else 'NULL',
        }
        csv_writer.writerow(row)


def get_csv_writer(file_pointer):
    return csv.DictWriter(file_pointer, fieldnames=OUTPUT_COLNAMES, delimiter='\t')


def main(args):
    outer_save_dir = args.save_dir
    input_method = get_input_method(args)
    model_kwargs = dict(
        model_dir=args.model_dir,
        remove_disordered_domain_threshold=args.remove_disordered_domain_threshold,
        min_ss_components=args.min_ss_components,
        min_domain_length=args.min_domain_length,
        ss_mod=args.ss_mod,
    )
    model = load_model(**model_kwargs)
    _pin_host_threads_for_gpu(model)

    output_path = Path(args.output).absolute()
    prediction_results_file = PredictionResultsFile(
        csv_path=output_path,
        allow_append=args.allow_append,
        allow_skip=args.allow_append,
    )

    skipped_file_count = 0

    if input_method == 'structure_directory':
        structure_dir = args.structure_directory
        filenames = [
            fname for fname in os.listdir(structure_dir)
            if Path(fname).suffix in ACCEPTED_STRUCTURE_FILE_SUFFIXES
        ]

        # Compute lengths cleanly (parallel when workers > 1) and sort
        full_paths = [os.path.join(structure_dir, fname) for fname in filenames]
        if args.workers > 1 and len(full_paths) >= 64:
            with ProcessPoolExecutor(max_workers=min(args.workers, 16)) as ex:
                lengths = list(ex.map(get_structure_length, full_paths, chunksize=64))
        else:
            lengths = [get_structure_length(p) for p in full_paths]

        entries = sorted(
            zip(filenames, full_paths, lengths),
            key=lambda x: x[2],
            reverse=(args.sort_order == 'decreasing'),
        )

        pending_entries: list[tuple[str, int]] = []
        scheduled_ids: set[str] = set()
        for fname, pdb_path, nres in entries:
            chain_id = Path(fname).stem
            if prediction_results_file.has_result_for_chain_id(chain_id):
                LOG.info(f"Skipping file {fname} (result for '{chain_id}' already exists)")
                continue
            if not Path(pdb_path).exists():
                LOG.warning(f"Failed to find model file {pdb_path} (skipping)")
                skipped_file_count += 1
                continue
            if chain_id in scheduled_ids:
                LOG.info(f"Skipping file {fname} (chain ID '{chain_id}' already scheduled)")
                continue
            pending_entries.append((pdb_path, nres))
            scheduled_ids.add(chain_id)

        if (args.workers > 1 or args.batch) and pending_entries:
            t0 = time.time()
            file_index = 0
            for result, missing_err in _run_directory_parallel(
                model,
                model_kwargs,
                pending_entries,
                workers=max(1, args.workers),
                batch=args.batch,
                superbatch=args.superbatch,
                ss_mod=args.ss_mod,
            ):
                file_index += 1
                fname = Path(result.pdb_path).name
                if missing_err is not None:
                    LOG.warning(f"{missing_err}; recording a NULL prediction for {fname}")
                prediction_results_file.add_result(result)
                if args.pymol_visual and missing_err is None:
                    generate_pymol_image(
                        pdb_path=str(result.pdb_path),
                        chain='A',
                        chopping=result.chopping or '',
                        image_out_path=os.path.join(str(outer_save_dir), f'{result.pdb_path.name.replace(".pdb", "")}.png'),
                        path_to_script=os.path.join(str(outer_save_dir), 'image_gen.pml'),
                        pymol_executable=constants.PYMOL_EXE,
                    )
            log_model_memory(
                'chainsaw', file_index, f'batch({file_index})', -1,
                time.time() - t0, model.device,
            )
        else:
            file_index = 0
            for pdb_path, _ in pending_entries:
                fname = Path(pdb_path).name
                file_index += 1
                chain_id = Path(fname).stem
                LOG.info(f"Making prediction for file {fname} (chain '{chain_id}')")
                if model.device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(model.device)
                start = time.time()
                try:
                    result = predict(model, pdb_path, ss_mod=args.ss_mod)
                except featurisers.MissingCalphaError as error:
                    LOG.warning(f"{error}; recording a NULL prediction for {fname}")
                    result = get_null_prediction(pdb_path)
                    prediction_results_file.add_result(result)
                    log_model_memory(
                        'chainsaw', file_index, fname, result.nres,
                        time.time() - start, model.device, status='skipped_missing_ca',
                    )
                    continue
                except Exception:
                    log_model_memory(
                        'chainsaw', file_index, fname, 'unknown', time.time() - start,
                        model.device, status='failed',
                    )
                    raise
                prediction_results_file.add_result(result)
                log_model_memory('chainsaw', file_index, fname, result.nres, time.time() - start, model.device)
                if args.pymol_visual:
                    generate_pymol_image(
                        pdb_path=str(result.pdb_path),
                        chain='A',
                        chopping=result.chopping or '',
                        image_out_path=os.path.join(str(outer_save_dir), f'{result.pdb_path.name.replace(".pdb", "")}.png'),
                        path_to_script=os.path.join(str(outer_save_dir), 'image_gen.pml'),
                        pymol_executable=constants.PYMOL_EXE,
                    )
    elif input_method == 'structure_file':
        if model.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(model.device)
        start = time.time()
        try:
            result = predict(model, args.structure_file, ss_mod=args.ss_mod)
        except featurisers.MissingCalphaError as error:
            LOG.warning(
                f"{error}; recording a NULL prediction for "
                f"{Path(args.structure_file).name}"
            )
            result = get_null_prediction(args.structure_file)
            prediction_results_file.add_result(result)
            log_model_memory(
                'chainsaw', 1, Path(args.structure_file).name, result.nres,
                time.time() - start, model.device, status='skipped_missing_ca',
            )
            prediction_results_file.flush()
            return
        except Exception:
            log_model_memory(
                'chainsaw', 1, Path(args.structure_file).name, 'unknown',
                time.time() - start, model.device, status='failed',
            )
            raise
        prediction_results_file.add_result(result)
        log_model_memory(
            'chainsaw', 1, Path(args.structure_file).name, result.nres,
            time.time() - start, model.device,
        )
        if args.pymol_visual:
            generate_pymol_image(
                pdb_path=str(result.pdb_path),
                chain='A',
                chopping=result.chopping or '',
                image_out_path=os.path.join(str(outer_save_dir), f'{result.pdb_path.name.replace(".pdb", "")}.png'),
                path_to_script=os.path.join(str(outer_save_dir), 'image_gen.pml'),
                pymol_executable=constants.PYMOL_EXE,
            )
    else:
        raise NotImplementedError('Not implemented yet')

    prediction_results_file.flush()

    if skipped_file_count > 0:
        LOG.error(f"Skipped {skipped_file_count} files")
        LOG.info("DONE")
        sys.exit(1)

    LOG.info("DONE")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', type=str,
                        default=f'{constants.REPO_ROOT}/saved_models/secondary_structure_epoch17/version_2',
                        help='path to model directory must contain model.pt and config.json')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='write results to this file')
    parser.add_argument('--uniprot_id', type=str, default=None, help='single uniprot id')
    parser.add_argument('--uniprot_id_list_file', type=str, default=None,
                        help='path to file containing uniprot ids')
    parser.add_argument('--structure_directory', type=str, default=None,
                        help='path to directory containing PDB or MMCIF files')
    parser.add_argument('--structure_file', type=str, default=None,
                        help='path to PDB or MMCIF files')
    parser.add_argument('--sort_order', choices=['increasing', 'decreasing'], default='decreasing',
                        help='order directory inputs by protein length')
    parser.add_argument('--append', '-a', dest='allow_append', action='store_true', default=False,
                        help='allow results to be appended to an existing file')
    parser.add_argument('--workers', '-w', type=int, default=1,
                        help='CPU worker processes for pipelined directory inference (default: 1)')
    parser.add_argument('--batch', action='store_true', default=False,
                        help='enable exact-length GPU batching (with TF32 on CUDA) for directory inference')
    parser.add_argument('--superbatch', type=int, default=2000,
                        help='structures per pipelined superbatch when --workers > 1 or --batch (default: 2000)')
    parser.add_argument('--pdb_id', type=str, default=None, help='single pdb id')
    parser.add_argument('--pdb_id_list_file', type=str, default=None, help='path to file containing uniprot ids')
    parser.add_argument('--save_dir', type=str, default='results', help='path where results and images will be saved')
    parser.add_argument('--remove_disordered_domain_threshold', type=float, default=0.35,
                        help='if the domain is less than this proportion secondary structure, it will be removed')
    parser.add_argument('--min_domain_length', type=int, default=30,
                        help='if the domain has fewer residues than this it will be removed')
    parser.add_argument('--min_ss_components', type=int, default=2,
                        help='if the domain has fewer than this number of distinct secondary structure components,'
                             'it will be removed')
    parser.add_argument('--pymol_visual', dest='pymol_visual', action='store_true',
                        help='whether to generate pymol images')
    parser.add_argument('--ss_mod', dest='ss_mod', action='store_true',
                        help='whether to use modified secondary structure feature representation')
    args = parser.parse_args()
    if args.superbatch <= 0:
        parser.error('--superbatch must be a positive integer')
    return args


if __name__ == "__main__":
    setup_logging()
    main(parse_args())
