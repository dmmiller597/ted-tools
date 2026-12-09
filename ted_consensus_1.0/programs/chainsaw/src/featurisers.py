import logging
import os
import sys
import tempfile
from dataclasses import dataclass
from typing import Optional

import Bio.PDB
import numpy as np
import torch
from scipy.spatial import distance_matrix

from src import constants
from src.utils.cif2pdb import cif2pdb
from src.utils.secondary_structure import renum_pdb_file, calculate_ss, make_ss_matrix

LOG = logging.getLogger(__name__)
_3TO1_BYTES = {k.encode(): v for k, v in Bio.PDB.Polypeptide.protein_letters_3to1_extended.items()}


class MissingCalphaError(ValueError):
    pass


@dataclass
class SimpleChain:
    """Sequence and C-alpha coordinates extracted by `read_simple_pdb`."""

    chain_id: str
    sequence: str
    ca_coords: np.ndarray  # float32, shape (n_res, 3)


def read_simple_pdb(pdb_path: str) -> Optional[SimpleChain]:
    """Read a simple single-chain PDB with fixed-column slicing, matching Biopython's PDBParser.

    Accepts Unix-LF files with ATOM records only (in the first model), one chain, standard/extended
    amino acids, no insertion codes, no revisited residues, and one C-alpha per residue (or C-alphas
    with distinct alternate-location labels resolved by Biopython's strictly-highest-occupancy rule).
    Returns None for anything else so the caller falls back to Biopython (including missing CA so
    `MissingCalphaError` is raised identically).
    """
    if not pdb_path.endswith('.pdb'):
        return None
    try:
        with open(pdb_path, 'rb') as fh:
            data = fh.read()
        if b'\r' in data:
            return None
        chain = None
        seen_model = False
        order, resname, ca = [], {}, {}
        ca_altlocs = {}
        best_occupancy = {}
        prev_resseq = None
        for line in data.split(b'\n'):
            record = line[:6]
            if record == b'ATOM  ':
                ch = line[21:22]
                if chain is None:
                    chain = ch
                elif ch != chain:
                    return None
                if line[26:27] != b' ':  # insertion code (or truncated line)
                    return None
                resseq = int(line[22:26])
                name = line[17:20]
                if resseq != prev_resseq:
                    if resseq in resname or name not in _3TO1_BYTES:
                        return None
                    resname[resseq] = name
                    order.append(resseq)
                    prev_resseq = resseq
                elif resname[resseq] != name:
                    return None
                atom = line[12:16]
                if atom.strip() == b'CA':
                    if atom != b' CA ':
                        return None
                    coord = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                    altloc = line[16:17]
                    if altloc == b' ':
                        if resseq in ca:
                            return None
                        ca[resseq] = coord
                    else:
                        seen = ca_altlocs.setdefault(resseq, set())
                        if altloc in seen or (resseq in ca and resseq not in best_occupancy):
                            return None
                        occupancy = float(line[54:60])
                        if not (occupancy > -sys.maxsize):
                            return None
                        seen.add(altloc)
                        if resseq not in best_occupancy or occupancy > best_occupancy[resseq]:
                            best_occupancy[resseq] = occupancy
                            ca[resseq] = coord
            elif record == b'HETATM':
                return None
            elif record == b'MODEL ':
                if seen_model or order:
                    break
                seen_model = True
            elif record in (b'ENDMDL', b'END   ', b'CONECT'):
                break
        if not order or len(ca) != len(order):
            return None
        sequence = ''.join(_3TO1_BYTES[resname[seq]] for seq in order)
        coords = np.array([ca[seq] for seq in order], dtype=np.float32)
        return SimpleChain(chain.decode(), sequence, coords)
    except (ValueError, UnicodeDecodeError, OSError):
        return None


def _inverse_distance_matrix(alpha_coords: np.ndarray) -> np.ndarray:
    x = distance_matrix(alpha_coords, alpha_coords)
    x[x == 0] = x[x > 0].min()
    x = x ** (-1)
    return np.expand_dims(x, axis=0)


def get_model_structure(structure_path) -> Bio.PDB.Structure:
    """Returns the Bio.PDB.Structure object for a given PDB or MMCIF file."""
    structure_id = os.path.split(structure_path)[-1].split('.')[0]
    if structure_path.endswith('.pdb'):
        structure = Bio.PDB.PDBParser().get_structure(structure_id, structure_path)
    elif structure_path.endswith('.cif'):
        structure = Bio.PDB.MMCIFParser().get_structure(structure_id, structure_path)
    else:
        raise ValueError(f'Unrecognized file extension: {structure_path}')
    return structure[0]


def get_model_structure_sequence(structure_model: Bio.PDB.Structure, chain='A') -> str:
    """Get sequence of specified chain from parsed PDB/CIF file."""
    residues = [c for c in structure_model[chain].child_list]
    _3to1 = Bio.PDB.Polypeptide.protein_letters_3to1_extended
    return ''.join([_3to1.get(r.get_resname(), 'X') for r in residues])


def fast_structure_length(pdb_path: str, chain: str = 'A') -> int:
    """Fast residue count for length sorting, falling back to Biopython when needed."""
    simple = read_simple_pdb(pdb_path)
    if simple is not None and simple.chain_id == chain:
        return len(simple.sequence)
    structure = get_model_structure(pdb_path)
    return len(get_model_structure_sequence(structure, chain=chain))


def load_chain(pdb_path: str, chain: str = 'A') -> tuple[str, np.ndarray]:
    """Load `(sequence, inv_dist_matrix)` using `read_simple_pdb` when possible, else Biopython."""
    simple = read_simple_pdb(pdb_path)
    if simple is not None and simple.chain_id == chain:
        return simple.sequence, _inverse_distance_matrix(simple.ca_coords)
    model_structure = get_model_structure(pdb_path)
    sequence = get_model_structure_sequence(model_structure, chain=chain)
    return sequence, get_distance(model_structure, chain=chain)


def inference_time_create_features(pdb_path, chain="A", secondary_structure=True,
                                   renumber_pdbs=True, add_recycling=True, add_mask=False,
                                   stride_path=constants.STRIDE_EXE, ss_mod=False,
                                   *,
                                   model_structure: Bio.PDB.Structure = None,
                                   dist_matrix: np.ndarray = None,
                                   ):
    with tempfile.TemporaryDirectory() as tmpdir:
        if pdb_path.endswith(".cif"):
            pdb_path = cif2pdb(pdb_path, os.path.join(tmpdir, "input.pdb"))

        if dist_matrix is None:
            if not model_structure:
                model_structure = get_model_structure(pdb_path)
            dist_matrix = get_distance(model_structure, chain=chain)

        n_res = dist_matrix.shape[-1]
        if not secondary_structure:
            if add_recycling:
                recycle_dimensions = np.zeros([2, n_res, n_res]).astype(np.float32)
                dist_matrix = np.concatenate((dist_matrix, recycle_dimensions), axis=0)
            if add_mask:
                dist_matrix = np.concatenate((dist_matrix, np.zeros((1, n_res, n_res)).astype(np.float32)), axis=0)
            return dist_matrix

        if renumber_pdbs:
            output_pdb_path = os.path.join(tmpdir, "renum.pdb")
            renum_pdb_file(pdb_path, output_pdb_path)
        else:
            output_pdb_path = pdb_path
        ss_filepath = os.path.join(tmpdir, "ss.txt")
        calculate_ss(output_pdb_path, chain, stride_path, ssfile=ss_filepath)
        helix, strand = make_ss_matrix(ss_filepath, nres=n_res)
        if ss_mod:
            helix_boundaries = make_boundary_matrix(helix)
            strand_boundaries = make_boundary_matrix(strand)

    LOG.info(f"Distance matrix shape: {dist_matrix.shape}, SS matrix shape: {helix.shape}")
    if ss_mod:
        stacked_features = np.stack((dist_matrix[0], helix, strand, helix_boundaries, strand_boundaries), axis=0)
    else:
        stacked_features = np.stack((dist_matrix[0], helix, strand), axis=0)
    if add_recycling:
        recycle_dimensions = np.zeros([2, n_res, n_res]).astype(np.float32)
        stacked_features = np.concatenate((stacked_features, recycle_dimensions), axis=0)
    if add_mask:
        stacked_features = np.concatenate((stacked_features, np.zeros((1, n_res, n_res)).astype(np.float32)), axis=0)
    stacked_features = stacked_features[None]  # add batch dimension
    return torch.Tensor(stacked_features)


def get_distance(structure_model: Bio.PDB.Structure, chain='A'):
    residues = list(structure_model[chain].get_residues())
    missing_ca = [
        f"{residue.get_resname()} {residue.id[1]}{residue.id[2].strip()}"
        for residue in residues
        if 'CA' not in residue
    ]
    if missing_ca:
        raise MissingCalphaError(
            f"Residues missing CA atoms in chain {chain}: {', '.join(missing_ca)}"
        )

    alpha_coords = np.array([residue['CA'].get_coord() for residue in residues])
    return _inverse_distance_matrix(alpha_coords)


def make_boundary_matrix(ss):
    """Makes a matrix where the boundary residues of the sec struct component are 1."""
    ss_lines = np.zeros_like(ss)
    diag = np.diag(ss)
    if max(diag) == 0:
        return ss_lines
    padded_diag = np.zeros(len(diag) + 2)
    padded_diag[1:-1] = diag
    diff_before = diag - padded_diag[:-2]
    diff_after = diag - padded_diag[2:]
    start_res = np.where(diff_before == 1)[0]
    end_res = np.where(diff_after == 1)[0]
    ss_lines[start_res, :] = 1
    ss_lines[:, start_res] = 1
    ss_lines[end_res, :] = 1
    ss_lines[:, end_res] = 1
    return ss_lines
