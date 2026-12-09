import argparse
import hashlib
import os
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

from natsort import natsorted

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
BINDIR = os.path.join(SCRIPT_DIR, 'bin')
UNIDOC = os.path.join(BINDIR, 'UniDoc_struct')
STRIDE = os.path.join(BINDIR, 'stride')

RESNDICT_BYTES = {
    b'ALA': 'A', b'ARG': 'R', b'ASN': 'N', b'ASP': 'D', b'CYS': 'C',
    b'GLN': 'Q', b'GLU': 'E', b'GLY': 'G', b'HIS': 'H', b'ILE': 'I',
    b'LEU': 'L', b'LYS': 'K', b'MET': 'M', b'PHE': 'F', b'PRO': 'P',
    b'SER': 'S', b'THR': 'T', b'TRP': 'W', b'TYR': 'Y', b'VAL': 'V',
    b'MSE': 'M', b'SEC': 'C', b'CSD': 'C', b'PCA': 'E', b'PYL': 'K',
}


def _extract_seq_and_filter_pdb(pdb_path: str, chain: str, keep: set[int] | None, out_path: str | None):
    """Extract chain sequence/MD5 in-process and optionally write residue-filtered PDB."""
    chain_b = chain.encode('ascii')
    seq_chars = []
    seen_res = set()
    written = 0
    fout = open(out_path, 'wb') if (out_path and keep is not None) else None
    try:
        with open(pdb_path, 'rb') as fin:
            for line in fin:
                if line.startswith(b'ENDMDL') or (
                    line.startswith(b'TER') and line[21:22] == chain_b
                ):
                    break
                if line[:6] == b'ATOM  ':
                    if line[21:22] != chain_b:
                        continue
                    res_key = line[22:27]
                    if res_key not in seen_res:
                        seen_res.add(res_key)
                        seq_chars.append(RESNDICT_BYTES.get(line[17:20].strip(), 'X'))
                    if fout is not None and int(line[22:26]) in keep:
                        fout.write(line)
                        written += 1
    finally:
        if fout is not None:
            fout.close()
    seq = ''.join(seq_chars)
    md5 = hashlib.md5(seq.encode('utf-8')).hexdigest()
    return md5, len(seq), written


def _run_slice(args_tuple):
    tasks, chain = args_tuple
    tmp_parent = '/dev/shm' if os.path.isdir('/dev/shm') else None
    lines = []
    with tempfile.TemporaryDirectory(dir=tmp_parent) as td:
        os.symlink(STRIDE, os.path.join(td, 'stride'))
        chopped_path = os.path.join(td, 'chopped.pdb')
        for pdb_path, bn, chopping in tasks:
            pdb = os.path.realpath(pdb_path)
            if chopping in ('NULL', 'NO_SS', ''):
                md5, nres, _ = _extract_seq_and_filter_pdb(pdb, chain, None, None)
                out_chop = chopping if chopping else 'NULL'
                lines.append(f"{bn}\t{md5}\t{nres}\t0\t{out_chop}\t1.00000\n")
                continue

            keep = set()
            for dom in chopping.split(','):
                for seg in dom.split('_'):
                    parts = seg.split('-')
                    if len(parts) == 2:
                        keep.update(range(int(parts[0]), int(parts[1]) + 1))
                    elif len(parts) == 1 and parts[0]:
                        keep.add(int(parts[0]))

            md5, nres, written = _extract_seq_and_filter_pdb(pdb, chain, keep, chopped_path)
            target_pdb = chopped_path if written > 0 else pdb

            try:
                proc = subprocess.run(
                    [UNIDOC, target_pdb, chain],
                    cwd=td,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                raw = proc.stdout.decode('utf-8', 'ignore').strip()
                fmt = raw.replace('~', '-').replace(',', '_').replace('/', ',')
                if not fmt:
                    out_chop = 'NULL'
                    ndoms = 0
                else:
                    domains = [d for d in fmt.split(',') if d]
                    out_chop = ','.join(natsorted(domains))
                    ndoms = len(domains)
            except Exception:
                out_chop = 'NO_SS'
                ndoms = 0

            lines.append(f"{bn}\t{md5}\t{nres}\t{ndoms}\t{out_chop}\t1.00000\n")
    return lines


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("-i", "--input", type=str, nargs="+", required=False,
                       help="Pass a single file or list of filenames as -i 1ubq.pdb or *.pdb.")
    group.add_argument("-l", "--list", type=str, required=False,
                       help="Pass a file containing paths to files.")
    parser.add_argument("-c", dest='chain', required=False, type=str, default='A',
                        help="the chain of parsed protein")
    parser.add_argument("--out", dest='outfile', required=True, type=str,
                        help="output file to write results to")
    parser.add_argument("--inherit_chopping", type=str, required=True, default=None,
                        help="Pass a file containing choppings from Merizo or Chainsaw.")
    parser.add_argument("--workers", "-w", type=int, default=1,
                        help="Number of CPU worker processes (default: 1)")
    args = parser.parse_args()

    files = []
    if args.input is not None:
        files = args.input
    if args.list is not None:
        with open(args.list, 'r') as fn:
            files = [line.rstrip('\n') for line in fn if line.strip()]

    chopping_dict = {}
    with open(args.inherit_chopping, 'r') as fn:
        for line in fn:
            line_split = line.rstrip('\n').split('\t')
            if len(line_split) >= 2:
                chopping_dict[line_split[0]] = line_split[-2]

    tasks = []
    for pdb_path in files:
        bn = os.path.splitext(os.path.basename(pdb_path))[0]
        tasks.append((pdb_path, bn, chopping_dict[bn]))

    n_workers = max(1, min(args.workers, len(tasks))) if tasks else 1
    if n_workers == 1:
        out_lines = _run_slice((tasks, args.chain))
    else:
        slices = [(tasks[i::n_workers], args.chain) for i in range(n_workers)]
        out_lines = [''] * len(tasks)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for i, part in enumerate(ex.map(_run_slice, slices)):
                out_lines[i::n_workers] = part

    with open(args.outfile, 'w') as fn:
        fn.writelines(out_lines)


if __name__ == '__main__':
    main()
