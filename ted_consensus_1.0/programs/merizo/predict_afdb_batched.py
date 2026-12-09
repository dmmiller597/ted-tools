#!/usr/bin/env python3
"""Optimized v2 exact-masked batched FP32 TED v0.1.2 Merizo chunk runner.

Key first-principles optimizations over v1:
1. Eliminate 80 GB/chunk multiprocessing pickle storm of (1, L, L, 1) distance matrices `z`:
   - Workers pass only (seq_int8 [L], r [L,3,3], t [L,3], ri [L]) (~300x smaller than z!).
   - GPU computes exact z = cdist(t, t, donot_use_mm_for_euclid_dist) on-device in <0.1ms!
   - Post-processing workers compute dm = scipy.spatial.distance.cdist(t, t) locally only when needed.
2. Eliminate ~192 per-batch GPU->CPU sync stalls inside batched_network_forward():
   - Bulk transfer pred_ids_all & bg_keep_all to CPU ONCE per batch; run clean_domains/clean_singletons
     purely on CPU Python lists, then build one packed conf_gru batch.
3. Fused F.scaled_dot_product_attention(..., scale=1.0) in MaskTransformer's 10 Attention blocks (pure FP32).
4. Bulk CPU collation + single non_blocking H2D transfer for variable-length Pass 2 & Pass 3 batches.
5. Higher batch sizes on mid/long chains (L=401..1150) using available 46GB L40S VRAM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import numpy as np
from scipy.spatial.distance import cdist as scipy_cdist
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import predict_afdb as pm
from model.ipa.nndef_ipa_primitives import Rigid, Rotation, permute_final_dims
from model.utils.features import encode_seq, pdb_to_features
from model.utils.frames import get_frames
from model.utils.pdb_parser import select_from_mol
from model.utils.utils import (
    _assimilate_short_terminal_list,
    _get_segment_length_list,
    format_dom_str,
    get_ids,
    remap_ids,
    separate_components,
)


def _fast_nres(pdb_path: str) -> int:
    seen = set()
    with open(pdb_path, "rb") as f:
        for line in f:
            if line[:6] == b"ATOM  " and line[12:16].strip() == b"CA":
                seen.add((line[21:22], line[22:27]))
    return len(seen)


def _write_sorted_tsv(rows: list[tuple[str, str, int, int, str, str]], out_path: str) -> None:
    rows.sort(key=lambda r: r[0])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        for target, md5, nres, ndom, chopping, score in rows:
            f.write(f"{target}\t{md5}\t{nres}\t{ndom}\t{chopping}\t{score}\n")
    os.replace(tmp, out_path)

MIN_DOMAIN_SIZE = 25
MIN_FRAGMENT_SIZE = 5
DOM_AVE = 250


def _clean_domains_list(arr: list[int], min_num: int) -> list[int]:
    counts = {}
    for v in arr:
        if v != 0:
            counts[v] = counts.get(v, 0) + 1
    remove_ids = {k for k, c in counts.items() if c < min_num}
    if remove_ids:
        for i in range(1, len(arr)):
            if arr[i] in remove_ids:
                arr[i] = arr[i - 1]
    return arr


def _clean_singletons_list(arr: list[int], threshold: int) -> list[int]:
    n = len(arr)
    if n == 0:
        return arr
    dom_counts = _get_segment_length_list(arr)
    arr = _assimilate_short_terminal_list(arr, dom_counts, threshold, "N")
    arr = _assimilate_short_terminal_list(arr, dom_counts, threshold, "C")

    short_ndr = [c < threshold for c in dom_counts]
    non_terminal = [i for i, flag in enumerate(short_ndr) if not flag]
    if non_terminal:
        first_nt = non_terminal[0]
        last_nt = non_terminal[-1]
        for i in range(first_nt):
            short_ndr[i] = False
        for i in range(last_nt, n):
            short_ndr[i] = False

    true_indices = [i for i, flag in enumerate(short_ndr) if flag]
    if true_indices:
        s_start = true_indices[0]
        prev = true_indices[0]
        stretches = []
        for x in true_indices[1:]:
            if x == prev + 1:
                prev = x
            else:
                stretches.append((s_start, prev))
                s_start = prev = x
        stretches.append((s_start, prev))
        for start, end in stretches:
            length = end - start + 1
            mid = start + (length - 1) // 2
            left_val = arr[start - 1]
            right_val = arr[end + 1]
            for j in range(start, mid + 1):
                arr[j] = left_val
            for j in range(mid, end + 1):
                arr[j] = right_val
    return arr


def _load_one(pdb_path: str):
    """Lightweight CPU feature loader: skips O(L^2) distance matrix (computed on GPU instead!)."""
    try:
        _, ca, backbone, _ = pdb_to_features(pdb_path, zipped=False)
        aa, encoded = encode_seq(ca["resn"], three_letter=True)
        md5 = hashlib.md5("".join(aa).encode("utf-8")).hexdigest()
        seq_np = np.asarray(encoded, dtype=np.int64)
        ri_np = np.asarray(ca["resi"], dtype=np.int32)
        backbone = select_from_mol([backbone], "resi", ca["resi"])
        r_t, t_t = get_frames(backbone)
        r_np = r_t.numpy().astype(np.float32, copy=False)  # [L, 3, 3]
        t_np = t_t.numpy().astype(np.float32, copy=False)  # [L, 3]
        return (seq_np, r_np, t_np, ri_np, md5, Path(pdb_path).stem, int(seq_np.shape[0]))
    except Exception as exc:
        raise RuntimeError(f"Failed to load features for {pdb_path}: {exc}") from exc


def _post_one(args):
    """Lightweight CPU post-processor: computes dm locally from tiny [L, 3] coords."""
    t_np, ri_np, d_np, conf_mean, md5, stem = args
    nres = int(d_np.shape[0])
    if not np.any(d_np):
        return (stem, md5, nres, 0, "NULL", f"{conf_mean:.5f}")

    dm_np = scipy_cdist(t_np, t_np).astype(np.float32)
    z = torch.from_numpy(dm_np).unsqueeze(0).unsqueeze(-1)  # [1, L, L, 1]
    ri = torch.from_numpy(ri_np.astype(np.float32)).unsqueeze(0)  # [1, L]
    d = torch.from_numpy(d_np)

    d = separate_components(None, z, d)
    if len(torch.unique(d)) > 1:
        arr = _clean_domains_list(d.tolist(), MIN_DOMAIN_SIZE)
        arr = _clean_singletons_list(arr, MIN_FRAGMENT_SIZE)
        d = torch.tensor(arr, dtype=d.dtype)
    d, _ = pm.merge_doms(d, z.squeeze(-1), ri, 3)
    d = separate_components(None, z, d)
    d = remap_ids(d)
    dom_str = format_dom_str(d, ri)
    if dom_str == "":
        dom_str = "NULL"
    ndom_f = 0 if dom_str in ("NULL", "NO_SS", "") else len(dom_str.split(","))
    chop_f = dom_str if dom_str else "NULL"
    return (stem, md5, nres, ndom_f, chop_f, f"{conf_mean:.5f}")


def _patch_sdpa_attention(net: pm.Merizo) -> None:
    """Replace eager q@k.T + softmax + @v in MaskTransformer blocks with fused FP32 SDPA (scale=1.0)."""
    # PyTorch 2.0.1 lacks the scale keyword. Probe once on CPU before patching the blocks.
    probe = torch.zeros((1, 1, 1, 1))
    try:
        F.scaled_dot_product_attention(probe, probe, probe, scale=1.0)
    except TypeError:
        scale_kwargs = {}
    else:
        scale_kwargs = {"scale": 1.0}

    for blk in net.decoder_head.blocks:
        attn = blk.attn
        def make_sdpa_fwd(mod):
            def sdpa_forward(x, mask=None, bias=None):
                B, N, C = x.shape
                qkv = (
                    mod.qkv(x)
                    .reshape(B, N, 3, mod.heads, C // mod.heads)
                    .permute(2, 0, 3, 1, 4)
                )
                q, k, v = qkv[0], qkv[1], qkv[2]
                # Original Merizo disables 1/sqrt(d) scaling ("attn = qk # alibi disables the scaling")
                if not scale_kwargs:
                    q = q * math.sqrt(q.size(-1))  # Cancel the default scale on PyTorch 2.0.1.
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0, **scale_kwargs)
                out = out.transpose(1, 2).reshape(B, N, C)
                out = mod.proj(out)
                return out, None
            return sdpa_forward
        attn.forward = make_sdpa_fwd(attn)


def _run_gru_packed(gru: torch.nn.GRU, x: torch.Tensor, lengths_cpu: torch.Tensor, exact_same_len: bool):
    if exact_same_len:
        return gru(x)[0]
    packed = pack_padded_sequence(x, lengths_cpu, batch_first=True, enforce_sorted=False)
    out_packed, _ = gru(packed)
    out, _ = pad_packed_sequence(out_packed, batch_first=True, total_length=x.size(1))
    return out


def batched_network_forward(net: pm.Merizo, items, device: torch.device):
    """items: list of (seq_np [L], r_np [L,3,3], t_np [L,3]) CPU numpy arrays.
    Computes exact z = cdist(t, t) on GPU, runs IPA + SDPA MaskTransformer, and avoids per-item CUDA syncs.
    Returns list of (dom_ids_np [L] int64, conf_res_np [L] float32) on CPU.
    """
    B = len(items)
    lengths = [int(it[0].shape[0]) for it in items]
    L_max = max(lengths)
    exact_same_len = (min(lengths) == L_max)
    lengths_cpu = torch.tensor(lengths, dtype=torch.int64)

    # Single bulk CPU collate -> single non_blocking H2D transfer!
    if exact_same_len:
        seq_cpu = torch.from_numpy(np.stack([it[0] for it in items], axis=0))
        r_cpu = torch.from_numpy(np.stack([it[1] for it in items], axis=0))
        t_cpu = torch.from_numpy(np.stack([it[2] for it in items], axis=0))
        seq_g = seq_cpu.to(device, non_blocking=True)
        r = r_cpu.to(device, non_blocking=True)
        t = t_cpu.to(device, non_blocking=True)
        s = F.one_hot(seq_g, 20).float()
        ipa_mask = None
        dec_bias = None
    else:
        seq_cpu = np.zeros((B, L_max), dtype=np.int64)
        r_cpu = np.broadcast_to(np.eye(3, dtype=np.float32), (B, L_max, 3, 3)).copy()
        t_cpu = np.zeros((B, L_max, 3), dtype=np.float32)
        mask_cpu = np.zeros((B, L_max), dtype=np.float32)
        n_cls = net.decoder_head.n_cls
        dec_bias_cpu = np.zeros((B, 1, 1, L_max + n_cls), dtype=np.float32)
        for b, (sb, rb, tb) in enumerate(items):
            Lb = lengths[b]
            seq_cpu[b, :Lb] = sb
            r_cpu[b, :Lb] = rb
            t_cpu[b, :Lb] = tb
            mask_cpu[b, :Lb] = 1.0
            if Lb < L_max:
                dec_bias_cpu[b, 0, 0, Lb:L_max] = -1e9
        seq_g = torch.from_numpy(seq_cpu).to(device, non_blocking=True)
        r = torch.from_numpy(r_cpu).to(device, non_blocking=True)
        t = torch.from_numpy(t_cpu).to(device, non_blocking=True)
        ipa_mask = torch.from_numpy(mask_cpu).to(device, non_blocking=True)
        dec_bias = torch.from_numpy(dec_bias_cpu).to(device, non_blocking=True)
        s = F.one_hot(seq_g, 20).float() * ipa_mask.unsqueeze(-1)

    # Exact Euclidean distance matrix on GPU (matches scipy.spatial.distance_matrix to ~1e-6!)
    z = torch.cdist(t, t, compute_mode="donot_use_mm_for_euclid_dist").unsqueeze(-1)
    if ipa_mask is not None:
        z = z * (ipa_mask.unsqueeze(-1) * ipa_mask.unsqueeze(-2)).unsqueeze(-1)

    n_cls = net.decoder_head.n_cls
    s_in = net.ipa.linear_in(net.ipa.layer_norm_s(net.linear_s_in(s)))
    z_in = net.ipa.layer_norm_z(net.linear_z_in(z))
    rigids = Rigid(Rotation(r), t)

    b_bias = math.sqrt(1.0 / 3) * permute_final_dims(net.ipa.ipa.linear_b(z_in), (2, 0, 1))
    if ipa_mask is not None:
        key_mask = (1.0 - ipa_mask).unsqueeze(1).unsqueeze(2) * (-net.ipa.ipa.inf)
        b_bias = b_bias + key_mask

    s_cur = s_in
    for _ in range(net.ipa.no_blocks):
        s_, _ = net.ipa.ipa(s=s_cur, z=z_in, r=rigids, mask=None, precomputed_b=b_bias)
        s_cur = net.ipa.layer_norm_ipa(s_cur + s_)
        s_gru = s_cur
        for gru_layer in net.ipa.transition.layers:
            s_gru = _run_gru_packed(gru_layer, s_gru, lengths_cpu, exact_same_len)
        s_cur = net.ipa.transition.layer_norm(s_gru)

    dh = net.decoder_head
    cls_emb = dh.cls_emb.expand(B, -1, -1)
    x = torch.cat((s_cur, cls_emb), dim=1)
    for blk in dh.blocks:
        x = blk(x, bias=dec_bias)
    x = dh.decoder_norm(x)

    features = x[:, :-n_cls] @ dh.proj_patch
    classes = x[:, -n_cls:] @ dh.proj_classes
    features = features / features.norm(dim=-1, keepdim=True)
    classes = classes / classes.norm(dim=-1, keepdim=True)

    domain_masks_f = dh.class_norm(features @ classes.transpose(1, 2))
    bg_out_seq = _run_gru_packed(dh.bg_gru, features, lengths_cpu, exact_same_len)
    bg_masks = dh.bg_out(bg_out_seq)

    # ONE single bulk GPU->CPU transfer for the whole batch (eliminates 3*B CUDA syncs!)
    pred_cpu = domain_masks_f.argmax(dim=-1).cpu().numpy()
    bg_cpu = bg_masks.argmax(dim=-1).cpu().numpy()

    dom_ids_np_list = []
    conf_slices = []
    conf_slice_meta = []  # (b, idx_np)
    for b in range(B):
        Lb = lengths[b]
        arr = _clean_domains_list(pred_cpu[b, :Lb].tolist(), 25)
        arr = _clean_singletons_list(arr, 5)
        d_np = np.asarray(arr, dtype=np.int64) * bg_cpu[b, :Lb]
        dom_ids_np_list.append(d_np)

        uniq = np.unique(d_np[d_np != 0])
        for d_val in uniq:
            idx = np.flatnonzero(d_np == d_val)
            idx_t = torch.from_numpy(idx).to(device, non_blocking=True)
            conf_slices.append(domain_masks_f[b, idx_t])
            conf_slice_meta.append((b, idx))

    conf_res_np_list = [np.zeros(lengths[b], dtype=np.float32) for b in range(B)]
    if conf_slices:
        c_lens = torch.tensor([cs.shape[0] for cs in conf_slices], dtype=torch.int64)
        c_max = int(c_lens.max().item())
        c_pad = torch.zeros((len(conf_slices), c_max, n_cls), dtype=torch.float32, device=device)
        for i, cs in enumerate(conf_slices):
            c_pad[i, :cs.shape[0]] = cs
        packed_c = pack_padded_sequence(c_pad, c_lens, batch_first=True, enforce_sorted=False)
        _, h_n = dh.conf_gru(packed_c)
        dom_confs = dh.conf_out(h_n[-1:, :, :]).flatten().float().clamp(min=0.0, max=1.0).cpu().numpy()
        for i, (b, idx_np) in enumerate(conf_slice_meta):
            conf_res_np_list[b][idx_np] = dom_confs[i]

    return list(zip(dom_ids_np_list, conf_res_np_list))


def batch_size_for_len(L: int) -> int:
    # Tuned for 46GB L40S with fused SDPA (much lower VRAM than eager attention!)
    if L <= 200:
        return 64
    if L <= 380:
        return 32
    if L <= 600:
        return 20
    if L <= 850:
        return 12
    if L <= 1150:
        return 6
    return 3


def make_length_batches(indices_and_lens: list[tuple[int, int]]):
    ordered = sorted(indices_and_lens, key=lambda x: x[1])
    batches = []
    i = 0
    n = len(ordered)
    while i < n:
        bs = batch_size_for_len(ordered[i][1])
        end = min(n, i + bs)
        while end - i > 1 and (end - i) > batch_size_for_len(ordered[end - 1][1]):
            end -= 1
        batches.append([x[0] for x in ordered[i:end]])
        i = end
    return batches


def _forward_with_oom_retry(net, items, device, get_cpu_model):
    try:
        return batched_network_forward(net, items, device)
    except torch.cuda.OutOfMemoryError:
        if device.type != "cuda":
            raise
    # Leaving the handler releases the failed forward's traceback before clearing the cache.
    torch.cuda.empty_cache()

    outputs = []
    for item in items:
        try:
            outputs.append(batched_network_forward(net, [item], device)[0])
            continue
        except torch.cuda.OutOfMemoryError:
            pass
        torch.cuda.empty_cache()
        print(f"CUDA out of memory for {len(item[0])} residues; retrying on CPU", file=sys.stderr)
        outputs.append(batched_network_forward(get_cpu_model(), [item], torch.device("cpu"))[0])
    return outputs


def run_superbatch_gpu(net: pm.Merizo, feats, device: torch.device, get_cpu_model):
    N = len(feats)
    dom_ids_arr = [None] * N
    conf_res_arr = [None] * N

    # Pass 1
    batches1 = make_length_batches([(i, feats[i][6]) for i in range(N)])
    with torch.no_grad():
        for bidx in batches1:
            items = [(feats[i][0], feats[i][1], feats[i][2]) for i in bidx]
            outs = _forward_with_oom_retry(net, items, device, get_cpu_model)
            for i, (d_np, c_np) in zip(bidx, outs):
                dom_ids_arr[i] = d_np
                conf_res_arr[i] = c_np

    # Pass 2 (dual_pass: skip when nres_domain == nres since deterministic & identical)
    p2_cands = []
    p2_masks = {}
    for i in range(N):
        d = dom_ids_arr[i]
        m = d != 0
        nd = int(m.sum())
        if MIN_DOMAIN_SIZE < nd < d.shape[0]:
            p2_cands.append((i, nd))
            p2_masks[i] = m
    batches2 = make_length_batches(p2_cands)
    with torch.no_grad():
        for bidx in batches2:
            items = []
            for i in bidx:
                m = p2_masks[i]
                items.append((feats[i][0][m], feats[i][1][m], feats[i][2][m]))
            outs = _forward_with_oom_retry(net, items, device, get_cpu_model)
            for i, (dr_np, dc_np) in zip(bidx, outs):
                m = p2_masks[i]
                dom_ids_arr[i][m] = dr_np
                conf_res_arr[i][m] = dc_np

    # Pass 3 (iterative_segmentation up to 3 rounds)
    ignore_sets = {i: set() for i in range(N)}
    iter_active = [i for i in range(N) if int((dom_ids_arr[i] != 0).sum()) > DOM_AVE * 2]
    for _ in range(3):
        tasks = []
        for i in iter_active:
            d = dom_ids_arr[i]
            uniq = np.unique(d[d != 0])
            for k in uniq:
                ki = int(k)
                if ki in ignore_sets[i]:
                    continue
                dm = d == ki
                dlen = int(dm.sum())
                if dlen > DOM_AVE:
                    tasks.append((i, ki, dm, dlen))
                else:
                    ignore_sets[i].add(ki)
        if not tasks:
            break
        batches3 = make_length_batches([(ti, tasks[ti][3]) for ti in range(len(tasks))])
        with torch.no_grad():
            for bidx in batches3:
                items = []
                for ti in bidx:
                    pi, _, dm, _ = tasks[ti]
                    items.append((feats[pi][0][dm], feats[pi][1][dm], feats[pi][2][dm]))
                outs = _forward_with_oom_retry(net, items, device, get_cpu_model)
                for ti, (d_new, c_new) in zip(bidx, outs):
                    pi, ki, dm, _ = tasks[ti]
                    ndoms_ = int(np.unique(d_new[d_new != 0]).size)
                    if ndoms_ == 1:
                        ignore_sets[pi].add(ki)
                    else:
                        dd = d_new + int(dom_ids_arr[pi].max())
                        dd[d_new == 0] = 0
                        dom_ids_arr[pi][dm] = dd
                        conf_res_arr[pi][dm] = c_new

    post_tasks = [
        (feats[i][2], feats[i][3], dom_ids_arr[i], float(conf_res_arr[i].mean()), feats[i][4], feats[i][5])
        for i in range(N)
    ]
    return post_tasks


def _load_model(device: torch.device):
    net = pm.Merizo().to(device)
    net.load_state_dict(
        pm.read_split_weight_files(os.path.join(SCRIPT_DIR, "weights")),
        strict=True,
    )
    net.eval()
    _patch_sdpa_attention(net)
    return net


def main():
    ap = argparse.ArgumentParser(description="Optimized batched TED v0.1.2 Merizo (pure FP32).")
    ap.add_argument("-l", "--list", dest="target_list", help="Text file with one PDB path per line")
    ap.add_argument("--pdb-dir", help="Directory of PDB files")
    ap.add_argument("--out", "-o", required=True, help="Output 6-column TED TSV path")
    ap.add_argument("--workers", type=int, default=10, help="Total CPU workers (split load/post)")
    ap.add_argument("--superbatch", type=int, default=4000, help="Structures per pipelined superbatch")
    ap.add_argument("--inherit_chopping", help="Accepted for compatibility and ignored, as in predict_afdb.py")
    args = ap.parse_args()

    if bool(args.target_list) == bool(args.pdb_dir):
        ap.error("Provide exactly one of -l/--list or --pdb-dir")
    if args.superbatch <= 0:
        ap.error("--superbatch must be a positive integer")

    t_wall0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if args.target_list:
        raw_paths = [ln.strip() for ln in open(args.target_list) if ln.strip()]
    else:
        raw_paths = sorted(str(p) for p in Path(args.pdb_dir).glob("*.pdb"))

    entries = sorted(((p, _fast_nres(p)) for p in raw_paths), key=lambda x: x[1])
    paths = [e[0] for e in entries]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = _load_model(device)
    cpu_net = None

    def get_cpu_model():
        nonlocal cpu_net
        if cpu_net is None:
            cpu_net = _load_model(torch.device("cpu"))
        return cpu_net

    superbatches = []
    i = 0
    while i < len(paths):
        L0 = entries[i][1]
        sb = args.superbatch
        if L0 > 450:
            sb = min(sb, 2500 if L0 <= 800 else 1000)
        superbatches.append(paths[i : i + sb])
        i += sb

    ctx = mp.get_context("forkserver")
    all_rows = []
    t_gpu_tot = 0.0

    # Use TWO separate tiny pools (load_pool & post_pool) so load_sb & post_sb NEVER contend on Pool._inqueue!
    if args.workers < 2:
        ap.error("--workers must be at least 2 (one load and one post worker)")
    n_load = args.workers // 2
    n_post = args.workers - n_load
    with ctx.Pool(n_load) as load_pool, ctx.Pool(n_post) as post_pool, ThreadPoolExecutor(max_workers=2) as coord:
        def load_sb(sb_paths):
            return list(load_pool.imap(_load_one, sb_paths, chunksize=32))

        def post_sb(ptasks):
            return list(post_pool.imap(_post_one, ptasks, chunksize=32))

        fut_load = coord.submit(load_sb, superbatches[0]) if superbatches else None
        fut_post = None

        for idx in range(len(superbatches)):
            feats = fut_load.result()
            if idx + 1 < len(superbatches):
                fut_load = coord.submit(load_sb, superbatches[idx + 1])
            else:
                fut_load = None

            t_g0 = time.perf_counter()
            post_tasks = run_superbatch_gpu(net, feats, device, get_cpu_model)
            if device.type == 'cuda': torch.cuda.synchronize()
            t_gpu_tot += time.perf_counter() - t_g0

            if fut_post is not None:
                all_rows.extend(fut_post.result())
            fut_post = coord.submit(post_sb, post_tasks)

        if fut_post is not None:
            all_rows.extend(fut_post.result())

    _write_sorted_tsv(all_rows, args.out)
    wall = time.perf_counter() - t_wall0
    print(
        json.dumps({
            "model": "merizo",
            "n_input": len(paths),
            "n_output": len(all_rows),
            "wall_s": round(wall, 2),
            "gpu_s": round(t_gpu_tot, 2),
            "rate_pdbs_s": round(len(all_rows) / wall, 2) if wall > 0 else 0.0,
        }),
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
