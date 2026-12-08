#!/usr/bin/env python3
"""Multi-GPU / multi-CPU batch orchestrator for TED v1.0/v0.1.2 segmentation.

Runs Merizo, Chainsaw, and UniDoc across all GPUs and CPU cores of a high-throughput
node (e.g. 8x L40S + 192 CPUs) using:
- 1 process per GPU (CUDA_VISIBLE_DEVICES) with optional NUMA taskset pinning
- Balanced Merizo + Chainsaw GPU split with immediate work-stealing
- Dedicated CPU pool for UniDoc (runs as soon as each chunk's Merizo TSV completes)
- Largest-zip-first (LPTF) scheduling so heavy long-protein chunks run first
- Bounded /dev/shm staging (auto-cleaned once all 3 models finish a chunk)
- Resumable per-chunk outputs + atomic final concatenation
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SEGMENT_SH = SCRIPT_DIR / "segment.sh"


def log(msg: str) -> None:
    print(f"[{datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def build_default_slots(
    gpus: list[int],
    chainsaw_workers: int,
    merizo_workers: int,
    cpuset_map: dict[int, str],
) -> list[dict]:
    """Alternate primary model (50/50 Chainsaw & Merizo) across the requested GPUs."""
    slots = []
    for idx, gpu in enumerate(gpus):
        slots.append({
            "gpu": gpu,
            "primary": "chainsaw" if idx % 2 == 0 else "merizo",
            "cpuset": cpuset_map.get(gpu),
            "cs_workers": chainsaw_workers,
            "mz_workers": merizo_workers,
        })
    return slots


class MultiGPUBatchRunner:
    def __init__(
        self,
        zips: list[str],
        out_dir: Path,
        stage_root: Path,
        slots: list[dict],
        max_staged: int,
        unidoc_workers: int,
        unidoc_cpuset: str | None,
        gpu_batch: bool = False,
    ):
        if max_staged < 1:
            raise ValueError("max_staged must be at least 1")
        if not slots:
            raise ValueError("At least one GPU is required")
        self.out_dir = out_dir
        self.chunks_dir = out_dir / "chunks"
        self.logs_dir = out_dir / "logs"
        self.stage_root = stage_root
        self.slots = slots
        self.max_staged = max_staged
        self.unidoc_workers = unidoc_workers
        self.unidoc_cpuset = unidoc_cpuset
        self.gpu_batch = gpu_batch
        self.cond = threading.Condition()
        self.error: Exception | None = None

        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.stage_root.mkdir(parents=True, exist_ok=True)

        zips_lptf = sorted(zips, key=lambda z: os.path.getsize(os.path.realpath(z)), reverse=True)

        self.chunks = {}
        for z in zips_lptf:
            cname = Path(z).stem
            if cname in self.chunks:
                raise ValueError(f"Duplicate chunk ID: {cname}")
            self.chunks[cname] = {
                "zip": z,
                "staged": False,
                "pdb_dir": None,
                "merizo": "done" if (self.chunks_dir / f"{cname}.merizo.tsv").exists() else "pending",
                "chainsaw": "done" if (self.chunks_dir / f"{cname}.chainsaw.tsv").exists() else "pending",
                "unidoc": "done" if (self.chunks_dir / f"{cname}.unidoc.tsv").exists() else "pending",
            }
        self.schedule_order = list(self.chunks)
        self.concat_order = sorted(self.chunks)

    def _done_all(self, cname: str) -> bool:
        c = self.chunks[cname]
        return c["merizo"] == "done" and c["chainsaw"] == "done" and c["unidoc"] == "done"

    def _cleanup(self, cname: str) -> None:
        c = self.chunks[cname]
        if c["staged"] and all(c[model] not in ("pending", "running") for model in ("merizo", "chainsaw", "unidoc")):
            shutil.rmtree(Path(c["pdb_dir"]).parent)
            c["staged"] = False
            log(f"CLEANED staging for {cname}")

    def prefetcher_loop(self, stage_dir: Path) -> None:
        for cname in self.schedule_order:
            with self.cond:
                if self._done_all(cname):
                    continue
                self.cond.wait_for(
                    lambda: self.error is not None or
                    sum(c["staged"] for c in self.chunks.values()) < self.max_staged
                )
                if self.error is not None:
                    return

            cdir = stage_dir / cname
            pdb_dir = cdir / "pdbs"
            pdb_dir.mkdir(parents=True)
            local_zip = cdir / "chunk.zip"
            t0 = time.perf_counter()
            try:
                shutil.copy2(self.chunks[cname]["zip"], local_zip)
                subprocess.run(["unzip", "-q", "-o", str(local_zip), "-d", str(pdb_dir)], check=True)
                local_zip.unlink(missing_ok=True)
                if not any(pdb_dir.glob("*.pdb")):
                    raise ValueError("Archive contains no top-level PDB files")
            except (OSError, subprocess.CalledProcessError, ValueError) as exc:
                raise RuntimeError(f"Could not stage {self.chunks[cname]['zip']}: {exc}") from exc
            log(f"STAGED {cname} in {time.perf_counter() - t0:.1f}s")

            with self.cond:
                self.chunks[cname].update(staged=True, pdb_dir=str(pdb_dir))
                self.cond.notify_all()

    def _run_segment(
        self,
        method: str,
        pdb_dir: str,
        out_tsv: Path,
        log_file: Path,
        workers: int,
        batch: bool,
        gpu: int | None = None,
        cpuset: str | None = None,
        inherit_chopping: str | None = None,
    ) -> int:
        cmd = ["bash", str(SEGMENT_SH), "-i", pdb_dir, "-m", method]
        if batch or method == "unidoc":
            cmd.extend(["-w", str(workers)])
        if batch:
            cmd.append("-b")
        if inherit_chopping:
            cmd.extend(["-c", inherit_chopping])
        if cpuset and shutil.which("taskset"):
            cmd = ["taskset", "-c", cpuset] + cmd

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)

        with tempfile.TemporaryDirectory(prefix=f".work_{out_tsv.stem}.", dir=out_tsv.parent) as work_out:
            with open(log_file, "w") as lf:
                rc = subprocess.run(cmd + ["-o", work_out], env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
                if rc != 0:
                    return rc
                produced = Path(work_out) / f"chopping_{method}.txt"
                if not produced.is_file():
                    print(f"Expected output file is missing: {produced}", file=lf)
                    return 1
                os.replace(produced, out_tsv)
        return 0

    def gpu_worker_loop(self, slot: dict) -> None:
        gpu = slot["gpu"]
        primary = slot["primary"]
        secondary = "chainsaw" if primary == "merizo" else "merizo"

        while True:
            picked = None
            with self.cond:
                while True:
                    if self.error is not None:
                        return
                    for model in (primary, secondary):
                        for cname in self.schedule_order:
                            c = self.chunks[cname]
                            if c["staged"] and c[model] == "pending":
                                c[model] = "running"
                                picked = (model, cname, c["pdb_dir"])
                                break
                        if picked:
                            break
                    if picked:
                        break
                    if all(c["merizo"] != "pending" and c["chainsaw"] != "pending" for c in self.chunks.values()):
                        log(f"GPU {gpu} exiting: all GPU work complete")
                        return
                    self.cond.wait()

            model, cname, pdb_dir = picked
            out_tsv = self.chunks_dir / f"{cname}.{model}.tsv"
            log_file = self.logs_dir / f"{cname}.{model}.log"
            workers = slot["mz_workers"] if model == "merizo" else slot["cs_workers"]
            log(f"START GPU {gpu} -> {model.upper()} {cname} (workers={workers})")
            t0 = time.perf_counter()
            rc = self._run_segment(
                model, pdb_dir, out_tsv, log_file,
                workers=workers, batch=self.gpu_batch, gpu=gpu, cpuset=slot["cpuset"],
            )
            dt = time.perf_counter() - t0

            with self.cond:
                if rc == 0:
                    self.chunks[cname][model] = "done"
                    log(f"DONE  GPU {gpu} -> {model.upper()} {cname} in {dt:.1f}s")
                else:
                    self.chunks[cname][model] = "failed"
                    if model == "merizo" and self.chunks[cname]["unidoc"] == "pending":
                        self.chunks[cname]["unidoc"] = "skipped"
                    log(f"FAIL  GPU {gpu} -> {model.upper()} {cname} rc={rc} (see {log_file})")
                self._cleanup(cname)
                self.cond.notify_all()

    def unidoc_loop(self) -> None:
        while True:
            picked = None
            with self.cond:
                while True:
                    if self.error is not None:
                        return
                    for cname in self.schedule_order:
                        c = self.chunks[cname]
                        if c["staged"] and c["merizo"] == "done" and c["unidoc"] == "pending":
                            c["unidoc"] = "running"
                            picked = (cname, c["pdb_dir"])
                            break
                    if picked:
                        break
                    if all(c["unidoc"] != "pending" for c in self.chunks.values()):
                        log("UNIDOC exiting: all UniDoc work complete")
                        return
                    self.cond.wait()

            cname, pdb_dir = picked
            out_tsv = self.chunks_dir / f"{cname}.unidoc.tsv"
            log_file = self.logs_dir / f"{cname}.unidoc.log"
            merizo_tsv = str(self.chunks_dir / f"{cname}.merizo.tsv")
            log(f"START CPU -> UNIDOC {cname} (workers={self.unidoc_workers})")
            t0 = time.perf_counter()
            rc = self._run_segment(
                "unidoc", pdb_dir, out_tsv, log_file,
                workers=self.unidoc_workers, batch=False, cpuset=self.unidoc_cpuset,
                inherit_chopping=merizo_tsv,
            )
            dt = time.perf_counter() - t0

            with self.cond:
                if rc == 0:
                    self.chunks[cname]["unidoc"] = "done"
                    log(f"DONE  CPU -> UNIDOC {cname} in {dt:.1f}s")
                else:
                    self.chunks[cname]["unidoc"] = "failed"
                    log(f"FAIL  CPU -> UNIDOC {cname} rc={rc} (see {log_file})")
                self._cleanup(cname)
                self.cond.notify_all()

    def _run_worker(self, target, *args) -> None:
        try:
            target(*args)
        except Exception as exc:
            with self.cond:
                if self.error is None:
                    self.error = exc
                self.cond.notify_all()

    def run(self) -> None:
        t0 = time.perf_counter()
        log(f"Starting batch: {len(self.schedule_order)} chunks, {len(self.slots)} GPUs, max_staged={self.max_staged}")
        with tempfile.TemporaryDirectory(prefix="ted-stage-", dir=self.stage_root) as stage_dir:
            threads = [
                threading.Thread(target=self._run_worker, args=(self.prefetcher_loop, Path(stage_dir)), name="prefetch"),
                threading.Thread(target=self._run_worker, args=(self.unidoc_loop,), name="unidoc"),
                *(threading.Thread(target=self._run_worker, args=(self.gpu_worker_loop, s), name=f"gpu-{s['gpu']}")
                  for s in self.slots),
            ]
            for th in threads:
                th.start()
            for th in threads:
                th.join()

        if self.error is not None:
            raise RuntimeError(f"Batch worker failed: {self.error}") from self.error

        if all(self._done_all(k) for k in self.concat_order):
            log("All chunks complete! Concatenating domain_assignments.{merizo,chainsaw,unidoc}.tsv...")
            for m in ("merizo", "chainsaw", "unidoc"):
                final = self.out_dir / f"domain_assignments.{m}.tsv"
                tmp = str(final) + ".tmp"
                with open(tmp, "wb") as fout:
                    for k in self.concat_order:
                        with open(self.chunks_dir / f"{k}.{m}.tsv", "rb") as fin:
                            shutil.copyfileobj(fin, fout, length=1024 * 1024)
                os.replace(tmp, final)
            log(f"BATCH COMPLETE in {(time.perf_counter() - t0) / 3600:.2f} hours -> {self.out_dir}")
        else:
            raise RuntimeError("Finished with incomplete/failed chunks; re-run the same command to resume.")


def main():
    ap = argparse.ArgumentParser(description="Multi-GPU / multi-CPU TED segmentation batch runner.")
    ap.add_argument("--zip-dir", required=True, help="Directory containing chunk_*.zip files of PDBs")
    ap.add_argument("--out-dir", required=True, help="Output directory for per-chunk and final TSVs")
    ap.add_argument("--stage-root", default="/dev/shm/ted_stage", help="Fast local/RAM staging directory")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs to use")
    ap.add_argument("--batch", action="store_true", help="Use the optional Merizo and Chainsaw GPU batching backends")
    ap.add_argument("--max-staged", type=int, default=10, help="Max chunks staged simultaneously")
    ap.add_argument("--chainsaw-workers", type=int, default=24, help="CPU workers per Chainsaw GPU")
    ap.add_argument("--merizo-workers", type=int, default=10, help="CPU workers per Merizo GPU")
    ap.add_argument("--unidoc-workers", type=int, default=32, help="CPU workers for UniDoc")
    ap.add_argument("--gpu-cpusets", default="", help='Optional JSON map of GPU->cpuset, e.g. \'{"0":"0-27"}\'')
    ap.add_argument("--unidoc-cpuset", default=None, help="Optional taskset cpuset for UniDoc")
    args = ap.parse_args()

    zips = sorted(glob.glob(os.path.join(args.zip_dir, "*.zip")))
    if not zips:
        sys.exit(f"No .zip files found in {args.zip_dir}")

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    if not gpus:
        ap.error("--gpus must specify at least one GPU")
    if args.max_staged < 1:
        ap.error("--max-staged must be at least 1")
    cpuset_map = {int(k): v for k, v in json.loads(args.gpu_cpusets).items()} if args.gpu_cpusets else {}
    slots = build_default_slots(gpus, args.chainsaw_workers, args.merizo_workers, cpuset_map)

    MultiGPUBatchRunner(
        zips=zips,
        out_dir=Path(args.out_dir),
        stage_root=Path(args.stage_root),
        slots=slots,
        max_staged=args.max_staged,
        unidoc_workers=args.unidoc_workers,
        unidoc_cpuset=args.unidoc_cpuset,
        gpu_batch=args.batch,
    ).run()


if __name__ == "__main__":
    main()
