#!/usr/bin/env python3
"""Pure-CPU offline precompilation of DeepEP-Ascend Engram fetch kernels for DSV4.1 A5 (Prefill EP8 & Decode EP16/32/64/128)."""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from time import perf_counter

ENGRAM_NUM_EMBEDDINGS = (384006168, 384016682)
ENGRAM_HEAD_DIM = 256
ENGRAM_ENTRIES_PER_TOKEN = 24  # (engram_max_ngram_size - 1) * engram_n_heads = 3 * 8
ENGRAM_DP_MAX_TOKENS = {
    # Prefill DP8 with DeepEP host-storage offload (up to 32768), plus Decode EDP row-sharding (incl. 384 DSpark k=5)
    8: (256, 384, 512, 1024, 2048, 4096, 5120, 8192, 16384, 32768),
    16: (256, 384, 512, 1024, 2048),
    32: (256, 384, 512, 1024, 2048),
    64: (256, 384, 512, 1024, 2048),
    128: (256, 384, 512, 1024, 2048),
}
SCALEUP_RANKS = (8, 16, 32, 64, 128)


def _part_entries(dp_size: int) -> list[int]:
    alignment = math.lcm(256, dp_size)
    return [math.ceil(n / alignment) * alignment // dp_size for n in ENGRAM_NUM_EMBEDDINGS]


def _run_worker(args: argparse.Namespace) -> int:
    os.environ["EP_JIT_CACHE_DIR"] = str(args.cache_dir.resolve())
    os.environ["EP_JIT_DRY_RUN"] = "1"
    os.environ["EP_JIT_COMPILE_THREADS"] = str(args.workers)
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

    import deep_ep

    deep_ep._C.set_offline_device(
        soc_name=args.soc_name,
        npu_arch=args.npu_arch,
        num_aicore_cores=args.num_aicore,
        num_vec_cores=args.num_vec,
        num_ubuf_bytes=248 * 1024,
    )
    deep_ep._C.set_npu_arch(args.npu_arch)
    deep_ep._C.set_num_vec_cores(args.num_vec)

    engram_count = 0
    barrier_count = 0
    for dp_size, max_toks_list in ENGRAM_DP_MAX_TOKENS.items():
        entries = _part_entries(dp_size)
        for scaleup in SCALEUP_RANKS:
            if scaleup > dp_size:
                continue
            # Barrier kernels invoked during EngramBuffer.set_config()
            scaleout_jetties = 0 if scaleup == dp_size else args.num_vec
            for seq in (True, False):
                deep_ep._C.compile_barrier_offline(
                    num_ranks=dp_size,
                    num_scaleup_ranks=scaleup,
                    num_scaleup_jetties=args.num_vec,
                    num_scaleout_jetties=scaleout_jetties,
                    sequential=seq,
                    num_timeout_cycles=100000000000,
                    wait_completion=False,
                )
                barrier_count += 1
            # FP8 MX (256B hidden, 4 sf packs) + BF16 (512B hidden, 0 sf packs)
            for hidden_bytes, sf_packs in ((ENGRAM_HEAD_DIM, ENGRAM_HEAD_DIM // 64), (ENGRAM_HEAD_DIM * 2, 0)):
                for max_toks in max_toks_list:
                    for host_storage in (False, True) if scaleup == dp_size else (False,):
                        deep_ep._C.compile_engram_fetch_offline(
                            num_entries_per_layer=entries,
                            num_scaleup_ranks=scaleup,
                            num_hidden_bytes=hidden_bytes,
                            num_sf_packs=sf_packs,
                            num_entries_per_token=ENGRAM_ENTRIES_PER_TOKEN,
                            num_max_tokens=max_toks,
                            num_ub_bytes=248 * 1024,
                            num_vec_cores=args.num_vec,
                            host_storage=host_storage,
                        )
                        engram_count += 1
    print(
        f"Queued {engram_count} engram_fetch + {barrier_count} barrier shapes; "
        f"waiting for {args.workers} precompiler threads...",
        flush=True,
    )
    # Process exit destroys DeepJIT Precompiler, joining all worker threads cleanly.
    return 0


def _parse_core_configs(spec: str | None, default_aic: int, default_vec: int) -> list[tuple[int, int]]:
    if not spec:
        return [(default_aic, default_vec)]
    configs: list[tuple[int, int]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        aic_s, vec_s = item.split(":", 1)
        configs.append((int(aic_s), int(vec_s)))
    if not configs:
        raise ValueError(f"Empty --core-configs: {spec!r}")
    return configs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--tarball", type=Path, default=None)
    p.add_argument("--soc-name", default="Ascend950DT_9582")
    p.add_argument("--npu-arch", type=int, default=3510)
    p.add_argument("--num-aicore", type=int, default=32)
    p.add_argument("--num-vec", type=int, default=64)
    p.add_argument(
        "--core-configs",
        default="32:64,36:72",
        help="Comma-separated aicore:vec_core pairs to precompile into the same cache (e.g. '32:64,36:72')",
    )
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()

    cache_dir = args.cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        return _run_worker(args)

    core_configs = _parse_core_configs(args.core_configs, args.num_aicore, args.num_vec)
    started = perf_counter()
    env = os.environ.copy()
    env["EP_JIT_CACHE_DIR"] = str(cache_dir)
    env["EP_JIT_DRY_RUN"] = "1"
    env["EP_JIT_COMPILE_THREADS"] = str(args.workers)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    for aic, vec in core_configs:
        print(f"Precompiling DeepEP kernels for ({aic} AICore / {vec} VecCore)...", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--cache-dir", str(cache_dir),
                "--soc-name", args.soc_name,
                "--npu-arch", str(args.npu_arch),
                "--num-aicore", str(aic),
                "--num-vec", str(vec),
                "--workers", str(args.workers),
            ],
            env=env,
            check=True,
        )

    expected_engram = sum(
        len(max_toks_list) * 2 * (2 if scaleup == dp_size else 1)
        for dp_size, max_toks_list in ENGRAM_DP_MAX_TOKENS.items()
        for scaleup in SCALEUP_RANKS
        if scaleup <= dp_size
    )
    expected_barrier = sum(
        2
        for dp_size in ENGRAM_DP_MAX_TOKENS
        for scaleup in SCALEUP_RANKS
        if scaleup <= dp_size
    )
    expected_per_cfg = expected_engram + expected_barrier
    kernels = sorted(p.parent.name for p in cache_dir.glob("cache/*/.committed"))
    if len(kernels) < expected_per_cfg:
        raise RuntimeError(f"Expected at least {expected_per_cfg} committed DeepEP kernels in {cache_dir}, found {len(kernels)}")
    for name in kernels:
        ko = cache_dir / "cache" / name / "kernel.o"
        if not ko.is_file() or ko.stat().st_size == 0:
            raise RuntimeError(f"Invalid DeepEP kernel binary: {ko}")

    import deep_ep

    manifest = {
        "soc_name": args.soc_name,
        "npu_arch": f"dav-{args.npu_arch}",
        "num_aicore_cores": core_configs[0][0],
        "num_vec_cores": core_configs[0][1],
        "core_configs": [[aic, vec] for aic, vec in core_configs],
        "deep_ep_version": deep_ep.__version__,
        "covered_dp_sizes": sorted(ENGRAM_DP_MAX_TOKENS.keys()),
        "kernel_count": len(kernels),
        "kernels": kernels,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp_dir = cache_dir / "tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    print(f"Compiled {len(kernels)} DeepEP kernels in {perf_counter() - started:.2f}s", flush=True)

    if args.tarball is not None:
        tarball = args.tarball.resolve()
        tarball.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tarball, "w:gz") as tf:
            tf.add(cache_dir / "manifest.json", arcname="manifest.json")
            tf.add(cache_dir / "cache", arcname="cache")
        print(f"Packed {len(kernels)} DeepEP kernels into {tarball} ({tarball.stat().st_size / 1024:.1f} KiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
