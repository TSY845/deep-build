#!/usr/bin/env python3
"""Pure-CPU offline precompilation of ALL TileLang kernels for DSV4.1 A5 (EP8 & EP16+, Prefill & Decode).

Supports multi-process parallel compilation (`--workers N`) using isolated per-worker
`TILELANG_CACHE_DIR` staging directories merged deterministically into `--cache-dir`
to avoid concurrent `.staging` rename races while utilizing all CI CPU cores.

Covers 100% of TileLang kernels across DeepGEMM, FlashMLA KV, CandidateBlocks, TileKernels Quant & Engram:
  1. deep_gemm.tf32_hc_prenorm_gemm (mhc_mult=4, hidden=5120, bf16/fp32, block_num_tokens=64/128, all aic_cores)
  2. flashmla_kv (V41_FORMAT 528B, V41_FP4_FORMAT 288B, FP4_INDEX_KV_FORMAT 68B, page_rows=32/64/128):
     - store_kv_cache_tl
     - load_paged_kv_cache_tl (compact + 67584 + 131072 physical page strides for FP4, plus FP4_INDEX batch=1/4)
     - fused_norm_rope_hadamard_cast_store_kvcache_tl (return_norm=False/True, positions_dtype=int32/int64, all 3 row intervals)
  3. deepinfer_candidate_blocks:
     - candidate_block_max_tl (max_model_len=139264, block_size=8/16)
     - get_candidate_compact_lens_tl (topk_blocks=2048, block_size=8/16)
     - restore_candidate_indices_inplace_tl (topk_tokens=512, topk_blocks=2048, block_size=8/16, has_offset=False/True)
  4. tile_kernels.quant:
     - per_token_cast_kernel (hidden=5120, e4m3, k=32, round_sf=True, packed_ue8m0=True, tma_col_major=True/False)
     - norm_forward_kernel (hidden=1280/5120, e4m3, k=32, round_sf=True, packed_ue8m0=True, with_out_bf16=False/True)
  5. tile_kernels.engram:
     - engram_fused_weight_kernel (hidden=5120, hc_mult=4, bf16)
     - engram_gate_fwd_kernel (hidden=5120, hc_mult=4, eps=1e-20, clamp=1e-6, image_mask=True/False, inplace=False/True)
"""

import argparse
import builtins
from collections.abc import Callable
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from time import perf_counter
from types import ModuleType, SimpleNamespace


def _setup_offline_ascend(num_aicore: int) -> None:
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    _orig_exists = os.path.exists
    os.path.exists = lambda p: True if str(p) == "/dev/davinci_manager" else _orig_exists(p)

    from tilelang.ascend.target import _make_ascend_target
    from tilelang.backend.target import register_target_detector

    register_target_detector("ascend", lambda: _make_ascend_target(), override=True)

    import tile_kernels
    import tile_kernels.config as tk_cfg

    tk_cfg.is_ascend = lambda: True
    tk_cfg.get_device = lambda: "npu"
    tk_cfg._num_sms = num_aicore
    tk_cfg.get_device_num_sms = lambda: num_aicore
    if hasattr(tile_kernels, "is_ascend"):
        tile_kernels.is_ascend = lambda: True


def _load_flashmla_kv():
    import torch
    import flash_mla_ascend

    root = flash_mla_ascend.get_kv_kernels_dir()
    pkg = "vllm_ascend.models.deepseek_v41.flashmla_kv.kernels._kernels"
    upstream = "deepinfer.model_executor.layers.tilelang_ops"
    platform = SimpleNamespace(PLATFORM=SimpleNamespace(is_npu=True, fp8_sf_type=torch.int16))

    def _imports(name, globals=None, locals=None, fromlist=(), level=0):
        if not level and name == "deepinfer" and fromlist == ("PLATFORM",):
            return platform
        if not level and name in (upstream + ".common", upstream + ".cache_common"):
            return sys.modules[pkg + name[len(upstream) :]]
        return builtins.__import__(name, globals, locals, fromlist, level)

    for name, path in ((pkg, root), (pkg + ".asc", root / "asc")):
        m = ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m

    def _leaf(relative: str):
        leaf_name = f"{pkg}.{relative}"
        file = root.joinpath(*relative.split(".")).with_suffix(".py")
        data = file.read_bytes()
        if relative == "cache_common":
            data = data.split(b"\n@pytest.mark.parametrize", 1)[0].replace(b"import pytest\n", b"")
        spec = importlib.util.spec_from_file_location(leaf_name, file)
        mod = importlib.util.module_from_spec(spec)
        mod.__dict__["__builtins__"] = {**vars(builtins), "__import__": _imports}
        sys.modules[leaf_name] = mod
        exec(compile(data, str(file), "exec", dont_inherit=True), mod.__dict__)
        return mod

    _leaf("common")
    cache_common = _leaf("cache_common")
    _leaf("asc.kv_quant")
    store_kv_cache_tl = _leaf("asc.store_kv_cache").store_kv_cache_tl
    load_paged_kv_cache_tl = _leaf("asc.load_paged_kv_cache").load_paged_kv_cache_tl
    _leaf("asc.rstd_1ulp")
    fused_mod = _leaf("asc.fused_transform")
    orig_fused_jit = fused_mod._fused_norm_rope_hadamard_cast_store_kvcache_kernel

    def _compile_only_fused(*a, **kw):
        orig_fused_jit(*a, **kw)
        return lambda *args, **kwargs: None

    fused_mod._fused_norm_rope_hadamard_cast_store_kvcache_kernel = _compile_only_fused
    fused_store_tl = fused_mod.fused_norm_rope_hadamard_cast_store_kvcache_tl
    return cache_common, store_kv_cache_tl, load_paged_kv_cache_tl, fused_store_tl


def _load_candidate_blocks(candidate_blocks_py: Path):
    spec = importlib.util.spec_from_file_location("deepinfer_candidate_blocks", candidate_blocks_py)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_tasks(candidate_blocks_py: Path, *, num_aicore: int, num_vec: int) -> list[tuple[str, Callable[[], None]]]:
    """Build a deterministic flat list of (group_name, compile_fn) pairs across all 5 groups."""
    import torch
    from tilelang import language as T

    tasks: list[tuple[str, Callable[[], None]]] = []

    # 1. DeepGEMM tf32_hc_prenorm_gemm
    import deep_gemm as dg
    from deep_gemm.tilelang_ops.hc_prenorm import (
        get_config as hc_get_config,
        tf32_hc_prenorm_gemm_kernel,
    )

    dg._C.set_offline_device(
        soc_name="Ascend950DT_9582",
        npu_arch=3510,
        num_aicore_cores=num_aicore,
        num_vec_cores=num_vec,
    )
    hc_seen = set()
    for x_t_dtype, x_torch_dtype in ((T.bfloat16, torch.bfloat16), (T.float32, torch.float32)):
        for n_tok in (1, *range(64, 8193, 64)):
            for n_splits in (1, 2, 4, 8):
                cfg = hc_get_config(n_tok, n_splits, x_t_dtype)
                key = (cfg["block_num_tokens"], cfg["num_aic_cores"], n_splits, str(x_t_dtype))
                if key in hc_seen:
                    continue
                hc_seen.add(key)

                def _run_hc(nt=n_tok, ns=n_splits, xdt=x_torch_dtype, c=dict(cfg)):
                    with torch.device("meta"):
                        x = torch.empty((nt, 4 * 5120), dtype=xdt)
                        fn = torch.empty((24, 4 * 5120), dtype=torch.float32)
                        out_mul = torch.empty((ns, nt, 24), dtype=torch.float32)
                        sqrsum = torch.empty((ns, nt), dtype=torch.float32)
                        tf32_hc_prenorm_gemm_kernel.compile(x, fn, out_mul, sqrsum, **c)

                tasks.append(("tf32_hc_prenorm_gemm", _run_hc))

    # 2. FlashMLA KV (store, load, fused_norm_rope_write)
    cache_common, store_kv_cache_tl, load_paged_kv_cache_tl, fused_store_tl = _load_flashmla_kv()
    fmts = (cache_common.V41_FORMAT, cache_common.V41_FP4_FORMAT)
    for fmt in fmts:
        for page_rows in (64, 128):
            tasks.append(("flashmla_kv", lambda f=fmt, pr=page_rows: store_kv_cache_tl(f, pr)))

            compact_stride = page_rows * fmt.bytes_per_token
            # V41_FP4_FORMAT embeds physical page block stride via fp4_cache_kernel_kwargs:
            # 67584 (128 * 528B) for C1 shared pages and 131072 (128 KiB) for C2/unified pages.
            strides = (compact_stride, 67584, 131072) if fmt is cache_common.V41_FP4_FORMAT else (compact_stride,)
            for stride0 in strides:
                def _run_load(f=fmt, pr=page_rows, s0=stride0):
                    with torch.device("meta"):
                        dummy_cache = torch.empty_strided(
                            (4, pr, 1, f.bytes_per_token),
                            (s0, f.bytes_per_token, f.bytes_per_token, 1),
                            dtype=torch.uint8,
                        )
                        split_pr, parts = cache_common.split_kv_cache(dummy_cache, f)
                        kwargs = cache_common.fp4_cache_kernel_kwargs(parts) if f is cache_common.V41_FP4_FORMAT else {}
                        load_paged_kv_cache_tl(f, split_pr, **kwargs)

                tasks.append(("flashmla_kv", _run_load))

            for pos_dt_name, pos_dt in (("int32", torch.int32), ("int64", torch.int64)):
                for ret_norm in (False, True):
                    # Cover all 3 FP4 row intervals: <512 (1,3), 512..8191 (2,3), >=8192 (4,4)
                    for rows in (64, 1024, 8192):
                        def _run_fused(f=fmt, pr=page_rows, pdn=pos_dt_name, pdt=pos_dt, rn=ret_norm, r=rows):
                            with torch.device("meta"):
                                dummy_cache = torch.empty((4, pr, 1, f.bytes_per_token), dtype=torch.uint8)
                                launch = fused_store_tl(
                                    1,
                                    512,
                                    do_norm=True,
                                    norm_eps=1e-20,
                                    do_rope=True,
                                    rotary_dim=64,
                                    rope_offset=448,
                                    positions_dtype=pdn,
                                    is_neox=False,
                                    conjugate=False,
                                    do_hadamard=False,
                                    hadamard_scale=1.0,
                                    cast_fmt=f.quantized_dtype,
                                    num_per_channels=f.elements_per_sf,
                                    round_sf=f.sf_format != "e4m3",
                                    sf_format=f.sf_format,
                                    return_bf16=rn,
                                    bf16_stage="norm" if rn else "transform",
                                    return_quant=False,
                                    cache_layout=f,
                                    block_size=pr,
                                )
                                vals = torch.empty((r, 512), dtype=torch.bfloat16)
                                w = torch.empty((512,), dtype=torch.bfloat16)
                                pos = torch.empty((r,), dtype=pdt)
                                rope = torch.empty((139264, 64), dtype=torch.float32)
                                out_bf16 = torch.empty_like(vals) if rn else None
                                slots = torch.empty((r,), dtype=torch.int32)
                                launch(vals, w, pos, rope, None, out_bf16, None, None, dummy_cache[:, :, 0, :], slots)

                        tasks.append(("flashmla_kv", _run_fused))

    # FP4_INDEX_KV_FORMAT loader used by vLLM-Ascend PR #25663 contiguous C2 prefill gather_index()
    idx_fmt = cache_common.FP4_INDEX_KV_FORMAT
    for page_rows, batch in ((32, 1), (32, 4), (64, 1), (64, 4), (128, 1)):
        tasks.append(
            ("flashmla_kv", lambda f=idx_fmt, pr=page_rows, b=batch: load_paged_kv_cache_tl(f, pr, index_batch_size=b))
        )

    # 3. Candidate blocks (DeepInfer asc/candidate_blocks.py)
    cb = _load_candidate_blocks(candidate_blocks_py)
    for block_size in (8, 16):
        tasks.append(("candidate_blocks", lambda bs=block_size: cb.candidate_block_max_tl(139264, bs)))
        tasks.append(("candidate_blocks", lambda bs=block_size: cb.get_candidate_compact_lens_tl(2048, bs)))
        for has_offset in (False, True):
            tasks.append(
                ("candidate_blocks", lambda bs=block_size, ho=has_offset: cb.restore_candidate_indices_inplace_tl(512, 2048, bs, ho))
            )

    # 4. TileKernels Quant (per_token_cast + norm_forward_and_per_token_cast)
    from tile_kernels.quant.common import get_cast_input_and_config, get_cast_output_config
    from tile_kernels.quant.norm_forward_asc import get_norm_forward_kernel_asc
    from tile_kernels.quant.per_token_cast_asc import get_per_token_cast_kernel_asc

    for tma_col in (True, False):
        def _run_cast(tc=tma_col):
            with torch.device("meta"):
                x5120 = torch.empty((64, 5120), dtype=torch.bfloat16)
                _, _, in_cfg = get_cast_input_and_config(x5120, None)
                out_cfg = get_cast_output_config("e4m3", (1, 32), tc, True, True, False)
                get_per_token_cast_kernel_asc(
                    hidden=5120,
                    token_stride=5120,
                    in_config=in_cfg,
                    out_config=out_cfg,
                    sf_only=False,
                    cast_only=False,
                    small_batch=False,
                    stochastic_cast=False,
                    num_vec_cores=num_vec,
                )

        tasks.append(("tile_kernels_quant", _run_cast))

    for hidden in (1280, 5120):
        for with_out_bf16 in (False, True):
            def _run_norm(h=hidden, wob=with_out_bf16):
                with torch.device("meta"):
                    out_cfg_row = get_cast_output_config("e4m3", (1, 32), False, True, True)
                    get_norm_forward_kernel_asc(
                        hidden=h,
                        rms_group_size=h,
                        with_weight=True,
                        with_residual=False,
                        eps=1e-20,
                        out_scale=1.0,
                        x_dtype=T.bfloat16,
                        weight_dtype=T.bfloat16,
                        out_config=out_cfg_row,
                        with_out_bf16=wob,
                        with_rstd=False,
                        num_vec_cores=num_vec,
                    )

            tasks.append(("tile_kernels_quant", _run_norm))

    # 5. TileKernels Engram (fused_weight + engram_gate_fwd)
    from tile_kernels.engram.engram_fused_weight_asc import get_engram_fused_weight_kernel_asc
    from tile_kernels.engram.engram_gate_fwd_asc import get_engram_gate_fwd_kernel_asc

    tasks.append(
        ("tile_kernels_engram", lambda: get_engram_fused_weight_kernel_asc(5120, 4, dtype=T.bfloat16, num_vec_cores=num_vec))
    )
    for has_mask in (True, False):
        for inplace in (False, True):
            tasks.append(
                (
                    "tile_kernels_engram",
                    lambda hm=has_mask, ip=inplace: get_engram_gate_fwd_kernel_asc(
                        5120,
                        1e-20,
                        5120**-0.5,
                        1e-6,
                        4,
                        False,
                        hm,
                        False,
                        T.bfloat16,
                        T.bfloat16,
                        inplace=ip,
                        num_vec_cores=num_vec,
                    ),
                )
            )

    return tasks


def _run_shard(
    candidate_blocks_py: Path,
    *,
    num_aicore: int,
    num_vec: int,
    worker_index: int,
    num_workers: int,
) -> dict[str, int]:
    tasks = _build_tasks(candidate_blocks_py, num_aicore=num_aicore, num_vec=num_vec)
    counts: dict[str, int] = {}
    my_tasks = [(idx, grp, fn) for idx, (grp, fn) in enumerate(tasks) if idx % num_workers == worker_index]
    for _, grp, fn in my_tasks:
        fn()
        counts[grp] = counts.get(grp, 0) + 1
    return counts


def _merge_worker_cache(worker_cache: Path, dst_cache: Path) -> None:
    """Merge a content-addressed TileLang worker cache into dst_cache atomically, skipping .staging dirs."""
    pid = os.getpid()
    for ver_dir in sorted(worker_cache.iterdir()):
        if not ver_dir.is_dir() or ver_dir.name == ".staging":
            continue
        dst_ver = dst_cache / ver_dir.name
        dst_ver.mkdir(parents=True, exist_ok=True)
        for sub_rel in ("ascend-binaries", "linux-aarch64/kernels"):
            src_sub = ver_dir / sub_rel
            if not src_sub.is_dir():
                continue
            dst_sub = dst_ver / sub_rel
            dst_sub.mkdir(parents=True, exist_ok=True)
            for item in sorted(src_sub.iterdir()):
                if item.name == ".staging":
                    continue
                target = dst_sub / item.name
                if target.exists():
                    if target.is_dir() and any(target.iterdir()):
                        continue
                    if target.is_file() and target.stat().st_size > 0:
                        continue
                    if target.is_dir():
                        shutil.rmtree(target)
                    else:
                        target.unlink()
                staged = dst_sub / f".merge_{pid}_{item.name}"
                if staged.exists():
                    shutil.rmtree(staged) if staged.is_dir() else staged.unlink()
                if item.is_dir():
                    shutil.copytree(item, staged)
                else:
                    shutil.copy2(item, staged)
                os.replace(staged, target)


def _run_parallel(
    args: argparse.Namespace,
    cache_dir: Path,
    candidate_blocks_py: Path,
    workers: int,
    *,
    num_aicore: int,
    num_vec: int,
) -> dict[str, int]:
    with tempfile.TemporaryDirectory(prefix="tl-parallel-") as tmp_root:
        tmp_path = Path(tmp_root)
        procs: list[tuple[int, subprocess.Popen, Path, Path, Path]] = []
        for idx in range(workers):
            w_cache = tmp_path / f"worker_{idx}"
            w_dg = tmp_path / f"dg_{idx}"
            w_counts = tmp_path / f"counts_{idx}.json"
            w_log = tmp_path / f"worker_{idx}.log"
            w_cache.mkdir(parents=True, exist_ok=True)
            w_dg.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["TILELANG_CACHE_DIR"] = str(w_cache)
            env["DG_JIT_CACHE_DIR"] = str(w_dg)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--cache-dir",
                str(w_cache),
                "--deepinfer-src",
                str(args.deepinfer_src.resolve()),
                "--num-aicore",
                str(num_aicore),
                "--num-vec",
                str(num_vec),
                "--worker-index",
                str(idx),
                "--num-workers",
                str(workers),
                "--worker-counts-out",
                str(w_counts),
            ]
            log_fh = w_log.open("wb")
            proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT)
            log_fh.close()
            procs.append((idx, proc, w_cache, w_counts, w_log))

        failed: list[tuple[int, int, Path]] = []
        for idx, proc, _, _, w_log in procs:
            rc = proc.wait()
            if rc != 0:
                failed.append((idx, rc, w_log))

        if failed:
            for idx, rc, w_log in failed:
                tail = w_log.read_text(encoding="utf-8", errors="replace")[-4000:]
                print(f"[ERR] TileLang worker {idx} exited with code {rc}:\n{tail}", file=sys.stderr, flush=True)
            raise RuntimeError(f"{len(failed)} TileLang worker(s) failed")

        merged_counts: dict[str, int] = {}
        for _, _, w_cache, w_counts, _ in procs:
            _merge_worker_cache(w_cache, cache_dir)
            part = json.loads(w_counts.read_text(encoding="utf-8"))
            for grp, cnt in part.items():
                merged_counts[grp] = merged_counts.get(grp, 0) + cnt
        return merged_counts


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
    p.add_argument("--deepinfer-src", type=Path, required=True, help="Path to DeepInfer checkout")
    p.add_argument("--tarball", type=Path, default=None)
    p.add_argument("--num-aicore", type=int, default=32)
    p.add_argument("--num-vec", type=int, default=64)
    p.add_argument(
        "--core-configs",
        default="32:64,36:72",
        help="Comma-separated aicore:vec_core pairs to precompile into the same cache (e.g. '32:64,36:72')",
    )
    p.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 16))
    p.add_argument("--worker-index", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--num-workers", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--worker-counts-out", type=Path, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    candidate_blocks_py = (
        args.deepinfer_src.resolve() / "deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py"
    )
    if not candidate_blocks_py.is_file():
        raise FileNotFoundError(f"Missing candidate_blocks.py at {candidate_blocks_py}")

    cache_dir = args.cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Worker subprocess mode: compile assigned shard into isolated cache_dir and exit.
    if args.worker_index is not None:
        os.environ["TILELANG_CACHE_DIR"] = str(cache_dir)
        _setup_offline_ascend(args.num_aicore)
        part_counts = _run_shard(
            candidate_blocks_py,
            num_aicore=args.num_aicore,
            num_vec=args.num_vec,
            worker_index=args.worker_index,
            num_workers=args.num_workers,
        )
        if args.worker_counts_out is not None:
            args.worker_counts_out.write_text(json.dumps(part_counts), encoding="utf-8")
        return 0

    core_configs = _parse_core_configs(args.core_configs, args.num_aicore, args.num_vec)
    workers = max(1, args.workers)
    started = perf_counter()
    counts: dict[str, int] = {}
    for aic, vec in core_configs:
        print(
            f"Precompiling DSV4.1 TileLang kernels for ({aic} AICore / {vec} VecCore) into {cache_dir} (workers={workers})...",
            flush=True,
        )
        if workers == 1:
            os.environ["TILELANG_CACHE_DIR"] = str(cache_dir)
            dg_tmp = Path("/tmp/dg_tilelang_dummy")
            dg_tmp.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("DG_JIT_CACHE_DIR", str(dg_tmp))
            _setup_offline_ascend(aic)
            part = _run_shard(
                candidate_blocks_py,
                num_aicore=aic,
                num_vec=vec,
                worker_index=0,
                num_workers=1,
            )
        else:
            part = _run_parallel(args, cache_dir, candidate_blocks_py, workers, num_aicore=aic, num_vec=vec)
        for grp, cnt in part.items():
            counts[grp] = counts.get(grp, 0) + cnt
    elapsed = perf_counter() - started

    import tilelang

    kernel_dirs = sorted(p.name for p in cache_dir.glob("*/linux-aarch64/kernels/*") if p.is_dir())
    aibins = sorted(p.name for p in cache_dir.glob("*/ascend-binaries/*/*.aibin"))
    if not aibins or not kernel_dirs or len(aibins) > len(kernel_dirs):
        raise RuntimeError(
            f"TileLang cache mismatch after merge: {len(kernel_dirs)} kernel dirs vs {len(aibins)} .aibin files"
        )
    manifest = {
        "tilelang_version": tilelang.__version__,
        "num_aicore": core_configs[0][0],
        "num_vec": core_configs[0][1],
        "core_configs": [[aic, vec] for aic, vec in core_configs],
        "workers": workers,
        "kernel_dir_count": len(kernel_dirs),
        "aibin_count": len(aibins),
        "compiled_groups": counts,
        "elapsed_s": round(elapsed, 2),
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"TileLang precompilation complete in {elapsed:.2f}s ({workers} workers): "
        f"{len(kernel_dirs)} kernel dirs, {len(aibins)} .aibin binaries ({counts})",
        flush=True,
    )

    if args.tarball is not None:
        tarball = args.tarball.resolve()
        tarball.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tarball, "w:gz") as tf:
            for item in sorted(cache_dir.iterdir()):
                if item.name == ".staging":
                    continue
                tf.add(item, arcname=item.name)
        print(f"Packed TileLang cache into {tarball} ({tarball.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
