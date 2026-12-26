#!/usr/bin/env python3
"""Pure-CPU offline precompilation of DeepGEMM Ascend kernels for DSV4.1 A5 (EP8/16/32/64/128, Prefill & Decode).

Covers shapes across all 6 PRs (#24151, #24148, #24606, #24599, #24480, #24482):
  - PR #24599: FlashMLA input projections (C2 & QKV 1..1024 + 1040..32768 step 16, TransformSF,
               WoA/WoB 16..256 single-tile + >256 multi-tile up to 1024+)
  - PR #24480: Replicated BF16 LMHead (vocab=129280, hidden=5120, rows=1..1024 + 1040..32768 step 16)
  - PR #24151: BF16 MegaMHC (+ FP8 routed, FP8 GEMM, FP4-only, and FP4+FP8 scale_alg=0 handoff, 1..1024 + prefill buckets)
  - PR #24148: BF16 MegaGate (1..1024 + 1040..32768 step 16, with/without image_bias & fix_route) & FP8xFP4/FP4xFP4 MegaMoE
               (Target 384e/top6 + EP8 EPLB 400e/416e/top6 + DSpark 128e/top3 standalone & shared_base,
                EP8/16/32/64/128, max_tokens 256..32768, low_latency True/False)
  - PR #24482: Non-paged MQA (FP4/FP8) + C1/C2 Paged MQA & Paged Sparse MQA (page=64/128,
               page_stride=67584/36864/18432/compact, blk=8/16, tokens=1/4/8/16/32/64, FP4/FP8, FIRST/REUSE)
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

HIDDEN_SIZE = 5120
VOCAB_SIZE = 129280
HC_ROUTES = 4
HC_ITERS = 20
MOE_INTERMEDIATE = 2304
TARGET_MOE = (384, 6, 1)
EPLB_16_TARGET_MOE = (400, 6, 1)  # 384 + 16 redundant experts (EP8 Prefill EPLB recipe)
EPLB_TARGET_MOE = (416, 6, 1)  # 384 + 32 redundant experts (EP8 Prefill EPLB)
DSPARK_MOE = (128, 3, 1)
INDEX_HEADS = 32
INDEX_HEAD_DIM = 128

PREFILL_MAX_ROWS = 32768
Q_A_WIDTH = 1280
SWA_KV_WIDTH = 512
MX_GROUP_SIZE = 32
WO_TILE_ROWS = 16
WO_SINGLE_TILE_MAX_ROWS = 256
WO_MAX_ROWS = 1024

PREFILL_ROW_STEP = 16
PREFILL_ROWS = tuple(range(1024 + PREFILL_ROW_STEP, PREFILL_MAX_ROWS + 1, PREFILL_ROW_STEP))
# Full dense sweep of 1..1024 + step-16 prefill sweep up to 32768 (matches full 1..32768 heuristic set)
GEMM_ROWS = tuple(range(1, 1025)) + PREFILL_ROWS

# Full dense sweep of 1..1024 + discrete MegaMHC prefill buckets (covers all 75 unique templates)
MHC_ROWS = tuple(range(1, 1025)) + (1025, 1536, 1537, 2048, 2049, 3072, 3073, 4096, 4097, 8192, 8193, 16384)
GATE_ROWS = GEMM_ROWS
LMHEAD_ROWS = GEMM_ROWS
MOE_RANK_MAX_TOKENS = {
    # Prefill (EP8, up to 32768 incl. 5120 PD profile) + Decode (EP8/16/32/64/128, incl. 384 DSpark k=5)
    8: (256, 384, 512, 1024, 2048, 4096, 5120, 8192, 16384, 32768),
    16: (256, 384, 512, 1024, 2048),
    32: (256, 384, 512, 1024, 2048),
    64: (256, 384, 512, 1024, 2048),
    128: (256, 384, 512, 1024, 2048),
}


def _build_projection_tasks(dg):
    tasks = []
    chunk = 256
    for i in range(0, len(GEMM_ROWS), chunk):
        sub_rows = GEMM_ROWS[i : i + chunk]

        def _c2(rows_list=sub_rows):
            with torch.device("meta"):
                weight = torch.empty((2 * SWA_KV_WIDTH, HIDDEN_SIZE), dtype=torch.bfloat16)
                for rows in rows_list:
                    src = torch.empty((rows, HIDDEN_SIZE), dtype=torch.bfloat16)
                    out = torch.empty((rows, 2 * SWA_KV_WIDTH), dtype=torch.float32)
                    dg.bf16_gemm_nt(src, weight, out)

        tasks.append((f"PR24599:C2[{sub_rows[0]}..{sub_rows[-1]}]", _c2))

    width = Q_A_WIDTH + SWA_KV_WIDTH
    scale_cols = HIDDEN_SIZE // (2 * MX_GROUP_SIZE)
    for i in range(0, len(GEMM_ROWS), chunk):
        sub_rows = GEMM_ROWS[i : i + chunk]

        def _qkv(rows_list=sub_rows):
            with torch.device("meta"):
                weight = torch.empty((width, HIDDEN_SIZE), dtype=torch.float8_e4m3fn)
                weight_scale = torch.empty_strided((width, scale_cols), (1, width), dtype=torch.int16)
                for rows in rows_list:
                    src = torch.empty((rows, HIDDEN_SIZE), dtype=torch.float8_e4m3fn)
                    scale = torch.empty_strided((rows, scale_cols), (1, rows), dtype=torch.int16)
                    out = torch.empty((rows, width), dtype=torch.bfloat16)
                    dg.fp8_fp4_gemm_nt((src, scale), (weight, weight_scale), out, recipe=(1, 1, MX_GROUP_SIZE))

        tasks.append((f"PR24599:QKV[{sub_rows[0]}..{sub_rows[-1]}]", _qkv))

    # TransformSF kernels invoked by fp8_fp4_gemm_nt when activation SF is TMA-padded (stride(-1) > rows) or K-major
    def _transform_sf():
        with torch.device("meta"):
            # Major::MN with non-compact stride: stride_bytes <= 32 (NORMAL_FIRST_VICTIM) and > 32 (NOTALLOC_KEEP)
            for rows, stride_col in ((4, 8), (32, 36)):
                sf_mn = torch.empty_strided((rows, scale_cols), (1, stride_col), dtype=torch.int16)
                dg.transform_sf_into_required_layout(sf_mn, rows, HIDDEN_SIZE, (1, 1, MX_GROUP_SIZE), is_sfa=True)
            # Major::K contiguous int16 SF
            sf_k = torch.empty((32, scale_cols), dtype=torch.int16)
            dg.transform_sf_into_required_layout(sf_k, 32, HIDDEN_SIZE, (1, 1, MX_GROUP_SIZE), is_sfa=True)

    tasks.append(("PR24599:TransformSF", _transform_sf))

    # DeepGEMM instantiates v41f_wv_o_proj_kernel<min(aligned(m, 16), 256), m <= block_m>:
    # 16 single-tile kernels (16..256, true) plus 1 multi-tile kernel (256, false) covering all m > 256 (e.g. 257..1024+).
    wo_rows = (*range(WO_TILE_ROWS, WO_SINGLE_TILE_MAX_ROWS + 1, WO_TILE_ROWS), WO_MAX_ROWS)
    for rows in wo_rows:
        def _wo(r=rows):
            with torch.device("meta"):
                wa = (
                    torch.empty((8, 1024, 4096), dtype=torch.float8_e4m3fn),
                    torch.empty((8, 64, 1024), dtype=torch.int16).transpose(1, 2),
                )
                wb = (
                    torch.empty((HIDDEN_SIZE, 8192), dtype=torch.float8_e4m3fn),
                    torch.empty((128, HIDDEN_SIZE), dtype=torch.int16).T,
                )
                x = (
                    torch.empty((r, 8, 4096), dtype=torch.float8_e4m3fn),
                    torch.empty((8, 64, r), dtype=torch.int16).permute(2, 0, 1),
                )
                dg.experimental.v41f_wv_o_proj(x, wa, wb, torch.empty((r, HIDDEN_SIZE), dtype=torch.bfloat16))

        tasks.append((f"PR24599:Wo[{rows}]", _wo))
    return tasks


def _build_lmhead_tasks(dg):
    tasks = []
    chunk = 256
    for i in range(0, len(LMHEAD_ROWS), chunk):
        sub_rows = LMHEAD_ROWS[i : i + chunk]

        def _lmhead(rows_list=sub_rows):
            with torch.device("meta"):
                weight = torch.empty((VOCAB_SIZE, HIDDEN_SIZE), dtype=torch.bfloat16)
                for rows in rows_list:
                    x = torch.empty((rows, HIDDEN_SIZE), dtype=torch.bfloat16)
                    out = torch.empty((rows, VOCAB_SIZE), dtype=torch.bfloat16)
                    dg.bf16_gemm_nt(x, weight, out)

        tasks.append((f"PR24480:LMHead[{sub_rows[0]}..{sub_rows[-1]}]", _lmhead))
    return tasks


def _build_mega_mhc_tasks(dg):
    tasks = []
    chunk = 64
    for mode in ("bf16", "fp8_routed", "fp8_gemm", "fp4_only", "fp4_fp8_routed_alg0"):
        for i in range(0, len(MHC_ROWS), chunk):
            sub_rows = MHC_ROWS[i : i + chunk]

            def _mhc_batch(rows_list=sub_rows, m=mode):
                with torch.device("meta"):
                    proj = torch.empty((HC_ROUTES * (HC_ROUTES + 2), HC_ROUTES * HIDDEN_SIZE), dtype=torch.float32)
                    scale = torch.empty((3,), dtype=torch.float32)
                    base = torch.empty((HC_ROUTES * (HC_ROUTES + 2),), dtype=torch.float32)
                    gamma = torch.empty((HIDDEN_SIZE,), dtype=torch.bfloat16)
                    for r in rows_list:
                        x = torch.empty((r, HIDDEN_SIZE), dtype=torch.bfloat16)
                        res = torch.empty((r, HC_ROUTES, HIDDEN_SIZE), dtype=torch.bfloat16)
                        pre = torch.empty((r, HC_ROUTES, 1), dtype=torch.float32)
                        post = torch.empty((r, HC_ROUTES, 1), dtype=torch.float32)
                        comb = torch.empty((r, HC_ROUTES, HC_ROUTES), dtype=torch.float32)
                        new_res = torch.empty_like(res)
                        new_pre = torch.empty_like(pre)
                        new_post = torch.empty_like(post)
                        new_comb = torch.empty_like(comb)
                        y_bf16 = torch.empty_like(x)
                        has_fp8 = m in ("fp8_routed", "fp8_gemm", "fp4_fp8_routed_alg0")
                        has_fp4 = m in ("fp4_only", "fp4_fp8_routed_alg0")
                        y_fp8 = torch.empty((r, HIDDEN_SIZE), dtype=torch.float8_e4m3fn) if has_fp8 else None
                        y_routed_sf = (
                            torch.empty((r, HIDDEN_SIZE // 64), dtype=torch.int16)
                            if m in ("fp8_routed", "fp4_fp8_routed_alg0")
                            else None
                        )
                        if m == "fp8_gemm":
                            col_stride = ((r + 3) // 4) * 4
                            y_gemm_sf = torch.empty_strided((r, HIDDEN_SIZE // 64), (1, col_stride), dtype=torch.int16)
                        else:
                            y_gemm_sf = None
                        extra = {}
                        if has_fp4:
                            extra["y_fp4"] = torch.empty((r, HIDDEN_SIZE // 2), dtype=torch.int8)
                            extra["y_fp4_routed_sf"] = torch.empty((r, HIDDEN_SIZE // 64), dtype=torch.int16)
                        if m == "fp4_fp8_routed_alg0":
                            extra["fp8_scale_alg"] = 0
                        dg.mega_mhc(
                            x, res, pre, post, comb, proj, scale, base, HC_ROUTES,
                            1e-20, 1e-6, 2.0, 1e-6, HC_ITERS, gamma, 1e-20, 1.0,
                            new_res, new_pre, new_post, new_comb,
                            y_bf16=y_bf16, y_fp8=y_fp8, y_routed_sf=y_routed_sf, y_gemm_sf=y_gemm_sf,
                            **extra,
                        )

            tasks.append((f"PR24151:MegaMHC[{mode},{sub_rows[0]}..{sub_rows[-1]}]", _mhc_batch))
    return tasks


def _build_mega_gate_and_moe_tasks(dg):
    tasks = []
    chunk = 64
    for tag, (experts, topk, _shared) in (("target", TARGET_MOE), ("dspark", DSPARK_MOE)):
        # Cover text-only (fr=0, img=0), multimodal bias_vl (fr=0, img=1), and fixed-routing (fr=1, img=0)
        for fix_route, has_image_bias in ((False, False), (False, True), (True, False)):
            for i in range(0, len(GATE_ROWS), chunk):
                sub_rows = GATE_ROWS[i : i + chunk]

                def _gate_batch(e=experts, k=topk, rows_list=sub_rows, fr=fix_route, img=has_image_bias):
                    with torch.device("meta"):
                        w = torch.empty((e, HIDDEN_SIZE), dtype=torch.bfloat16)
                        bias = torch.empty((e,), dtype=torch.float32)
                        image_bias = torch.empty((e,), dtype=torch.float32) if img else None
                        for r in rows_list:
                            x = torch.empty((r, HIDDEN_SIZE), dtype=torch.bfloat16)
                            image_mask = torch.empty((r,), dtype=torch.bool) if img else None
                            fix_mask = torch.empty((r,), dtype=torch.bool) if fr else None
                            unmapped = torch.empty((r, k), dtype=torch.int64) if fr else None
                            out_idx = torch.empty((r, k), dtype=torch.int64)
                            out_w = torch.empty((r, k), dtype=torch.float32)
                            dg.bf16_mega_gate(
                                x, w, k, False, 0, 1.5, 0, "sqrtsoftplus",
                                None, bias, image_bias, image_mask, fix_mask, None, None, unmapped, None,
                                (out_idx, out_w),
                            )

                tasks.append(
                    (f"PR24148:MegaGate[{tag},fr={int(fix_route)},img={int(has_image_bias)},{sub_rows[0]}..{sub_rows[-1]}]", _gate_batch)
                )

    # MegaMoE: Target (standalone) + DSpark (standalone AND shared_base with Target!),
    # plus EP8 EPLB (+32 redundant experts -> 416) and its matching DSpark shared_base.
    for ranks, max_toks_list in MOE_RANK_MAX_TOKENS.items():
        moe_specs = [
            ("target", TARGET_MOE, (0, 0)),
            ("dspark", DSPARK_MOE, (0, 0)),
            ("dspark_shared", DSPARK_MOE, TARGET_MOE[:2]),
        ]
        if ranks == 8:
            moe_specs.extend(
                [
                    ("target_400", EPLB_16_TARGET_MOE, (0, 0)),
                    ("dspark_shared_400", DSPARK_MOE, EPLB_16_TARGET_MOE[:2]),
                    ("target_416", EPLB_TARGET_MOE, (0, 0)),
                    ("dspark_shared_416", DSPARK_MOE, EPLB_TARGET_MOE[:2]),
                ]
            )
        for tag, (experts, topk, shared), (base_e, base_k) in moe_specs:
            for max_toks in max_toks_list:
                # low_latency=True is only selected for capacity <= 4096 in vLLM/DeepGEMM
                ll_modes = (True, False) if max_toks <= 4096 else (False,)
                for ll in ll_modes:
                    for mma_type in ("fp8xfp4", "fp4xfp4"):
                        def _moe(
                            rnk=ranks,
                            e=experts,
                            mt=max_toks,
                            k=topk,
                            sh=shared,
                            low_lat=ll,
                            be=base_e,
                            bk=base_k,
                            mm=mma_type,
                        ):
                            dg._C.compile_mega_moe_offline(
                                num_ranks=rnk,
                                num_experts=e,
                                num_max_tokens_per_rank=mt,
                                num_topk=k,
                                hidden=HIDDEN_SIZE,
                                intermediate_hidden=MOE_INTERMEDIATE,
                                num_shared_experts=sh,
                                y_is_fp32=False,
                                has_rms_weight=False,
                                low_latency=low_lat,
                                base_num_experts=be,
                                base_num_topk=bk,
                                mma_type=mm,
                            )

                        tasks.append((f"PR24148:MegaMoE[{tag},ep={ranks},mt={max_toks},ll={int(ll)},{mma_type}]", _moe))
    return tasks


def _build_mqa_tasks(dg):
    tasks = []

    def _dense_mqa():
        with torch.device("meta"):
            q_tokens = 64
            kv_tokens = 512
            weights = torch.empty((q_tokens, INDEX_HEADS), dtype=torch.bfloat16)
            cu_start = torch.empty((q_tokens,), dtype=torch.int32)
            cu_end = torch.empty((q_tokens,), dtype=torch.int32)
            sf_cols = INDEX_HEAD_DIM // 64
            q_sf = torch.empty_strided(
                (q_tokens * INDEX_HEADS, sf_cols), (1, q_tokens * INDEX_HEADS), dtype=torch.int16
            )
            kv_sf = torch.empty_strided((kv_tokens, sf_cols), (1, kv_tokens), dtype=torch.int16)
            for qk_dtype, q_dim in (
                (torch.int8, INDEX_HEAD_DIM // 2),
                (torch.float8_e4m3fn, INDEX_HEAD_DIM),
            ):
                q = torch.empty((q_tokens, INDEX_HEADS, q_dim), dtype=qk_dtype)
                kv = torch.empty((kv_tokens, q_dim), dtype=qk_dtype)
                dg.fp8_fp4_mqa_logits((q, q_sf), (kv, kv_sf), weights, cu_start, cu_end, kv_tokens)

    tasks.append(("PR24482:DenseMQA", _dense_mqa))

    # FlashMLA page strides: 528B*128=67584, 528B*64=33792, 288B*128=36864, 288B*64=18432, plus compact
    for page_kv in (64, 128):
        def _c2_paged_mqa(pkv=page_kv):
            with torch.device("meta"):
                tokens = 64
                max_ctx = 4096
                num_pages = 64
                bounds = torch.empty((tokens, 1), dtype=torch.int32)
                owners = torch.empty((tokens,), dtype=torch.int32)
                table = torch.empty((tokens, max_ctx // pkv), dtype=torch.int32)
                weights = torch.empty((tokens, INDEX_HEADS), dtype=torch.bfloat16)
                sched = dg.get_paged_mqa_logits_metadata(bounds, INDEX_HEADS, owners)
                for qk_dtype, q_dim, page_bytes in (
                    (torch.int8, INDEX_HEAD_DIM // 2, INDEX_HEAD_DIM // 2 + 4),
                    (torch.float8_e4m3fn, INDEX_HEAD_DIM, INDEX_HEAD_DIM + 4),
                ):
                    q = torch.empty((tokens, 1, INDEX_HEADS, q_dim), dtype=qk_dtype)
                    q_sf = torch.empty_strided((tokens * INDEX_HEADS, 2), (1, tokens * INDEX_HEADS), dtype=torch.int16)
                    for stride0 in (pkv * page_bytes, pkv * 288, pkv * 528):
                        kv = torch.empty_strided(
                            (num_pages, pkv, 1, page_bytes),
                            (stride0, page_bytes, page_bytes, 1),
                            dtype=torch.uint8,
                        )
                        dg.fp8_fp4_paged_mqa_logits((q, q_sf), kv, weights, bounds, table, sched, max_ctx, owners, False)

        tasks.append((f"PR24482:C2PagedMQA[page={page_kv}]", _c2_paged_mqa))

    for page_kv in (64, 128):
        for sparse_blk in (8, 16):
            for qk_dtype, q_dim, page_bytes in (
                (torch.int8, INDEX_HEAD_DIM // 2, INDEX_HEAD_DIM // 2 + 4),
                (torch.float8_e4m3fn, INDEX_HEAD_DIM, INDEX_HEAD_DIM + 4),
            ):
                def _c1_sparse_mqa(pkv=page_kv, sb=sparse_blk, dt=qk_dtype, qd=q_dim, pb=page_bytes):
                    with torch.device("meta"):
                        # DeepGEMM asserts num_max_sparse_blocks <= kMaxOutputTokens (16384) / sparse_block_kv
                        max_blocks = 16384 // sb
                        num_pages = 64
                        # Cover num_ranges across Decode ACLGraph and Prefill token counts
                        for tokens in (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
                            visible = torch.empty((tokens,), dtype=torch.int32)
                            owners = torch.empty((tokens,), dtype=torch.int32)
                            table = torch.empty((tokens, 64), dtype=torch.int32)
                            candidates = torch.empty((tokens, max_blocks), dtype=torch.int32)
                            sched = dg.get_paged_sparse_mqa_logits_metadata(
                                visible, table, owners, pkv, candidates, dt, sb
                            )
                            if tokens == 64:
                                q = torch.empty((tokens, 1, INDEX_HEADS, qd), dtype=dt)
                                q_sf = torch.empty((tokens * INDEX_HEADS, 2), dtype=torch.int16)
                                weights = torch.empty((tokens, INDEX_HEADS), dtype=torch.bfloat16)
                                # Cover compact stride + FlashMLA 288B/528B page strides (67584 for 128*528!)
                                for stride0 in (pkv * pb, pkv * 288, pkv * 528):
                                    kv = torch.empty_strided(
                                        (num_pages, pkv, 1, pb),
                                        (stride0, pb, pb, 1),
                                        dtype=torch.uint8,
                                    )
                                    dg._C._fp8_fp4_paged_sparse_mqa_logits((q, q_sf), kv, weights, sched, True, max_blocks, sb)
                                    dg._C._fp8_fp4_paged_sparse_mqa_logits((q, q_sf), kv, weights, sched, False, max_blocks, sb)

                tasks.append((f"PR24482:C1SparseMQA[page={page_kv},blk={sparse_blk},{qk_dtype}]", _c1_sparse_mqa))
    return tasks


def scan(cache_dir: Path, *, soc_name: str, npu_arch: int, num_aicore: int, num_vec: int, verify: bool, workers: int) -> None:
    os.environ["DG_JIT_CACHE_DIR"] = str(cache_dir)
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

    global torch
    import torch
    import deep_gemm as dg

    dg._C.set_offline_device(
        soc_name=soc_name,
        npu_arch=npu_arch,
        num_aicore_cores=num_aicore,
        num_vec_cores=num_vec,
    )
    dg._C.set_dry_run(True)
    assert dg._C.get_npu_arch() == npu_arch
    assert dg._C.get_num_sms() == num_aicore

    started = perf_counter()
    if verify:
        dg._C.set_projection_cache_only(True)
        try:
            for name, fn in [*_build_projection_tasks(dg), *_build_lmhead_tasks(dg)]:
                fn()
        finally:
            dg._C.set_projection_cache_only(False)
        print(f"[PASS] Pure-CPU projection + LMHead cache-only verification passed in {perf_counter() - started:.2f}s", flush=True)
        return

    tasks = [
        *_build_projection_tasks(dg),
        *_build_lmhead_tasks(dg),
        *_build_mega_mhc_tasks(dg),
        *_build_mega_gate_and_moe_tasks(dg),
        *_build_mqa_tasks(dg),
    ]
    print(f"Precompiling {len(tasks)} shape groups across all 6 PRs (EP8/16/32/64/128, Prefill & Decode) with {workers} workers...", flush=True)
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(fn): name for name, fn in tasks}
        done = 0
        for fut in as_completed(futs):
            name = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                failures.append(f"{name}: {type(exc).__name__}: {exc}")
            done += 1
            if done % 50 == 0 or done == len(tasks):
                print(f"  progress: {done}/{len(tasks)} groups (failures={len(failures)})", flush=True)
    if failures:
        print(f"ERROR: {len(failures)} tasks failed:", flush=True)
        for f in failures[:15]:
            print(f"  [ERR] {f}", flush=True)
        raise RuntimeError(f"{len(failures)} precompilation tasks failed")
    print(f"ALL {len(tasks)} DeepGEMM groups compiled cleanly in {perf_counter() - started:.2f}s!", flush=True)


def write_manifest_and_pack(
    cache_dir: Path,
    tarball: Path | None,
    *,
    soc_name: str,
    npu_arch: int,
    core_configs: list[tuple[int, int]],
) -> None:
    bisheng_ver = subprocess.check_output(["bisheng", "--version"], text=True).strip()
    lld_ver = subprocess.check_output(["ld.lld", "--version"], text=True).strip()
    kernels = sorted(p.parent.name for p in cache_dir.glob("cache/*/.committed"))
    if not kernels:
        raise RuntimeError(f"No committed DeepGEMM kernels found in {cache_dir}")

    counts = Counter(name.split(".", 1)[0] for name in kernels)
    for name in kernels:
        ko = cache_dir / "cache" / name / "kernel.o"
        if not ko.is_file() or ko.stat().st_size == 0:
            raise RuntimeError(f"Invalid kernel binary: {ko}")

    import deep_gemm

    manifest = {
        "soc_name": soc_name,
        "npu_arch": f"dav-{npu_arch}",
        "num_aicore_cores": core_configs[0][0],
        "num_vec_cores": core_configs[0][1],
        "core_configs": [[aic, vec] for aic, vec in core_configs],
        "deep_gemm_version": deep_gemm.__version__,
        "covered_prs": ["#24151", "#24148", "#24599", "#24480", "#24482"],
        "covered_ep_sizes": sorted(MOE_RANK_MAX_TOKENS.keys()),
        "covered_modes": ["Prefill-EP8", "Decode-EP8/16/32/64/128", "DSpark-shared-base"],
        "bisheng_version": bisheng_ver,
        "ld_lld_version": lld_ver,
        "kernel_count": len(kernels),
        "kernel_counts_by_family": dict(sorted(counts.items())),
        "kernels": kernels,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    tmp_dir = cache_dir / "tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    if tarball is not None:
        tarball.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tarball, "w:gz") as tf:
            tf.add(cache_dir / "manifest.json", arcname="manifest.json")
            tf.add(cache_dir / "cache", arcname="cache")
        print(f"Packed {len(kernels)} kernels ({dict(sorted(counts.items()))}) into {tarball} ({tarball.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)
    else:
        print(f"Wrote manifest for {len(kernels)} DeepGEMM kernels ({dict(sorted(counts.items()))}) in {cache_dir}", flush=True)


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
    p.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 16))
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--single-scan", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    cache_dir = args.cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    if args.verify_only:
        scan(cache_dir, soc_name=args.soc_name, npu_arch=args.npu_arch,
             num_aicore=args.num_aicore, num_vec=args.num_vec, verify=True, workers=1)
        return 0
    if args.single_scan:
        scan(cache_dir, soc_name=args.soc_name, npu_arch=args.npu_arch,
             num_aicore=args.num_aicore, num_vec=args.num_vec, verify=False, workers=args.workers)
        return 0

    core_configs = _parse_core_configs(args.core_configs, args.num_aicore, args.num_vec)
    for aic, vec in core_configs:
        print(f"Precompiling DeepGEMM kernels for ({aic} AICore / {vec} VecCore)...", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--cache-dir", str(cache_dir),
                "--soc-name", args.soc_name,
                "--npu-arch", str(args.npu_arch),
                "--num-aicore", str(aic),
                "--num-vec", str(vec),
                "--workers", str(args.workers),
                "--single-scan",
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--cache-dir", str(cache_dir),
                "--soc-name", args.soc_name,
                "--npu-arch", str(args.npu_arch),
                "--num-aicore", str(aic),
                "--num-vec", str(vec),
                "--verify-only",
            ],
            check=True,
        )
    write_manifest_and_pack(
        cache_dir,
        args.tarball.resolve() if args.tarball is not None else None,
        soc_name=args.soc_name,
        npu_arch=args.npu_arch,
        core_configs=core_configs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
