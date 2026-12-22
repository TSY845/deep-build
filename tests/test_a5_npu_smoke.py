#!/usr/bin/env python3
"""Real Ascend 950DT (A5) operator execution + JIT cache-hit audit."""

import os
import time
from pathlib import Path


def list_cache_entries(root: Path) -> set[str]:
    cache = root / "cache"
    if not cache.is_dir():
        return set()
    return {p.parent.name for p in cache.glob("*/.committed")}


def list_tl_files(root: Path) -> set[str]:
    if not root.is_dir():
        return set()
    return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}


def main() -> int:
    import torch
    import torch_npu

    rw_dg = Path(os.environ["RW_DG_CACHE"])
    ro_dg = Path(os.environ["RO_DG_CACHE"])
    tl_cache = Path(os.environ["TILELANG_CACHE_DIR"])
    os.environ["DG_JIT_CACHE_DIR"] = f"{rw_dg}:{ro_dg}"

    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    print(f"=== Real A5 Hardware Probe ===")
    print(f"torch={torch.__version__}, torch_npu={torch_npu.__version__}, device={torch.npu.get_device_name(0)}")

    import deep_gemm as dg
    arch = dg._C.get_npu_arch()
    sms = dg._C.get_num_sms()
    print(f"deep_gemm real hardware: npu_arch={arch}, num_sms={sms}, ro_cache_kernels={len(list_cache_entries(ro_dg))}")
    assert arch == 3510, f"Expected npu_arch=3510, got {arch}"
    assert sms in (32, 36), f"Expected num_sms in (32, 36), got {sms}"

    def check_step(name: str, fn):
        before = list_cache_entries(rw_dg)
        t0 = time.perf_counter()
        fn()
        torch.npu.synchronize()
        dt = (time.perf_counter() - t0) * 1000
        after = list_cache_entries(rw_dg)
        misses = sorted(after - before)
        status = "HIT (0 miss)" if not misses else f"MISS ({len(misses)}: {misses})"
        print(f"  [{status}] {name} ({dt:.1f} ms)", flush=True)
        return misses

    all_misses: dict[str, list[str]] = {}

    # 1. PR #24599 C2 BF16 GEMM
    def run_c2():
        w = torch.randn((1024, 5120), dtype=torch.bfloat16, device=dev)
        for r in (1, 16, 64, 256, 1024):
            x = torch.randn((r, 5120), dtype=torch.bfloat16, device=dev)
            out = torch.empty((r, 1024), dtype=torch.float32, device=dev)
            dg.bf16_gemm_nt(x, w, out)
    all_misses["PR24599:C2"] = check_step("PR #24599 C2 bf16_gemm_nt (r=1,16,64,256,1024)", run_c2)

    # 2. PR #24480 LMHead BF16 GEMM
    def run_lmhead():
        w = torch.randn((129280, 5120), dtype=torch.bfloat16, device=dev)
        for r in (16, 64, 128, 192, 256, 512, 1024):
            x = torch.randn((r, 5120), dtype=torch.bfloat16, device=dev)
            out = torch.empty((r, 129280), dtype=torch.bfloat16, device=dev)
            dg.bf16_gemm_nt(x, w, out)
    all_misses["PR24480:LMHead"] = check_step("PR #24480 LMHead bf16_gemm_nt (r=16..1024 x 129280)", run_lmhead)

    # 3. PR #24599 Q-A + SWA KV FP8xFP4 GEMM
    def run_qkv():
        width = 1792
        scale_cols = 5120 // 64
        w = torch.zeros((width, 5120), dtype=torch.float8_e4m3fn, device=dev)
        ws = torch.empty_strided((width, scale_cols), (1, width), dtype=torch.int16, device=dev).zero_()
        for r in (4, 16, 32, 64, 256, 1024):
            x = torch.zeros((r, 5120), dtype=torch.float8_e4m3fn, device=dev)
            xs = torch.empty_strided((r, scale_cols), (1, r), dtype=torch.int16, device=dev).zero_()
            out = torch.empty((r, width), dtype=torch.bfloat16, device=dev)
            dg.fp8_fp4_gemm_nt((x, xs), (w, ws), out, recipe=(1, 1, 32))
    all_misses["PR24599:QKV"] = check_step("PR #24599 QKV fp8_fp4_gemm_nt (r=4,16,32,64,256,1024)", run_qkv)

    # 4. PR #24599 Fused Decode WoA/WoB
    def run_wo():
        wa = (
            torch.zeros((8, 1024, 4096), dtype=torch.float8_e4m3fn, device=dev),
            torch.zeros((8, 64, 1024), dtype=torch.int16, device=dev).transpose(1, 2),
        )
        wb = (
            torch.zeros((5120, 8192), dtype=torch.float8_e4m3fn, device=dev),
            torch.zeros((128, 5120), dtype=torch.int16, device=dev).T,
        )
        for r in (16, 64, 128, 256, 1024):
            x = (
                torch.zeros((r, 8, 4096), dtype=torch.float8_e4m3fn, device=dev),
                torch.zeros((8, 64, r), dtype=torch.int16, device=dev).permute(2, 0, 1),
            )
            y = torch.empty((r, 5120), dtype=torch.bfloat16, device=dev)
            dg.experimental.v41f_wv_o_proj(x, wa, wb, y)
    all_misses["PR24599:Wo"] = check_step("PR #24599 WoA/WoB v41f_wv_o_proj (r=16,64,128,256,1024)", run_wo)

    # 5. PR #24151 MegaMHC (BF16, FP8 routed, FP8 GEMM)
    def run_mhc():
        proj = torch.zeros((24, 4 * 5120), dtype=torch.float32, device=dev)
        scale = torch.ones((3,), dtype=torch.float32, device=dev)
        base = torch.zeros((24,), dtype=torch.float32, device=dev)
        gamma = torch.ones((5120,), dtype=torch.bfloat16, device=dev)
        for mode in ("bf16", "fp8_routed", "fp8_gemm"):
            for r in (8, 64, 256):
                x = torch.randn((r, 5120), dtype=torch.bfloat16, device=dev)
                res = torch.randn((r, 4, 5120), dtype=torch.bfloat16, device=dev)
                pre = torch.full((r, 4, 1), 0.25, dtype=torch.float32, device=dev)
                post = torch.full((r, 4, 1), 0.25, dtype=torch.float32, device=dev)
                comb = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).expand(r, -1, -1).contiguous()
                new_res = torch.empty_like(res)
                new_pre = torch.empty_like(pre)
                new_post = torch.empty_like(post)
                new_comb = torch.empty_like(comb)
                y_bf16 = torch.empty_like(x)
                y_fp8 = torch.empty((r, 5120), dtype=torch.float8_e4m3fn, device=dev) if mode != "bf16" else None
                y_routed = torch.empty((r, 5120 // 64), dtype=torch.int16, device=dev) if mode == "fp8_routed" else None
                y_gemm = (
                    torch.empty_strided((r, 5120 // 64), (1, ((r + 3) // 4) * 4), dtype=torch.int16, device=dev)
                    if mode == "fp8_gemm"
                    else None
                )
                dg.mega_mhc(
                    x, res, pre, post, comb, proj, scale, base, 4,
                    1e-20, 1e-6, 2.0, 1e-6, 20, gamma, 1e-20, 1.0,
                    new_res, new_pre, new_post, new_comb,
                    y_bf16=y_bf16, y_fp8=y_fp8, y_routed_sf=y_routed, y_gemm_sf=y_gemm,
                )
    all_misses["PR24151:MegaMHC"] = check_step("PR #24151 MegaMHC (bf16/fp8_routed/fp8_gemm, r=8,64,256)", run_mhc)

    # 6. PR #24148 MegaGate (Target 384e & DSpark 128e, with and without image_bias)
    def run_gate():
        for experts, topk in ((384, 6), (128, 3)):
            w = torch.randn((experts, 5120), dtype=torch.bfloat16, device=dev)
            bias = torch.zeros((experts,), dtype=torch.float32, device=dev)
            image_bias = torch.zeros((experts,), dtype=torch.float32, device=dev)
            for has_image_bias in (False, True):
                for r in (8, 64, 256):
                    x = torch.randn((r, 5120), dtype=torch.bfloat16, device=dev)
                    image_mask = torch.zeros((r,), dtype=torch.bool, device=dev) if has_image_bias else None
                    out_idx = torch.empty((r, topk), dtype=torch.int64, device=dev)
                    out_w = torch.empty((r, topk), dtype=torch.float32, device=dev)
                    dg.bf16_mega_gate(
                        x, w, topk, False, 0, 1.5, 0, "sqrtsoftplus",
                        None, bias, image_bias if has_image_bias else None, image_mask,
                        None, None, None, None, None, (out_idx, out_w),
                    )
    all_misses["PR24148:MegaGate"] = check_step("PR #24148 MegaGate (384e/top6 & 128e/top3, image_bias=0/1, r=8,64,256)", run_gate)

    # 7. PR #24482 Non-paged MQA, C2 Paged MQA & C1 Sparse MQA
    def run_mqa():
        tokens, kv_tokens, max_ctx, num_pages, pkv = 16, 512, 1024, 16, 64
        weights = torch.ones((tokens, 32), dtype=torch.bfloat16, device=dev)

        # Non-paged dense MQA (FP4 and FP8)
        cu_start = torch.zeros((tokens,), dtype=torch.int32, device=dev)
        cu_end = torch.full((tokens,), kv_tokens, dtype=torch.int32, device=dev)
        q_sf_dense = torch.empty_strided((tokens * 32, 2), (1, tokens * 32), dtype=torch.int16, device=dev).zero_()
        kv_sf_dense = torch.empty_strided((kv_tokens, 2), (1, kv_tokens), dtype=torch.int16, device=dev).zero_()
        for qk_dtype, q_dim in ((torch.int8, 64), (torch.float8_e4m3fn, 128)):
            q_dense = torch.zeros((tokens, 32, q_dim), dtype=qk_dtype, device=dev)
            kv_dense = torch.zeros((kv_tokens, q_dim), dtype=qk_dtype, device=dev)
            dg.fp8_fp4_mqa_logits((q_dense, q_sf_dense), (kv_dense, kv_sf_dense), weights, cu_start, cu_end, kv_tokens)

        bounds = torch.full((tokens, 1), 128, dtype=torch.int32, device=dev)
        owners = torch.arange(tokens, dtype=torch.int32, device=dev)
        table = torch.arange(max_ctx // pkv, dtype=torch.int32, device=dev).unsqueeze(0).expand(tokens, -1).contiguous()
        sched = dg.get_paged_mqa_logits_metadata(bounds, 32, owners)
        q = torch.zeros((tokens, 1, 32, 64), dtype=torch.int8, device=dev)
        q_sf = torch.empty_strided((tokens * 32, 2), (1, tokens * 32), dtype=torch.int16, device=dev).zero_()
        kv = torch.zeros((num_pages, pkv, 1, 68), dtype=torch.uint8, device=dev)
        dg.fp8_fp4_paged_mqa_logits((q, q_sf), kv, weights, bounds, table, sched, max_ctx, owners, False)

        # C1 Sparse MQA (page=128, blk=8, FP4, candidate_topk_blocks=2048)
        pkv1, sb, max_blks = 128, 8, 2048
        vis = torch.full((tokens,), 128, dtype=torch.int32, device=dev)
        table1 = torch.arange(8, dtype=torch.int32, device=dev).unsqueeze(0).expand(tokens, -1).contiguous()
        cands = torch.arange(max_blks, dtype=torch.int32, device=dev).unsqueeze(0).expand(tokens, -1).contiguous()
        kv1 = torch.zeros((16, pkv1, 1, 68), dtype=torch.uint8, device=dev)
        q_sf1 = torch.zeros((tokens * 32, 2), dtype=torch.int16, device=dev)
        sched1 = dg.get_paged_sparse_mqa_logits_metadata(vis, table1, owners, pkv1, cands, torch.int8, sb)
        dg.fp8_fp4_paged_sparse_mqa_logits((q, q_sf1), kv1, weights, sched1, max_blks, sb)
    all_misses["PR24482:MQA"] = check_step("PR #24482 Non-paged MQA + C2 Paged MQA + C1 Sparse MQA", run_mqa)

    # 8. DeepSelect real NPU execution
    import deep_select
    t0 = time.perf_counter()
    inp_align, out_align = deep_select.get_stride_requirement()
    scores = torch.randn((8, 4096), dtype=torch.bfloat16, device=dev)
    end = torch.full((8,), 4096, dtype=torch.int32, device=dev)
    out_idx = torch.empty((8, 512), dtype=torch.int32, device=dev)
    deep_select.topk(scores, 512, end=end, indices_type=torch.int32, return_value=False, output_idx=out_idx)
    torch.npu.synchronize()
    print(f"  [OK] deep_select.topk executed on A5 NPU ({(time.perf_counter()-t0)*1000:.1f} ms, align=({inp_align},{out_align}))")

    # 9. FlashMLA real NPU load + sparse_prefill_fwd + fused_norm_rope_attn_rope_cast_fwd execution
    #    (s_q=4096 > sms*64 exercises multi-wave SF transpose stride on both 32-core [2048] and 36-core [2304])
    import flash_mla_ascend
    so = flash_mla_ascend.load()
    t0 = time.perf_counter()
    s_q, d_qk, s_kv, topk = 64, 512, 128, 128
    kv_fmla = torch.randn((s_kv, 1, d_qk), dtype=torch.bfloat16, device=dev)
    for h_q in (64, 128):
        q_fmla = torch.randn((s_q, h_q, d_qk), dtype=torch.bfloat16, device=dev)
        idx_fmla = torch.arange(topk, dtype=torch.int32, device=dev).view(1, 1, topk).expand(s_q, 1, topk).contiguous()
        out_fmla = torch.ops.flash_mla.sparse_prefill_fwd(q_fmla, kv_fmla, idx_fmla, d_qk ** -0.5, d_qk, None, None)
        assert len(out_fmla) == 3 and out_fmla[0].shape == (s_q, h_q, d_qk)
        assert all(torch.isfinite(t).all() for t in out_fmla), f"Non-finite output from sparse_prefill_fwd (h_q={h_q})"

        s_q_fused = 4096
        q_fused = torch.randn((s_q_fused, h_q, d_qk), dtype=torch.bfloat16, device=dev)
        idx_fused = torch.arange(topk, dtype=torch.int32, device=dev).view(1, 1, topk).expand(s_q_fused, 1, topk).contiguous()
        pos_fused = torch.arange(s_q_fused, dtype=torch.int32, device=dev)
        cos_sin = torch.zeros((s_q_fused, 64), dtype=torch.float32, device=dev)
        cos_sin[:, :32] = 1.0
        out_fp8, out_sf, max_logits, lse = torch.ops.flash_mla.fused_norm_rope_attn_rope_cast_fwd(
            q_fused, kv_fmla, idx_fused, d_qk ** -0.5, d_qk, None, None,
            False, 1e-6, pos_fused, False, 64, cos_sin,
            8, 32, True, True, True,
        )
        torch.npu.synchronize()
        assert out_fp8.shape == (s_q_fused, 8, (h_q // 8) * d_qk)
        assert torch.isfinite(max_logits).all() and torch.isfinite(lse).all()
        assert (out_sf[sms * 64:] != 0).all(), f"Missing SF transpose output past first {sms}-core wave (h_q={h_q})"
    print(
        f"  [OK] flash_mla_ascend loaded {so} and executed sparse_prefill_fwd + fused_norm_rope_attn_rope_cast_fwd "
        f"(h_q=64/128, s_q={s_q_fused}) on full {sms}-core A5 NPU ({(time.perf_counter()-t0)*1000:.1f} ms)"
    )

    # 10. TileLang @jit tf32_hc_prenorm_gemm cache-hit check on real A5!
    tl_before = list_tl_files(tl_cache)
    t0 = time.perf_counter()
    a = torch.randn((64, 4 * 5120), dtype=torch.bfloat16, device=dev)
    b = torch.randn((24, 4 * 5120), dtype=torch.float32, device=dev)
    d = torch.empty((64, 24), dtype=torch.float32, device=dev)
    sqr = torch.empty((64,), dtype=torch.float32, device=dev)
    dg.tf32_hc_prenorm_gemm(a, b, d, sqr)
    torch.npu.synchronize()
    tl_dt = (time.perf_counter() - t0) * 1000
    tl_after = list_tl_files(tl_cache)
    tl_new = sorted(tl_after - tl_before)
    print(f"  [{'HIT (0 miss)' if not tl_new else f'MISS ({len(tl_new)} new files)'}] TileLang tf32_hc_prenorm_gemm ({tl_dt:.1f} ms)")
    if tl_new:
        print(f"    new TileLang files: {tl_new[:6]}")

    total_dg_misses = sum(len(v) for v in all_misses.values())
    print(f"\n=== SUMMARY: DeepGEMM misses = {total_dg_misses}, TileLang new files = {len(tl_new)} ===")
    if total_dg_misses or tl_new:
        for k, v in all_misses.items():
            if v:
                print(f"  {k}: {v}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
