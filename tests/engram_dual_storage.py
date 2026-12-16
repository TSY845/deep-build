"""Run with torchrun --standalone --nproc-per-node=8 tests/engram_dual_storage.py."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

import deep_ep


def check(group, host, dtype):
    rank, world = group.rank(), group.size()
    entries, hidden, tokens, width = [256, 512], 256, 32, 24
    sf_packs = 4 if dtype == torch.float8_e4m3fn else 0
    geometry = (entries, hidden, tokens, width, dtype, sf_packs)
    sizes = deep_ep.EngramBuffer.get_storage_size_hint(group, *geometry)
    buf = deep_ep.EngramBuffer(group, *sizes, use_cpu_rdma_storage=host,
                               num_allocated_qps=0, qp_depth=0, explicitly_destroy=True)
    try:
        buf.set_config(*geometry)
        assert buf.use_cpu_rdma_storage == host
        for epoch in range(2):
            shards, scales, indices, expected = [], [], [], []
            for layer, rows in enumerate(entries):
                rng = torch.Generator().manual_seed(91 + epoch * 2 + layer)
                table = torch.randn(world * rows, hidden, generator=rng).to(dtype)
                local = table.narrow(0, rank * rows, rows)
                shards.append(local if host else local.npu())
                # Include every peer and both endpoints of the global table.
                idx = torch.randint(world * rows, (tokens, width), generator=rng, dtype=torch.int32)
                idx[0, :world] = torch.arange(world) * rows
                idx[0, -1] = world * rows - 1
                indices.append(idx)
                expected.append(table.view(torch.uint8)[idx].reshape(tokens, -1))
                if sf_packs:
                    scales.append(torch.randint(32767, (world * rows, sf_packs),
                                                generator=rng, dtype=torch.int16))
            buf.write(shards, [sf.npu() for sf in scales] if sf_packs else None)
            for column_major in ((False, True) if sf_packs else (False,)):
                hooks = buf.fetch(torch.stack(indices).npu(), use_tma_aligned_col_major_sf=column_major)
                for layer in reversed(range(len(entries))):
                    result = hooks[layer]()
                    data, sf = result if sf_packs else (result, None)
                    assert torch.equal(data.view(torch.uint8).cpu(), expected[layer]), (rank, layer, epoch)
                    if sf_packs:
                        ref = scales[layer][indices[layer]].reshape(tokens, -1)
                        assert torch.equal(sf.cpu(), ref), (rank, layer, epoch, column_major)
            dist.barrier(group)
    finally:
        buf.destroy()
    dist.barrier(group)
    if rank == 0:
        print(f"PASS {world=} {host=} {dtype=} two writes, two layers, all ranks", flush=True)


if __name__ == "__main__":
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    try:
        if dist.get_rank() == 0:
            print(deep_ep.__file__, deep_ep.__version__, flush=True)
        for dt in (torch.float8_e4m3fn, torch.bfloat16):
            for cpu in (False, True):
                check(dist.group.WORLD, cpu, dt)
    finally:
        dist.destroy_process_group()
