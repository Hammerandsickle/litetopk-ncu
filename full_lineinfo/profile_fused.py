import os
import sys

import torch

sys.path.insert(0, "/mnt/forgekernel/tasks/fused_mqa_topk/reference")
from run import _op, _workspaces

keys = 130_000
prefix = 117_000
rows = keys - prefix
topk = 2048
device = torch.device("cuda", 0)
torch.manual_seed(913)

q = torch.randn((rows, 32, 128), device=device).to(torch.float8_e4m3fn)
k = torch.randn((keys, 128), device=device).to(torch.float8_e4m3fn)
scales = torch.ones(keys, device=device)
weights = torch.randn((rows, 32), device=device) / 32.0
starts = torch.zeros(rows, dtype=torch.int32, device=device)
ends = torch.arange(prefix + 1, keys + 1, dtype=torch.int32, device=device)
out = torch.empty((rows, topk), dtype=torch.int32, device=device)
workspace = _workspaces(device, rows)
fused = _op()

# Keep allocations, counter resets and output validation outside the NVTX range.
for _ in range(4):
    workspace[0].zero_()
    fused(q, k, scales, weights, starts, ends, out, *workspace)
workspace[0].zero_()
torch.cuda.synchronize()
torch.cuda.nvtx.range_push("pr60618_fused_kv130000_prefix117000_q13000_top2048")
try:
    fused(q, k, scales, weights, starts, ends, out, *workspace)
finally:
    torch.cuda.nvtx.range_pop()
torch.cuda.synchronize()

assert bool(((out >= 0) & (out < ends[:, None])).all()), "output bounds"
sorted_out = out.sort(dim=1).values
assert bool((sorted_out.diff(dim=1) > 0).all()), "duplicate keys"
props = torch.cuda.get_device_properties(device)
print(f"device={props.name} SM={props.major}.{props.minor} SMs={props.multi_processor_count}")
print(f"keys={keys} prefix={prefix} rows={rows} topk={topk} seed=913 warmup=4")
print("Output count, bounds and uniqueness passed.")
