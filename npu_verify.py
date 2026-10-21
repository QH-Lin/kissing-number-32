"""Independent NPU verification of the ERS-type kissing configuration in R^32.
Builds all vectors (squared norm 32: dense (+-1)^32 from the code, (+-2)^8 even-sign bundles, (+-4,+-4) roots),
then computes the full Gram matrix block by block (fp16 matmul, exact for these small integers) and reports the
largest inner product between distinct vectors. Usage: npu_verify.py gen.txt supports.txt rank world"""
import sys, itertools, torch, torch_npu
gen, sup, rank, world = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
def rows(fn):
    return [l.strip() for l in open(fn) if l.strip() and not l.startswith('#')]
G = [[int(c) for c in r] for r in rows(gen)]
S = [[i for i, c in enumerate(r) if c == '1'] for r in rows(sup)]
assert all(len(s) == 8 for s in S)
dev = torch.device(f"npu:{rank}")
Gt = torch.tensor(G, dtype=torch.int64)                       # k x 32
k = Gt.shape[0]
w = torch.arange(2 ** k, dtype=torch.int64)
bits = (w[:, None] >> torch.arange(k)) & 1                     # 2^k x k
code = (bits @ Gt) % 2                                         # all codewords
dense = (1 - 2 * code).to(torch.float16)
signs = torch.tensor([p for p in itertools.product([1, -1], repeat=8) if p.count(-1) % 2 == 0], dtype=torch.float16)  # 128 x 8
mid = torch.zeros(len(S) * 128, 32, dtype=torch.float16)
for i, s in enumerate(S):
    mid[i * 128:(i + 1) * 128][:, s] = 2 * signs
roots = []
for i, j in itertools.combinations(range(32), 2):
    for a, b in itertools.product([4, -4], repeat=2):
        v = [0] * 32; v[i] = a; v[j] = b; roots.append(v)
V = torch.cat([dense, mid, torch.tensor(roots, dtype=torch.float16)]).to(dev)
N = V.shape[0]
norms = (V.float() ** 2).sum(1)
assert torch.all(norms == 32), "norm error"
BS = 8192
mx, cnt_bad, cnt16 = -1e9, 0, 0
blocks = list(range(0, N, BS))[rank::world]
for b0 in blocks:
    Vb = V[b0:b0 + BS]
    Gm = (Vb @ V.T).float()
    r = torch.arange(Vb.shape[0], device=dev)
    Gm[r, b0 + r] = -1e9                                       # remove self inner products
    mx = max(mx, Gm.max().item())
    cnt_bad += (Gm > 16).sum().item()
    cnt16 += (Gm == 16).sum().item()
print(f"rank {rank}: N={N} blocks={len(blocks)} max_offdiag={mx:.0f} violations={cnt_bad} ordered_pairs_at_16={cnt16}", flush=True)
