#!/usr/bin/env python3
"""Independent check of the dense layer: enumerates all codewords of the binary code spanned by the rows of
the generator file and reports its dimension and minimum distance. Minimum distance >= 8 means that distinct
(+-1)^32 vectors have inner product 32 - 2*dist <= 16; a dependent row set would show up as a nonzero
combination of weight 0. Usage: verify_code.py gen32_17.txt"""
import sys
from collections import Counter
rows = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]
assert all(len(r) == 32 and set(r) <= {'0', '1'} for r in rows), "bad line format"
G = [int(r[::-1], 2) for r in rows]               # bit i = coordinate i
k = len(G)
dist, c = Counter(), 0
for i in range(1, 2 ** k):                       # Gray-code walk over all nonzero messages
    c ^= G[(i & -i).bit_length() - 1]
    dist[bin(c).count('1')] += 1
print(f"k = {k}, weight distribution of nonzero codewords: {dict(sorted(dist.items()))}")
assert 0 not in dist, "generator rows are linearly dependent"
d = min(dist)
print(f"[32,{k},{d}] binary linear code")
assert d >= 8
