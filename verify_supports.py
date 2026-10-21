#!/usr/bin/env python3
"""Independent check of the weight-8 support family: every line is a 32-character 0/1 string
of weight 8, all lines distinct, and any two supports share at most 4 coordinates
(equivalently a binary constant-weight code with n=32, w=8, d=8)."""
import sys, itertools
rows = [l.strip() for l in open(sys.argv[1]) if l.strip()]
assert all(len(r) == 32 and set(r) <= {'0', '1'} for r in rows), "bad line format"
masks = [int(r[::-1], 2) for r in rows]          # bit i = coordinate i
assert all(bin(m).count('1') == 8 for m in masks), "weight != 8"
assert len(set(masks)) == len(masks), "duplicate support"
worst = max(bin(a & b).count('1') for a, b in itertools.combinations(masks, 2))
n = len(masks)
print(f"{n} supports, max pairwise intersection = {worst}")
assert worst <= 4
print(f"A(32,8,8) >= {n};  kissing number in R^32 >= 2^17 + 128*{n} + 4*C(32,2) = {2**17 + 128*n + 1984}")
