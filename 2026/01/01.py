#!/usr/bin/env python3

"""
https://adventofcode.com/2026/day/1
"""

from collections import defaultdict

with open("input") as f:
    ids = f.readlines()

d = defaultdict(lambda: 0)
for id in ids:
    d[id] += 1

s = sorted(d.items(), key=lambda x: x[1], reverse=True)

# Part 1
result = int(s[0][0]) * int(s[1][0]) * int(s[2][0])
print(result)

# Part 2
result = int(s[-1][0]) * int(s[-2][0]) * int(s[-3][0])
print(result)