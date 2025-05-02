#!/usr/bin/env python3
"""
https://adventofcode.com/2023/day/6
"""

from __future__ import annotations

import math
import re


# Part 1
# It's a quadratic formula puzzle!

with open('input') as f:
    for idx, line in enumerate(f):
        if idx == 0:
            times = [int(t) for t in re.findall('[0-9]+', line)]
        elif idx == 1:
            records = [int(r) for r in re.findall('[0-9]+', line)]

num_options = []
for t, r in zip(times, records):
    max_hold = int(math.ceil((t + math.sqrt(t**2 - 4*r)) / 2) - 1)
    min_hold = int((t - math.sqrt(t**2 - 4*r)) / 2 + 1)
    print(f'min: {min_hold}, max: {max_hold}')
    num_options.append(max_hold - min_hold + 1)

print(math.prod(num_options))




# Part 2

with open('input') as f:
    for idx, line in enumerate(f):
        _, line = line.strip().split(':')
        if idx == 0:
            t = int(line.replace(' ', ''))
        elif idx == 1:
            r = int(line.replace(' ', ''))

max_hold = int(math.ceil((t + math.sqrt(t**2 - 4*r)) / 2) - 1)
min_hold = int((t - math.sqrt(t**2 - 4*r)) / 2 + 1)
print(f'min: {min_hold}, max: {max_hold}')

print(max_hold - min_hold + 1)
