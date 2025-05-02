#!/usr/bin/env python3
"""
https://adventofcode.com/2023/day/9
"""

from __future__ import annotations

import itertools
import collections
import enum
import re
import numpy as np

extrapolants_last = []
extrapolants_first = []
with open('input') as f:
    for line in f:
        h = [np.array([int(k) for k in re.findall('-?[0-9]+', line)])]
        while not np.all(h[-1] == 0):
            h.append(np.diff(h[-1]))

        first = 0
        last = 0
        for idx in range(len(h) - 2, -1, -1):
            last = h[idx][-1] + last
            first = h[idx][0] - first

        extrapolants_last.append(last)
        extrapolants_first.append(first)

# part 1
print(sum(extrapolants_last))
# part 2
print(sum(extrapolants_first))

import IPython; IPython.embed()

# What is the sum of these extrapolated values?
# Predicting the next value in a history
