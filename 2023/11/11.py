#!/usr/bin/env python3
"""
https://adventofcode.com/2023/day/11
"""

from __future__ import annotations

import itertools
import collections
import enum
import re
import numpy as np


with open('input') as f:
    lines = []
    for line in f:
        lines.append([c == '#' for c in line.strip()])

proto_universe = np.array(lines)


# Part 1

universe_col_expanded = proto_universe.copy()
insert_offset = 0
for idx, col in enumerate(proto_universe.T):
    if not np.any(col):  # no galaxy exists in this column
        universe_col_expanded = np.insert(universe_col_expanded, idx + insert_offset, col, axis=1)
        insert_offset += 1

universe = universe_col_expanded.copy()
insert_offset = 0
for idx, row in enumerate(universe_col_expanded):
    if not np.any(row):  # no galaxy exists in this row
        universe = np.insert(universe, idx + insert_offset, row, axis=0)
        insert_offset += 1

galaxy_indices = np.argwhere(universe)

dist = 0
for g1, g2 in itertools.combinations(galaxy_indices, 2):
    dist += int(np.linalg.norm(g1 - g2, ord=1))

print(dist)


# Expand the universe (double all rows and columns with no #)
# Find shortest path between every unique pair of galaxies (L1 norm...?)
# What is the sum of these lengths?


# Part 2


EXPAND_BY = 1000000

galaxy_proto_indices = np.argwhere(proto_universe)
galaxy_indices = galaxy_proto_indices.copy()


for idx, row in enumerate(proto_universe):
    if not np.any(row):  # no galaxy exists in this row
        galaxy_indices[galaxy_proto_indices[:, 0] > idx, 0] += EXPAND_BY - 1


for idx, col in enumerate(proto_universe.T):
    if not np.any(col):  # no galaxy exists in this column
        galaxy_indices[galaxy_proto_indices[:, 1] > idx, 1] += EXPAND_BY - 1

dist = 0
for g1, g2 in itertools.combinations(galaxy_indices, 2):
    dist += int(np.linalg.norm(g1 - g2, ord=1))

print(dist)


import IPython; IPython.embed()

# Now we need to expand empty rows and columns by a factor of 1M rather than 2.
# This will use far too much memory if we try to use normal Numpy arrays.
#
# Alternatives:
# Scipy sparse arrays: https://docs.scipy.org/doc/scipy/tutorial/sparse.html
# Rather than representing the full map as a 2D array, just keep track of the
# galaxy coordinates. For each empty row or column found in the proto universe,
# modify the galaxy coordinates as appropriate.
#
# Pseudocode:
#
# 1) Generate a list / array containing the coordinates of all galaxies.
# 2) Create a copy of the proto universe to be modified.
# 3) For each empty row, identify the galaxies in the proto universe that are
#    below that row. Then incease the row number of those galaxies by 1M.
# 4) Do the same for empty columns.
# 5) Do the same L1 norm math as before.
