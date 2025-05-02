#!/usr/bin/env python3
"""
https://adventofcode.com/2023/day/8
"""

from __future__ import annotations

import itertools
import collections
import enum
import re
import numpy as np


# Part 1

with open('input') as f:
    f_iter = iter(f)

    first_line = next(f_iter)
    instructions = list(first_line.strip())
    # print(instructions)

    # skip blank line
    next(f_iter)

    nodes = {}
    while True:
        try:
            line = next(f_iter)
        except StopIteration:
            break

        matches = re.match(r'([A-Z,0-9]{3}) = \(([A-Z,0-9]{3}), ([A-Z,0-9]{3})\)', line)
        nodes[matches[1]] = (matches[2], matches[3])

# How many steps are required to reach ZZZ?
num_steps = 0
node = 'AAA'
for instruction in itertools.cycle(instructions):
    if node == 'ZZZ':
        break

    if instruction == 'L':
        node = nodes[node][0]
    else:
        node = nodes[node][1]
    num_steps += 1

print(num_steps)


# Part 2

starting_nodes = [n for n in nodes.keys() if n.endswith('A')]
z_indices = [[] for _ in starting_nodes]
current = starting_nodes
step = 0
while True:

    for instruction in instructions:
        last = current
        current = []
        step += 1
        for idx, l in enumerate(last):
            if instruction == 'L':
                node = nodes[l][0]
            else:
                node = nodes[l][1]
            current.append(node)

            if node.endswith('Z'):
                z_indices[idx].append(step)

    if step > 1000000:
        break


intervals = []
for z in z_indices:
    intervals.append(np.diff(np.array(z))[-1])

print(np.lcm.reduce(intervals))


# Naive approach for Part 2 (too slow)
# current = [n for n in nodes.keys() if n.endswith('A')]
# num_steps = 0
# for instruction in itertools.cycle(instructions):
#     last = current
#     current = []
#     all_end_in_z = True
#     num_steps += 1
#     for l in last:
#         if instruction == 'L':
#             node = nodes[l][0]
#         else:
#             node = nodes[l][1]
#         current.append(node)
#         if node.endswith('Z') == False:
#             all_end_in_z = False

#     if all_end_in_z:
#         break

# print(num_steps)


# How many steps does it take before you're only on nodes that end with Z?


# Okay so my simple algorithm for Part 2 is too slow.
# Ideas to speed it up:
# Each path from a unique starting point should eventually end up in a cycle.
# If these cycles can be identified, then the node for that path can be
# predicted for any future step by extrapolating that periodic pattern of
# nodes.
#
# With the cycles for all paths available, it should be possible to solve some
# equation to deterimine on what step numbers all paths are on a node ending in
# Z.
#
# A possible complication is that each cycle could include multiple nodes that
# end in Z. After all, the only guarantee we're given in the puzzle description
# is that each path should arrive at a node ending in Z simultaneously at some
# point.
