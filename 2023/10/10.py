#!/usr/bin/env python3
"""
https://adventofcode.com/2023/day/10
"""

from __future__ import annotations

import itertools
import collections
import enum
import re
import numpy as np


class Dir(enum.Enum):
    NORTH = enum.auto()
    SOUTH = enum.auto()
    WEST = enum.auto()
    EAST = enum.auto()


def get_neighbor(pos: tuple[int, int], dir: Dir) -> tuple[str, tuple[int, int]]:
    if dir == Dir.NORTH:
        if pos[0] <= 0:
            raise IndexError
        neighbor_pos = pos[0] - 1, pos[1]
    elif dir == Dir.SOUTH:
        neighbor_pos = pos[0] + 1, pos[1]
    elif dir == Dir.WEST:
        if pos[1] <= 0:
            raise IndexError
        neighbor_pos = pos[0], pos[1] - 1
    elif dir == Dir.EAST:
        neighbor_pos = pos[0], pos[1] + 1

    return sketch[neighbor_pos[0]][neighbor_pos[1]], neighbor_pos


with open('input') as f:
    sketch = f.readlines()

# Find starting position row/column
for idx, line in enumerate(sketch):
    if 'S' in line:
        start = (idx, line.find('S'))

# print(start)

next_dir: Dir
valid_starting_dirs = []
for next_dir in Dir:
    try:
        neighbor, neighbor_pos = get_neighbor(start, next_dir)
    except IndexError:
        continue
    # print(f'{next_dir}, {neighbor}')
    if next_dir == Dir.NORTH and neighbor in ['|', '7', 'F']:
        valid_starting_dirs.append(next_dir)
    elif next_dir == Dir.SOUTH and neighbor in ['|', 'L', 'J']:
        valid_starting_dirs.append(next_dir)
    elif next_dir == Dir.WEST and neighbor in ['-', 'L', 'F']:
        valid_starting_dirs.append(next_dir)
    elif next_dir == Dir.EAST and neighbor in ['-', 'J', '7']:
        valid_starting_dirs.append(next_dir)

assert len(valid_starting_dirs) == 2
next_dir = valid_starting_dirs[0]

# overwrite the starting position character with the right type
if Dir.NORTH in valid_starting_dirs and Dir.SOUTH in valid_starting_dirs:
    sketch[start[0]].replace('S', '|')
elif Dir.WEST in valid_starting_dirs and Dir.EAST in valid_starting_dirs:
    sketch[start[0]].replace('S', '-')
elif Dir.NORTH in valid_starting_dirs and Dir.WEST in valid_starting_dirs:
    sketch[start[0]].replace('S', 'J')
elif Dir.NORTH in valid_starting_dirs and Dir.EAST in valid_starting_dirs:
    sketch[start[0]].replace('S', 'L')
elif Dir.SOUTH in valid_starting_dirs and Dir.WEST in valid_starting_dirs:
    sketch[start[0]].replace('S', '7')
elif Dir.SOUTH in valid_starting_dirs and Dir.EAST in valid_starting_dirs:
    sketch[start[0]].replace('S', 'F')


# print(next_dir)


path = [start]
while True:
    neighbor, neighbor_pos = get_neighbor(path[-1], next_dir)
    # print(f'Moving {next_dir.name} from {path[-1]} to {neighbor_pos} ({neighbor})')
    if neighbor_pos == start:
        break
    path.append(neighbor_pos)
    if next_dir == Dir.NORTH:
        if neighbor == '7':
            next_dir = Dir.WEST
        elif neighbor == 'F':
            next_dir = Dir.EAST
    elif next_dir == Dir.SOUTH:
        if neighbor == 'L':
            next_dir = Dir.EAST
        elif neighbor == 'J':
            next_dir = Dir.WEST
    elif next_dir == Dir.WEST:
        if neighbor == 'L':
            next_dir = Dir.NORTH
        elif neighbor == 'F':
            next_dir = Dir.SOUTH
    elif next_dir == Dir.EAST:
        if neighbor == 'J':
            next_dir = Dir.NORTH
        elif neighbor == '7':
            next_dir = Dir.SOUTH


print(len(path) // 2)


# Find the single giant loop starting at S.
#
# How many steps along the loop does it take to get from the starting position
# to the point farthest from the starting position?
#
#
# Seems like I should first find the size of the entire loop, then divide by 2.




# Part 2

inside_count = 0
for line_idx, line in enumerate(sketch):
    inside = False
    path_start = None
    for col_idx, col in enumerate(line):
        pos = (line_idx, col_idx)
        pos_prev = (line_idx, col_idx - 1)

        if pos in path:

            this_pipe = sketch[line_idx][col_idx]

            if this_pipe == '|':
                assert path_start is None
                inside = not inside
            elif path_start is None:
                assert this_pipe not in ['|', '-']
                path_start = this_pipe
            elif path_start == 'F' and this_pipe == 'J':
                inside = not inside
            elif path_start == 'L' and this_pipe == '7':
                inside = not inside

            if this_pipe in ['J', '7']:
                path_start = None

        elif inside:
            print(f'{pos} is inside')
            inside_count += 1

print(inside_count)

# How many tiles are enclosed by the loop?

# I think it may be possible to use the following algorithm:
# 1) Trace out the giant loop of pipe and record all of the positions of valid
#    pipe segments.
# 2) For each row in the map, walk the row from one side of the map to the
#    other. At the start, a bool variable is False.
#    a) Each time a valid pipe segment is encountered, toggle the bool.
#    b) Each time an empty spot is encountered, count it if the bool is True.
