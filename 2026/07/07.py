#!/usr/bin/env python3

"""
https://adventofcode.com/2026/day/7
"""

import re
from collections import defaultdict

# Part 1

# Algorithm Ideas:
# - Iterate over the list of instructions repeatedly until the coordinates of SHOVEL
#   have been resolved. The input is only ~800 items long; so at first blush it doesn't
#   seem like this should be that computationally expensive.
# - Build a dependency graph and then walk only the relevant parts of that graph to
#   solve for the coordinates of SHOVEL.


class AutoCallDict(dict):
    def __getitem__(self, key):
        value = super().__getitem__(key)
        return value()


coords = AutoCallDict()

with open("input") as f:
    for line in f:
        parts = line.split()
        location = parts[0]
        if "is at" in line:
            coord_parts = parts[-1].split(",")
            coords[location] = lambda x=int(coord_parts[0]), y=int(coord_parts[1]): (
                x,
                y,
            )
        elif "from" in line:
            coord_parts = parts[2].split(",")
            coords[location] = (
                lambda lookup=parts[-1], x=int(coord_parts[0]), y=int(coord_parts[1]): (
                    coords[lookup][0] + x,
                    coords[lookup][1] + y,
                )
            )
        elif "between" in line:
            coords[location] = lambda x1=parts[3], x2=parts[5]: (
                (coords[x1][0] + coords[x2][0]) // 2,
                (coords[x1][1] + coords[x2][1]) // 2,
            )
        else:
            raise RuntimeError(f"Unrecognized instruction: {line}")

print(coords["SHOVEL"])


# Part 2
#
# The Part 1 approach won't work because it assumes that we always want to traverse
# instructions left-to-right to get closer to the leaf nodes, but in Part 2 that isn't
# always the right direction. Thus the dict approach likely won't work since we don't
# know what direction is correct while parsing the instructions.
#
# Locations show up in 1, 2, or 3 instructions. This is unfortunate, because if we
# start from X and reach some instruction with a location that shows up in two other
# instructions we won't know which path to take. I suppose we could pick one first
# arbitrarily and if it fails then go down the other path? But we could end up going
# in cycles...
#
# Maybe I should go back to my first algorithm idea from Part 1. Create a dict with all
# locations that have known coordinates and a list containing only instructions
# involving at least one location not in that dict yet. Then loop over the instructions,
# finding the ones that contain enough information to solve for another location. For
# each such instruction, add the new location to the dict and drop the instruction from
# the list. Keep doing this until the location of X is determined.


# Research: How many instructions to locations appear in? I was hoping for at most two,
# but it turns out many (75) show up in three. :(
# loc_counts = defaultdict(lambda: 0)
# with open("input") as f:
#     for line in f:
#         parts = line.split()
#         location = parts[0]
#         loc_counts[location] += 1
#         if "from" in line:
#             loc_counts[parts[-1]] += 1
#             assert parts[-1] != location
#         elif "between" in line:
#             loc_counts[parts[3]] += 1
#             loc_counts[parts[5]] += 1
#             assert parts[3] != location
#             assert parts[5] != location
#             assert parts[3] != parts[5]

# counts = defaultdict(lambda: 0)
# for count in loc_counts.values():
#     counts[count] += 1
# print(counts)


# class Instruction:

#     def __init__(instruction: str):
#         if 'is at' in line:
#             coord_parts = parts[-1].split(',')
#             coords[location] = lambda x=int(coord_parts[0]), y=int(coord_parts[1]): (x, y)
#         elif 'from' in line:
#             coord_parts = parts[2].split(',')
#             coords[location] = lambda lookup=parts[-1], x=int(coord_parts[0]), y=int(coord_parts[1]): (coords[lookup][0] + x, coords[lookup][1] + y)
#         elif 'between' in line:
#             coords[location] = lambda x1=parts[3], x2=parts[5]: ((coords[x1][0] + coords[x2][0]) // 2, (coords[x1][1] + coords[x2][1]) // 2)
#         else:
#             raise ValueError(f'Unrecognized instruction: {line}')


# with open("input") as f:
#     instructions = f.readlines()

# coords = {}
# cases = defaultdict(lambda: 0)
# iteration = 0
# last_len = -1
# while True:
#     if len(coords) == last_len:
#         print(cases)
#         break
#     last_len = len(coords)
#     print(f"Round {iteration}: {len(coords)} coordinates solved")
#     iteration += 1
#     for instruction in instructions[:]:
#         parts = instruction.split()
#         location = parts[0]
#         if "is at" in instruction:
#             cases["is at"] += 1
#             assert location not in coords
#             coord_parts = parts[-1].split(",")
#             coords[location] = (int(coord_parts[0]), int(coord_parts[1]))
#             instructions.remove(instruction)
#         elif "from" in instruction:
#             ref_loc = parts[-1]
#             if location in coords:
#                 cases["from a"] += 1
#                 assert ref_loc not in coords
#                 offset_parts = parts[2].split(",")
#                 c = coords[location]
#                 coords[ref_loc] = (
#                     c[0] - int(offset_parts[0]),
#                     c[1] - int(offset_parts[1]),
#                 )
#                 instructions.remove(instruction)
#             elif ref_loc in coords:
#                 cases["from b"] += 1
#                 assert location not in coords
#                 offset_parts = parts[2].split(",")
#                 c = coords[ref_loc]
#                 coords[location] = (
#                     c[0] + int(offset_parts[0]),
#                     c[1] + int(offset_parts[1]),
#                 )
#                 instructions.remove(instruction)
#         elif "between" in instruction:
#             loc1 = parts[3]
#             loc2 = parts[5]
#             if loc1 in coords and loc2 in coords:
#                 cases["between a"] += 1
#                 assert location not in coords
#                 coords[location] = (
#                     (coords[loc1][0] + coords[loc2][0]) // 2,
#                     (coords[loc1][1] + coords[loc2][1]) // 2,
#                 )
#                 instructions.remove(instruction)
#             elif location in coords and loc1 in coords:
#                 cases["between b"] += 1
#                 assert loc2 not in coords
#                 coords[loc2] = (
#                     2 * coords[location][0] - coords[loc1][0],
#                     2 * coords[location][1] - coords[loc1][1],
#                 )
#                 instructions.remove(instruction)
#             elif location in coords and loc2 in coords:
#                 cases["between c"] += 1
#                 assert loc1 not in coords
#                 coords[loc1] = (
#                     2 * coords[location][0] - coords[loc2][0],
#                     2 * coords[location][1] - coords[loc2][1],
#                 )
#                 instructions.remove(instruction)

#     if "X" in coords:
#         break

# instructions_left = defaultdict(lambda: 0)
# instructions_reachable = defaultdict(lambda: 0)
# missing_node_appearances = defaultdict(lambda: 0)
# for instruction in instructions:
#     parts = instruction.split()
#     location = parts[0]
#     if "is at" in instruction:
#         instructions_left["is at"] += 1
#         instructions_reachable["is at"] += 1
#     elif "from" in instruction:
#         instructions_left["from"] += 1
#         ref_loc = parts[-1]
#         if location in coords or ref_loc in coords:
#             instructions_reachable["from"] += 1
#     elif "between" in instruction:
#         instructions_left["between"] += 1
#         loc1 = parts[3]
#         loc2 = parts[5]
#         if location in coords or loc1 in coords or loc2 in coords:
#             print(instruction.strip())
#             instructions_reachable["between"] += 1

#             if location not in coords:
#                 missing_node_appearances[location] += 1
#             if loc1 not in coords:
#                 missing_node_appearances[loc1] += 1
#             if loc2 not in coords:
#                 missing_node_appearances[loc2] += 1

# print(f"{instructions_left=}")
# print(f"{instructions_reachable=}")
# print(f"{missing_node_appearances=}")

# print(coords['X'])


# A stupid idea to see if it's possible to just solve it recursively, starting from X.
# I think this fails because there are cycles in the graph, and there's no obvious way
# to avoid following these.

# import re

# with open("input") as f:
#     instructions = f.read()

# coords = {}
# def solve_for(location: str) -> tuple[int, int]:
#     if location in coords:
#         return coords[location]
#     for instruction in re.findall(rf".*\b{location}\b.*", instructions):
#         parts = instruction.split()
#         loc = parts[0]
#         if 'is at' in instruction:
#             assert loc == location
#             coord_parts = parts[-1].split(',')
#             coord = int(coord_parts[0]), int(coord_parts[1])
#             coords[location] = coord
#             return coord
#         elif 'from' in instruction:
#             ref_loc = parts[-1]
#             offset_parts = parts[2].split(',')
#             x = int(offset_parts[0])
#             y = int(offset_parts[1])
#             if location == loc:
#                 c = solve_for(ref_loc)
#                 return c[0] + x, c[1] + y
#             else:
#                 c = solve_for(loc)
#                 return c[0] - x, c[1] - y
#         elif 'between' in instruction:
#             loc1 = parts[3]
#             loc2 = parts[5]

#             if loc == location:
#                 c1 = solve_for(loc1)
#                 c2 = solve_for(loc2)
#                 return (c1[0] + c2[0]) // 2, (c1[1] + c2[1]) // 2
#             elif loc1 == location:
#                 c0 = solve_for(loc)
#                 c2 = solve_for(loc2)
#                 return 2 * c0[0] - c2[0], 2 * c0[1] - c2[1]
#             elif loc2 == location:
#                 c0 = solve_for(loc)
#                 c1 = solve_for(loc1)
#                 return 2 * c0[0] - c1[0], 2 * c0[1] - c1[1]

# print(solve_for('X'))


# Find all instructions that can be reached from X
# Assign indices to all unique location labels
# Build a matrix with one row per instruction, one column per location


# First let's see how many instructions are reachable from X and how many unique
# locations are involved.
# Hmm, seems like there arew 768 locations but only 665 instructions. That's an under-
# determined system...what?? How can this possibly be correct? Does it depend on other
# constraints, like restriction to integers? I'm very confused.
#
# I guess it's possible is that some of these instructions and their associated
# locations are not actually required in order to solve for X. I could try to find a
# set of instructions involving X where the number of unknowns is less than or equal
# to the number of instructions. I'm not quite sure how I would accomplish this.

# with open("input") as f:
#     instructions = f.read()

# instructions_reachable = []
# locations_reachable = []
# instruction_types = defaultdict(lambda: 0)

# def add_instructions_referencing(location: str):
#     if location in locations_reachable:
#         return
#     locations_reachable.append(location)

#     for instruction in re.findall(rf".*\b{location}\b.*", instructions):
#         if instruction not in instructions_reachable:
#             instructions_reachable.append(instruction)

#         parts = instruction.split()
#         loc = parts[0]
#         add_instructions_referencing(loc)
#         if 'from' in instruction:
#             add_instructions_referencing(parts[-1])
#             instruction_types['from'] += 1
#         elif 'between' in instruction:
#             add_instructions_referencing(parts[3])
#             add_instructions_referencing(parts[5])
#             instruction_types['between'] += 1
#         else:
#             instruction_types['is at'] += 1

# add_instructions_referencing('X')

# print(len(instructions_reachable))
# print(len(locations_reachable))
# print(instruction_types)
# print(instruction_types['between'] + instruction_types['from'] - instruction_types['is at'])

# assert len(instructions_reachable) == len(set(instructions_reachable))
# assert len(locations_reachable) == len(set(locations_reachable))


# Let's just toss every single instruction into a big matrix and see if we can solve it.
#
# Okay, this approach does work, which is encouraging. And based on other solutions I
# have since reviewed after solving it myself, this appears to be a very common
# approach. Another common approach was to write a custom Gaussian elimination solver
# which sounds like a lot of trouble.

# Get the total number of unique locations in the instruction set so we know the number
# of columns in A.
with open("input") as f:
    num_locations = len(set(re.findall(r"\b[A-Z]+\b", f.read())))

# Map of location labels to column index in A, so we know where to put the coefficients
# when building matrix rows.
loc_idx = {}
def get_idx(loc: str) -> int:
    if loc not in loc_idx:
        loc_idx[loc] = len(loc_idx)
    return loc_idx[loc]

with open("input") as f:
    instructions = f.readlines()

A = []
b_x = []
b_y = []
for instruction in instructions:
    matrix_row = [0] * num_locations
    A.append(matrix_row)
    parts = instruction.split()
    loc = parts[0]

    if "is at" in instruction:
        matrix_row[get_idx(loc)] = 1
        coord_parts = parts[-1].split(",")
        b_x.append(int(coord_parts[0]))
        b_y.append(int(coord_parts[1]))
    if "from" in instruction:
        ref_loc = parts[-1]
        matrix_row[get_idx(loc)] = 1
        matrix_row[get_idx(ref_loc)] = -1
        offset_parts = parts[2].split(",")
        b_x.append(int(offset_parts[0]))
        b_y.append(int(offset_parts[1]))
    elif "between" in instruction:
        loc1 = parts[3]
        loc2 = parts[5]
        matrix_row[get_idx(loc)] = 2
        matrix_row[get_idx(loc1)] = -1
        matrix_row[get_idx(loc2)] = -1
        b_x.append(0)
        b_y.append(0)


import numpy as np

A = np.array(A)
b_x = np.array(b_x)
b_y = np.array(b_y)

solution = (
    round(np.linalg.lstsq(A, b_x, rcond=None)[0][get_idx("X")]),
    round(np.linalg.lstsq(A, b_y, rcond=None)[0][get_idx("X")]),
)

print(solution)
