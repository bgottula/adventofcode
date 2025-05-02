#!/usr/bin/env python3
"""
https://adventofcode.com/2023/day/5
"""

from __future__ import annotations

import itertools
import re

# Part 1

with open('input') as f:

    map_num = -1
    maps = []
    for line in f:

        if line.startswith('seeds'):
            seeds = [int(s) for s in re.findall('[0-9]+', line)]
            continue

        if line.strip().endswith(':'):
            map_num += 1
            maps.append([])
            continue

        if line == '\n':
            continue

        maps[map_num].append([int(n) for n in re.findall('[0-9]+', line)])

# print(seeds)
# print(maps)

locations = []
for seed in seeds:

    val = seed

    for map in maps:
        for dest_start, source_start, range_len in map:
            if val in range(source_start, source_start + range_len):
                val += (dest_start - source_start)
                break

    locations.append(val)

# What is the lowest location number that corresponds to any of the initial
# seed numbers?
# print(locations)
print(min(locations))




# Part 2 will require a different approach because the number of seed values
# is very large. Once idea is to transform entire ranges at a time (perhaps
# using actual range() objects) rather than processing each seed individually.
# Rather than taking one initial range of seed values through all map layers,
# it's probably better to take all ranges through the first set of maps, then
# the second, and so-on until reaching the last layer. After processing one
# layer of maps it should be possible to re-combine the resulting ranges into
# a new set of ranges such that they are non-overlapping, though I'm not sure
# if that optimization is necessary.


def process_ranges(
    input_ranges: list[tuple[int, int]],
    maps: list[tuple[int, int, int]],
) -> list[tuple[int, int]]:

    unmapped_ranges = input_ranges
    mapped_ranges = []

    for dest_start, source_start, range_len in maps:
        offset = dest_start - source_start
        source_end = source_start + range_len - 1
        source_range = (source_start, source_end)
        leftover_ranges = []
        for r in unmapped_ranges:

            # range is fully within the map interval
            if r[0] >= source_start and r[1] <= source_end:
                mapped_ranges.append((r[0] + offset, r[1] + offset))

            # map interval is fully within the range
            elif r[0] < source_start and r[1] > source_end:
                mapped_ranges.append((source_start + offset, source_end + offset))
                leftover_ranges.append((r[0], source_start - 1))
                leftover_ranges.append((source_end + 1, r[1]))

            # range is partially overlapping with map interval
            # left end of range is outside map interval
            elif r[0] < source_start and r[1] >= source_start:
                mapped_ranges.append((source_start + offset, r[1] + offset))
                leftover_ranges.append((r[0], source_start - 1))

            # range is partially overlapping with map interval
            # right end of range is outside map interval
            elif r[0] <= source_end and r[1] > source_end:
                mapped_ranges.append((r[0] + offset, source_end + offset))
                leftover_ranges.append((source_end + 1, r[1]))

            # map interval and range are completely non-overlapping
            else:
                leftover_ranges.append(r)

        unmapped_ranges = leftover_ranges

    return mapped_ranges + leftover_ranges



with open('input') as f:

    ranges = [[]]
    map_num = -1
    maps = []
    for line in f:

        if line.startswith('seeds'):
            seed_line_vals = [int(s) for s in re.findall('[0-9]+', line)]
            for start, size in zip(seed_line_vals[::2], seed_line_vals[1::2]):
                # ranges[0].append(range(start, start + size))
                ranges[0].append((start, start + size - 1))
            continue

        if line.strip().endswith(':'):
            map_num += 1
            maps.append([])
            continue

        if line == '\n':
            continue

        maps[map_num].append([int(n) for n in re.findall('[0-9]+', line)])

for map_set in maps:
    ranges.append(process_ranges(ranges[-1], map_set))

# What is the lowest location number that corresponds to any of the initial
# seed numbers?
print(sorted(ranges[-1])[0][0])

import IPython; IPython.embed()
