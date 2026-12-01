#!/usr/bin/env python3

"""
https://adventofcode.com/2025/day/1
"""


with open("input") as f:
    rotations = f.readlines()

pos = 50

# Part 1
part_1 = 0
for rot in rotations:
    val = int(rot[1:])
    if rot[0] == "L":
        val *= -1

    pos = (pos + val) % 100

    if pos == 0:
        part_1 += 1

print(part_1)

# Part 2
pos = 50
part_2 = 0
for rot in rotations:
    val = int(rot[1:])
    if rot[0] == "L":
        click = -1
    else:
        click = +1

    for _ in range(val):
        pos = (pos + click) % 100
        if pos == 0:
            part_2 += 1

print(part_2)
