#!/usr/bin/env python3

"""
https://adventofcode.com/2026/day/2
"""

import itertools

colors = {
    'r': 0,
    'o': 1,
    'y': 2,
    'g': 3,
    'b': 4,
    'v': 5,
}

with open("input") as f:
    program = f.readline().strip()

# Part 1
distance = 0
for c0, c1 in itertools.pairwise('r' + program):
    distance += ((colors[c1] - colors[c0] - 1) % 6) + 1

print(distance)

# Part 2

sorted_program = ''
sorted_program += 'r' * program.count('r')
sorted_program += 'v' * program.count('v')
sorted_program += 'b' * program.count('b')
sorted_program += 'g' * program.count('g')
sorted_program += 'y' * program.count('y')
sorted_program += 'o' * program.count('o')

distance = 0
for c0, c1 in itertools.pairwise('r' + sorted_program):
    distance += ((colors[c1] - colors[c0] - 1) % 6) + 1

print(distance)