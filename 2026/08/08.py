#!/usr/bin/env python3

"""
https://adventofcode.com/2026/day/8
"""

import itertools
import math

with open("input") as f:
    lines = f.readlines()

seed = lines[0].strip().split(' ')[-1]
start = int(lines[1].strip().split(' ')[-1])
length = int(lines[2].strip().split(' ')[-1])

print(f"{seed=} {start=} {length=}")


# Part 1: We can just do the obvious thing and extend the seed directly

ext = seed
for idx in itertools.count():

    if idx == 0:
        extension = ext[0]
    else:
        extension = ext[(2*idx):(idx - 1):-1]

    ext += extension

    if len(extension) >= start + length:
        break

password = ext[start - 1:start + length - 1]
print(password)


# Part 2
# 
# Now the starting position is so comically large that extending the seed directly will
# obviously not work due to both time and memory constraints (100 TB). So clearly I
# need to come up with a way to just directly compute what the password characters are
# given the extension algorithm and seed.
#
# Some disorganized thoughts:
# - It may be possible to come up with an algorithm that maps any index in the extended 
#   seed back to the seed itself. However after staring at it for a while I'm not sure
#   how to do it.
# - The extended seed grows *much* faster than the pointer to where the next set of 
#   characters will be copied from. The extension length (ignoring the seed) for step
#   n is the nth triangular number, given by (n * (n + 1)) / 2. This is order O(n^2).
#   Consequently, what we can almost certainly do is determine where the characters from
#   start to start + length were copied from, and only generate the extension up to 
#   that point and read off the password from there, in reversed order. (This gets more
#   complicated if the password spans the boundaries between consecutive steps, but I
#   think this is unlikely given the short length of the password and large start index,
#   unless the start value was intentionally chosen to create this difficulty.)
#
#   The extension grew to >= y length on step n = ceil((-1 + sqrt(1 + 8y)) / 2).

def triangle(x: int) -> int:
    """Extension length at step x"""
    return (x * (x + 1)) // 2

def ext_len_to_step(extension_len: int) -> int:
    """Step on which extension grew to at least extension_len"""
    return math.ceil((-1 + math.sqrt(1 + 8*extension_len)) / 2)


start_offset = 100_000_000_000_000
start_2 = start + start_offset
start_2_ext_idx = start_2 - len(seed) - 1

step_password_added = ext_len_to_step(start_2 - len(seed))
ext_len_before = triangle(step_password_added - 1)
ext_len_after = triangle(step_password_added)

password_idx = -start_2_ext_idx + ext_len_after + step_password_added - 2

print(f"{step_password_added=} {ext_len_before=} {ext_len_after=} {password_idx=}")

ext = seed
for idx in itertools.count():

    if idx == 0:
        extension = ext[0]
    else:
        extension = ext[(2*idx):(idx - 1):-1]

    ext += extension

    if len(ext) > password_idx:
        break

password = ext[password_idx : password_idx - length : -1]

print(password)
