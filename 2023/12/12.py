#!/usr/bin/env python3
"""
https://adventofcode.com/2023/day/12
"""

from __future__ import annotations

import itertools
import collections
import enum
import re
import numpy as np


# Part 1
records: list[tuple[str, list[int]]] = []
with open('input') as file:
    for line in file:
        pattern, second_part = line.split(' ')
        groups = [int(n) for n in re.findall('[0-9]+', second_part)]
        records.append((pattern, groups))


def test(pattern: str, groups: list[int]) -> bool:
    """True if the pattern matches the groups."""
    return groups == [len(g) for g in pattern.split('.') if len(g)]


def test_partial(pattern: str, groups: list[int]) -> bool:
    """Test the first part of a pattern."""

    if '?' in pattern:
        partial = pattern.split('?')[0].rstrip('#')
    else:
        partial = pattern

    pattern_groups = [len(g) for g in partial.split('.') if len(g)]
    return pattern_groups == groups[:len(pattern_groups)]


def brute_force(records: list[tuple[str, list[int]]]) -> int:
    """Count up number of arrangements that work over a set of records."""
    arrangements = 0
    for pattern, groups in records:
        # break up pattern into a list of characters for easy substitution
        p = [c for c in pattern]
        for sub in itertools.product('.#', repeat=pattern.count('?')):
            pp = p.copy()
            sub_idx = 0
            for idx, c in enumerate(p):
                if c == '?':
                    pp[idx] = sub[sub_idx]
                    sub_idx += 1
            pattern_filled = ''.join(pp)
            if test(pattern_filled, groups):
                arrangements += 1

        # print(f'Done with {pattern}, up to {arrangements} total arrangements')

    return arrangements


# Part 1
# arrangements = brute_force(records)
# print(arrangements)


# Part 2


def recursive(pattern: str, groups: list[int]) -> int:
    """Find number of arrangements in pattern recursively."""

    # base case
    if '?' not in pattern:
        return int(test(pattern, groups))

    # dead-end branch
    if not test_partial(pattern, groups):
        return 0

    return (
        recursive(pattern.replace('?', '.', 1), groups) +
        recursive(pattern.replace('?', '#', 1), groups)
    )


# Unfold the records
for idx, (pattern, groups) in enumerate(records):
    records[idx] = (
        '?'.join([pattern]*5),
        groups * 5,
    )

arrangements = 0
for record in records:
    a = recursive(*record)
    print(f'{record[0]}: {a}')
    arrangements += a

print(arrangements)

# Okay, now we need to be smarter about this. I'm pretty confident the brute-
# force algorithm used in Part 1 will be too slow for Part 2.
#
# One idea is to do some kind of depth-first search, where at each level in the
# tree another ? is filled in with a . or #. Problem is figuring out how to
# stop going down some path soon enough to make a difference. The only easy
# test I can think of is that the sum of the ? and # characters must be at
# least equal to the sum of all the group numbers. But I suspect that won't
# prune away enough of the tree.
#
# Well, actually, I suppose I can test whether the first part of the pattern
# that is filled in so far is consistent with the group numbers. If it isn't,
# that branch can be eliminated. The simplest test would be to just check the
# part of the pattern that has been filled in so far, where the size of those
# groups has been locked in. This seems promising, since it should prune out
# substantial portions of the tree. I guess the remaining question is whether
# the total number of arrangements is low enough that testing each individual
# one, even after rejecting most of the bad arrangments, is feasible.
#
# Unfortunately the approach just mentioned is not good enough. I'm able to
# process the example in several seconds but with the true input I've been
# waiting a couple minutes now and haven't even seen an output for the very
# first record. So it's going to take way to long. There must be further
# optimizations that I haven't noticed yet.
#
# Another idea is instead of generating all possible combinations of ?
# substitutions I could generate all possible sets of # and . characters that
# have the desired group numbers. Then compare each of these to the corrupted
# pattern and eliminate the ones that aren't possible because a . lines up with
# a # or vise-versa. I'm not certain if this will yield a small enough number
# of test patterns to be feasible; seems like it will still be a huge number.
#
# Another idea: Find the first valid pattern where all of the groups are as far
# left as possible. Then figure out how much "wiggle room" each

# arrangements = brute_force(records)
# print(arrangements)

import IPython; IPython.embed()
