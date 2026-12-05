#!/usr/bin/env python3

"""
https://adventofcode.com/2026/day/3
"""

examples = {}
examples[1] = [
"""
#...#
.....
.....
.....
#...#
""",
"""
.#..#
.....
.....
.#..#
.....
""",
"""
.....
.....
.##..
.##..
.....
""",
"""
#.###
.##.#
##.##
.#.#.
.##.#
""",
]
examples[2] = [
"""
#..#
.##.
.##.
#..#
""",
"""
#...#
.....
..#.#
.....
#.#.#
""",
"""
#...#..
.......
..#...#
.......
#...#..
.......
..#...#
""",
"""
.##..
.##.#
.....
#.##.
..##.
""",
]
examples[5] = [
"""
#.#.#
.....
#.#.#
.....
#.#.#
""",
]
examples[30] = [
"""
#####
#####
#####
#####
#####
""",
]


# Part 1
def count_squares(map):
    num_squares = 0
    for row_idx, row in enumerate(map):
        for col_left, c1 in enumerate(row):
            if c1 != '#':
                continue

            # c1 is a candidate upper-left corner; look for candidate upper right 
            # corners along the same row.
            for col_right, c2 in enumerate(row[col_left + 1:], col_left + 1):
                if c2 != '#':
                    continue

                # c2 is a candidate upper right corner; now check for the corresponding
                # lower left and right corners
                span = col_right - col_left
                try:
                    if map[row_idx + span][col_left] == '#' and map[row_idx + span][col_right] == '#':
                        num_squares += 1
                except IndexError:  # Well this obviously isn't a square now is it?
                    pass
    
    return num_squares


# Check all example maps
for answer, maps in examples.items():
    for map in maps:
        num_squares = count_squares(map.split())
        if num_squares != answer:
            print(f"Got {num_squares} rather than {answer} for \n\n{map}")


# with open("input") as f:
#     map = f.readlines()

# print(count_squares(map))


# Part 2

examples_part_2 = {}
examples_part_2[1] = [
"""
#...#
.....
.....
.....
#...#
""",
"""
.#...
....#
.....
#....
...#.
""",
""""
..#..
.....
#...#
.....
..#..
""",
"""
....#..
.......
#......
.......
......#
.......
..#....
""",
]

examples_part_2[6] = [
"""
#..#..#
.......
.......
#..#..#
.......
.......
#..#..#
""",
"""
..#....
....#..
.#....#
...#...
#....#.
..#....
....#..
""",
]

examples_part_2[5] = [
"""
#.###
.##.#
##.##
.#.#.
.##.#
""",
]

examples_part_2[196] = [
"""
#######
#######
#######
#######
#######
#######
#######
""",
]


def count_squares_part_2(map):
    """Include rotated squares"""
    num_squares = 0
    for row_c1, row in enumerate(map):
        for col_c1, c1 in enumerate(row):
            if c1 != '#':
                continue

            # c1 is a candidate "upper-left" corner; look for candidate "upper right"
            # corners anywhere to the right and down from this location.
            for row_c2, r in enumerate(map[row_c1:], row_c1):
                for col_c2, c2 in enumerate(r[col_c1 + 1:], col_c1 + 1):
                    if c2 != '#':
                        continue

                    # c2 is a candidate "upper right" corner; now check for the 
                    # corresponding lower left and right corners where we expect them
                    # to be located.
                    col_span = col_c2 - col_c1
                    row_span = row_c2 - row_c1
                    if col_c1 - row_span < 0:
                        continue
                    if col_c2 - row_span < 0:
                        continue

                    try:
                        if map[row_c1 + col_span][col_c1 - row_span] == '#' and map[row_c2 + col_span][col_c2 - row_span] == '#':
                            num_squares += 1
                    except IndexError:
                        pass
    
    return num_squares


# Check all example maps
for answer, maps in examples_part_2.items():
    for map in maps:
        num_squares = count_squares_part_2(map.split())
        if num_squares != answer:
            print(f"Got {num_squares} rather than {answer} for \n\n{map}")


with open("input") as f:
    map = f.readlines()

print(count_squares_part_2(map))