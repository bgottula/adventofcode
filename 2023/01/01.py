#!/usr/bin/env python3

"""
https://adventofcode.com/2023/day/1
"""

import re


# Part 1
# Need sum of all "calibration values"
# Each line encodes a calibration value (an integer)
# Take first digit and last digit on the line to form a two-digit number.
# If there's only one digit in the line, it's both the first and last one.
# with open('input') as file:
#     sum = 0
#     for line in file:
#         first = int(re.search('[0-9]', line)[0])
#         last = int(re.search('[0-9]', line[::-1])[0])
#         cal = 10 * first + last
#         sum += cal
# print(sum)


def str_to_int(s):
    try:
        return int(s)
    except ValueError:
        pass

    if s == 'zero':
        return 0
    elif s == 'one':
        return 1
    elif s == 'two':
        return 2
    elif s == 'three':
        return 3
    elif s == 'four':
        return 4
    elif s == 'five':
        return 5
    elif s == 'six':
        return 6
    elif s == 'seven':
        return 7
    elif s == 'eight':
        return 8
    elif s == 'nine':
        return 9

# Part 2
# Now spelled-out numbers are considered valid. So we need both the matches and
# the positions of those matches in the string. Ugh.
with open('input') as file:
    sum = 0
    for line in file:
        matches = re.search('[0-9]|one|two|three|four|five|six|seven|eight|nine|zero', line)
        first = str_to_int(matches[0])

        num_chars = 1
        while True:
            matches = re.search('[0-9]|one|two|three|four|five|six|seven|eight|nine|zero', line[-num_chars:])
            if matches is not None:
                break
            num_chars += 1

        last = str_to_int(matches[0])
        cal = 10 * first + last
        print(cal)
        sum += cal
print(sum)
