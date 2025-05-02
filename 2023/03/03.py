#!/usr/bin/env python3
"""
https://adventofcode.com/2023/day/3
"""

import re

# Part 1

with open('input') as f:

    lines = f.readlines()

    part_numbers = []
    for idx in range(len(lines)):
        if idx > 0:
            prev_line = lines[idx - 1].strip()
        else:
            prev_line = ''
        current_line = lines[idx].strip()
        try:
            next_line = lines[idx + 1].strip()
        except IndexError:
            next_line = ''

        for match in re.finditer('[0-9]+', current_line):
            start = max(match.start() - 1, 0)
            end = min(match.end() + 1, len(current_line))
            number = int(match[0])

            if re.findall('[^0-9.]', current_line[start:end]):
                part_numbers.append(number)
            elif re.findall('[^0-9.]', prev_line[start:end]):
                part_numbers.append(number)
            elif re.findall('[^0-9.]', next_line[start:end]):
                part_numbers.append(number)

# print(part_numbers)
print(sum(part_numbers))

# Part 2

with open('input') as f:

    lines = f.readlines()

    gear_ratios = []
    for idx in range(len(lines)):
        if idx > 0:
            prev_line = lines[idx - 1].strip()
        else:
            prev_line = ''
        current_line = lines[idx].strip()
        try:
            next_line = lines[idx + 1].strip()
        except IndexError:
            next_line = ''

        for star_match in re.finditer(r'\*', current_line):
            star_pos = star_match.start()

            part_numbers = []

            # search left
            num_match = re.search('[0-9]+$', current_line[0:star_pos])
            if num_match is not None:
                part_numbers.append(int(num_match[0]))

            # search right
            num_match = re.match('[0-9]+', current_line[star_pos + 1:])
            if num_match is not None:
                part_numbers.append(int(num_match[0]))

            # search up
            for num_match in re.finditer('[0-9]+', prev_line):
                if ((num_match.start() - 1 <= star_pos)
                        and (star_pos <= num_match.end())):
                    part_numbers.append(int(num_match[0]))

            # search down
            for num_match in re.finditer('[0-9]+', next_line):
                if ((num_match.start() - 1 <= star_pos)
                        and (star_pos <= num_match.end())):
                    part_numbers.append(int(num_match[0]))

            if len(part_numbers) == 2:
                gear_ratios.append(part_numbers[0] * part_numbers[1])

# print(gear_ratios)
print(sum(gear_ratios))
