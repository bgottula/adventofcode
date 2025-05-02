#!/usr/bin/env python3

"""
https://adventofcode.com/2023/day/2
"""

import re



# Part 1

# example case
red = 12
green = 13
blue = 14

possible_ids = []
with open('input') as f:
    for id, line in enumerate(f, start=1):
        print(line)
        possible = True
        _, line = line.split(':')
        grabs = line.split(';')
        for grab in grabs:
            groups = grab.split(',')
            for group in groups:
                matches = re.search('([0-9]+) ([a-z]+)', group)
                num_cubes = int(matches[1])
                color = matches[2]
                print(f'{color} {num_cubes}')
                if color == 'red' and num_cubes > red:
                    print(f'\tImpossible: {num_cubes} is more than {red} allowed red cubes.')
                    possible = False
                elif color == 'green' and num_cubes > green:
                    print(f'\tImpossible: {num_cubes} is more than {green} allowed green cubes.')
                    possible = False
                elif color == 'blue' and num_cubes > blue:
                    print(f'\tImpossible: {num_cubes} is more than {blue} allowed blue cubes.')
                    possible = False

        if possible:
            possible_ids.append(id)

# Sum of game IDs is the answer
print(sum(possible_ids))



# Part 2

powers = []
with open('input') as f:
    for id, line in enumerate(f, start=1):
        red = 0
        green = 0
        blue = 0
        _, line = line.split(':')
        grabs = line.split(';')
        for grab in grabs:
            groups = grab.split(',')
            for group in groups:
                matches = re.search('([0-9]+) ([a-z]+)', group)
                num_cubes = int(matches[1])
                color = matches[2]
                if color == 'red':
                    red = max(num_cubes, red)
                elif color == 'green':
                    green = max(num_cubes, green)
                elif color == 'blue':
                    blue = max(num_cubes, blue)

        power = red * green * blue
        powers.append(power)
        print(f'Power for game {id}: {power}')

print(sum(powers))
