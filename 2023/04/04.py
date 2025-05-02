#!/usr/bin/env python3
"""
https://adventofcode.com/2023/day/4
"""

from collections import defaultdict
import re

# Part 1

with open('input') as f:

    total = 0
    for line in f:
        _, line = line.split(':')
        first_half, last_half = line.split('|')
        first = {int(m) for m in re.findall('[0-9]+', first_half)}
        last = {int(m) for m in re.findall('[0-9]+', last_half)}

        winning = first & last

        if len(winning) > 0:
            points = 2**(len(winning) - 1)
        else:
            points = 0

        total += points

        print(first)
        print(last)
        print(winning)
        print(points)

print(total)


# Part 2

with open('input') as f:

    cards = defaultdict(lambda: 1)
    for card_num, line in enumerate(f, start=1):

        cards[card_num]

        name, line = line.split(':')
        first_half, last_half = line.split('|')
        first = {int(m) for m in re.findall('[0-9]+', first_half)}
        last = {int(m) for m in re.findall('[0-9]+', last_half)}

        num_matches = len(first & last)

        for idx in range(card_num + 1, card_num + 1 + num_matches):
            cards[idx] += cards[card_num]

print(sum(cards.values()))
