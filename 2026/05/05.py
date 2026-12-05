#!/usr/bin/env python3

"""
https://adventofcode.com/2026/day/5
"""

from collections.abc import Callable
import itertools
import sys

example = "[9] [*9] [/2] [1->9] [oct] [bksp]"
input = "[/3] [1->9] [1] [*5] [6] [bksp] [0->8] [oct] [*7]"

def get_button_func(button: str) -> Callable[[int], int]:
    """Get function for button"""
    if len(button) == 1:  # [A]
        return lambda x: 10 * x + int(button)
    elif button[0] == '*':  # [*A]
        return lambda x: x * int(button[1])
    elif button[0] == '/':  # [/A]
        return lambda x: x // int(button[1])
    elif button[1:3] == '->':  # [A->B]
        return lambda x: int(str(x).replace(button[0], button[-1]))
    elif button == 'oct':  # [oct]
        return lambda x: int(oct(x)[2:])
    elif button == 'bksp':  # [bksp]
        return lambda x: x // 10
    else:
        raise ValueError(f'Unknown button {button}')

button_strings = input.split(' ')
buttons = [get_button_func(b[1:-1]) for b in button_strings]


# Part 1
numbers = set()
numbers.add(0)
for (a, b, c) in itertools.product(buttons, repeat=3):
    aa = a(0)
    bb = b(aa)
    cc = c(bb)
    numbers.add(aa)
    numbers.add(bb)
    numbers.add(cc)

print(sorted(numbers))
print(sum(numbers))


# Part 2

sys.setrecursionlimit(10000)

def press_buttons(val: int):
    for button in buttons:
        new_val = button(val)
        if new_val > 9999 or new_val in numbers:
            # We've been here before, which means we've hit a cycle and should not 
            # ever reach a number we haven't seen before.
            continue
        else:
            # New territory: keep exploring this path
            numbers.add(new_val)
            press_buttons(new_val)


numbers = set()
numbers.add(0)
press_buttons(0)
print(sum(numbers))
