#!/usr/bin/env python3

"""
https://adventofcode.com/2026/day/4
"""

# Part 1

def get_num_instructions(barcode: str) -> int:

    min_len = max(len(set(barcode.replace('?', ''))), 1)
    max_len = len(barcode)
    for program_len in range(min_len, max_len + 1):
        candidate = list(barcode)
        conflict = False
        for pos in range(max_len):
            char = candidate[pos]
            if char == '?':
                continue  # No possible conflicts
            for n in range(1, max_len // program_len + 1):
                mod = max_len + program_len - (max_len % program_len)
                idx = (pos + n * program_len) % mod
                if idx >= max_len:
                    break
                if candidate[idx] == '?':
                    candidate[idx] = char
                elif candidate[idx] != char:
                    conflict = True
                    break
            
            if conflict:
                break

        if not conflict:
            return program_len

with open("example") as f:
    barcodes = f.read().splitlines()

total_instructions = 0
for barcode in barcodes:
    inst = get_num_instructions(barcode)
    print(f"{inst} {barcode}")
    total_instructions += inst

print(total_instructions)

# Part 2
with open("input") as f:
    barcode = f.read().replace('\n', '')
print(get_num_instructions(barcode))
