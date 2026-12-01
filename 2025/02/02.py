#!/usr/bin/env python3

"""
https://adventofcode.com/2025/day/2
"""

with open("/home/rgottula/dev/adventofcode/2025/02/input") as f:
    ranges = f.read().split(",")

invalid_ids = 0
invalid_id_sum = 0
for range in ranges:
    print(f"New range: {range}")
    start, end = range.split("-")

    if len(start) % 2 == 1:
        val = "1" + "0" * (len(start) // 2)
    else:
        val = start[: len(start) // 2]

        # if int(start[len(start)//2 :]) > int(val):
        #     val = start[len(start)//2 :]

    while True:
        test = int(val + val)

        if test < int(start):
            val = str(int(val) + 1)
            continue

        if test > int(end):
            break

        invalid_ids += 1
        invalid_id_sum += test
        print(f"{invalid_ids:3d}: {test}")

        val = str(int(val) + 1)

print(invalid_id_sum)

# 1) If len(start) % 2 == 1, round up to next power of 10.
# 2) Grab the first N/2 digits, repeat them, check if within range.
# 3) Increment the first N/2 digits, repeat them, check if within range.
# 4) Repeat (3) until out of range.
