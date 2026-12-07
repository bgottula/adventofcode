#!/usr/bin/env python3

"""
https://adventofcode.com/2026/day/6
"""

import enum
import math
from collections import defaultdict

class NodeType(enum.IntEnum):
    CORNER = 2
    SIDE = 3
    INTERIOR = 4

def node_type(node: int) -> NodeType:
    return NodeType(len(edges[node]))


example = False
filename = "example" if example else "input"

edges = defaultdict(set)
with open(filename) as f:
    for line in f:
        left, right = line.strip().split('-')
        l = int(left)
        for r in right.split(','):
            r = int(r)
            edges[l].add(r)
            edges[r].add(l)

print(edges)
print(len(edges))

num_nodes = len(edges)
side_len = int(math.sqrt(num_nodes))
center_to_side_dist = side_len // 2


# Part 1

# Grid is square
# Since there is a well-defined center node, the side length must be odd
#
# Corner nodes have 2 edges
# Side nodes have 3 edges
# Interior nodes have 4 edges
#
# Side length S = sqrt(N) where N is total number of nodes
# Center must be P = (S // 2) away from exactly four edge nodes
# Relevant edge nodes can be found by starting at corners and moving P along a side
#
# Algorithm ideas:
# - For each interior node, try all possible routes of length P. If a side or corner
#   are less than P away, it's not the center. If exactly 4 side nodes are reached at
#   distance P away, it's been found. (Too computationally expensive.)
# - For each side node identify the adjacent interior nodes and add them to a list.
#   These are all distance 1 from a side. Then take one more step, adding the nodes at
#   distance 2 to the set. Keep going until all but center node are eliminated.


eliminated_nodes = set()

# Identify side and corner nodes
current_layer = set()  # innermost ring of nodes identified so far
for node, adjacent_nodes in edges.items():
    if len(adjacent_nodes) == 3:
        current_layer.add(node)
        eliminated_nodes.add(node)
    elif len(adjacent_nodes) == 2:
        eliminated_nodes.add(node)

while True:
    next_layer = set()
    for node in current_layer:
        for adjacent_node in edges[node]:
            if adjacent_node in eliminated_nodes:
                continue
            next_layer.add(adjacent_node)
    
    if len(next_layer) == 1:
        print(next_layer.pop())
        break
    eliminated_nodes |= current_layer
    current_layer = next_layer


# Part 2:
#
# 1) Assign coordinates to nodes. Start on any corner and walk the grid first along a
#    side and then zig zagging across the square.
# 2) Determine what coordinate transform to apply by comparing the provided coordinates
#    to the assigned coordinates.
# 3) Apply the transform to node 2026.






coords = {}  # key = id, value = (x,y) first assigned (not transformed)

def num_adjacent_assigned(node: int) -> int:
    num_adjacent = 0
    for adjacent in edges[node]:
        if adjacent in coords:
            num_adjacent += 1
    return num_adjacent

# Find a corner to start
node: int
for id, adjacent_nodes in edges.items():
    if len(adjacent_nodes) == 2:
        node = id
        coords[id] = (0, 0)
        break

# Walk the grid in a zigzag pattern to assign provisional coordinates to every node
x = 0
y = 0
x_incr = 1
first_side = True
last_side = False
while len(coords) < num_nodes:
    found = False
    row_end_node = None
    for candidate_next_node in edges[node]:
        if candidate_next_node in coords:
            continue

        # Traversing the top or bottom side
        if first_side or last_side:
            if node_type(candidate_next_node) is NodeType.INTERIOR:
                continue

            if node_type(candidate_next_node) is NodeType.CORNER:
                first_side = False

            node = candidate_next_node
            x += x_incr
            coords[node] = (x, y)
            found = True
            break

        # Always take a node with two neighbors already visited. This will always be
        # an interior node just below the previously traversed row.
        if num_adjacent_assigned(candidate_next_node) == 2:
            node = candidate_next_node
            x += x_incr
            coords[node] = (x, y)
            found = True
            break

        assert num_adjacent_assigned(candidate_next_node) == 1
        if node_type(candidate_next_node) in (NodeType.SIDE, NodeType.CORNER):
            row_end_node = candidate_next_node

    if not found:
        assert row_end_node is not None
        assert not first_side
        assert not last_side
        assert node_type(row_end_node) in (NodeType.SIDE, NodeType.CORNER)

        if node_type(row_end_node) is NodeType.CORNER:
            last_side = True

        if node_type(node) in (NodeType.SIDE, NodeType.CORNER): # First node of a new row
            y += 1
            x_incr *= -1
        else:  # Last node on a row
            x += x_incr
            coords[node] = (x, y)
        node = row_end_node
        coords[node] = (x, y)
        found = True

    if not found:
        raise RuntimeError('Something went wrong: No next node found')

# print(coords)

def coord_diff(c1: tuple[int, int], c2: tuple[int, int]) -> tuple[int, int]:
    """c1 - c2"""
    return (c1[0] - c2[0], c1[1] - c2[1])

if example:
    reference_coords = {
        1: (11,20),
        2: (10,22),
        3: (12,20),
    }
    def transform(coord: tuple[int, int]) -> tuple[int, int]:
        return (-coord[1] + 12, -coord[0] + 22)
else:
    reference_coords = {
        1: (47,30),
        2: (29,59),
        3: (56,35),
    }
    def transform(coord: tuple[int, int]) -> tuple[int, int]:
        return (-coord[1] + 60, coord[0] + 26)

for id, ref_coord in reference_coords.items():
    print(f"ID {id}: {coords[id]} - {ref_coord} = {coord_diff(transform(coords[id]), ref_coord)}")

print(transform(coords[7 if example else 2026]))