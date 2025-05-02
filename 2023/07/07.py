#!/usr/bin/env python3
"""
https://adventofcode.com/2023/day/7
"""

from __future__ import annotations

import collections
import enum
import re


# Strongest first
card_order_1 = ['A', 'K', 'Q', 'J', 'T', '9', '8', '7', '6', '5', '4', '3', '2']
card_order_2 = ['A', 'K', 'Q', 'T', '9', '8', '7', '6', '5', '4', '3', '2', 'J']


class HandType(enum.IntEnum):
    # In rank order, strongest first
    FIVE_OF_A_KIND = enum.auto()
    FOUR_OF_A_KIND = enum.auto()
    FULL_HOUSE = enum.auto()
    THREE_OF_A_KIND = enum.auto()
    TWO_PAIR = enum.auto()
    ONE_PAIR = enum.auto()
    HIGH_CARD = enum.auto()


class Hand:

    def __init__(self, hand: str, bid: int, part: int = 1):
        self.hand = hand
        self.bid = bid

        if part == 1:
            self._set_type_part_1()
            self.order = card_order_1
        else:
            self._set_type_part_2()
            self.order = card_order_2

    def __str__(self):
        return f'{self.hand} {self.bid}'

    def __repr__(self):
        return f'Hand({self.hand}, {self.bid})'

    def __lt__(self, other: Hand) -> bool:
        """lt(self, other) <-> self < other"""
        if self.type < other.type:
            return True
        elif self.type > other.type:
            return False
        else:
            for idx in range(5):
                if self.order.index(self.hand[idx]) < self.order.index(other.hand[idx]):
                    return True
                elif self.order.index(self.hand[idx]) > self.order.index(other.hand[idx]):
                    return False

        # I don't think we ever expect to get an equal hand
        assert False

    def _set_type_part_1(self) -> None:
        """Jokers have no special meaning in part 1"""
        handset = set(self.hand)

        counts = []
        for c in handset:
            counts.append(self.hand.count(c))
        counts = sorted(counts)

        if max(counts) == 5:
            self.type = HandType.FIVE_OF_A_KIND
        elif max(counts) == 4:
            self.type = HandType.FOUR_OF_A_KIND
        elif max(counts) == 3 and min(counts) == 2:
            self.type = HandType.FULL_HOUSE
        elif max(counts) == 3:
            self.type = HandType.THREE_OF_A_KIND
        elif counts[0] == 1 and counts[1] == 2 and counts[2] == 2:
            self.type = HandType.TWO_PAIR
        elif counts[-1] == 2:
            self.type = HandType.ONE_PAIR
        else:
            assert len(counts) == 5
            self.type = HandType.HIGH_CARD

    def _set_type_part_2(self) -> None:
        """Jokers are wild cards in part 2 for determining type"""
        handset = set(self.hand)

        counts = []
        d = collections.defaultdict(int)
        for c in handset:
            counts.append(self.hand.count(c))
            d[c] = self.hand.count(c)
        counts = sorted(counts)

        """
        possibilities:

        len(counts) == 1: FIVE_OF_A_KIND  # can't do any better than this
        len(counts) == 2:  # starts as FOUR_OF_A_KIND or FULL_HOUSE
            4, 1  <-- if any jokers, promote to five of a kind
            3, 2  <-- if any jokers, promote to five of a kind
        len(counts) == 3:  # starts as THREE_OF_A_KIND or TWO_PAIR
            3, 1, 1  <-- if any jokers, promote to four of a kind
            2, 2, 1  <-- if one joker, promote to full house. If two jokers, promote to four of a kind.
        len(counts) == 4:  # starts as ONE_PAIR
            2, 1, 1, 1  <-- if any joker, promote to three of a kind.
        len(counts) == 5:  # starts as HIGH_CARD
            1, 1, 1, 1, 1  <-- if any joker, promote to one pair.
        """
        if max(counts) == 5:
            self.type = HandType.FIVE_OF_A_KIND
        elif max(counts) == 4:
            if d['J'] > 0:
                self.type = HandType.FIVE_OF_A_KIND
            else:
                self.type = HandType.FOUR_OF_A_KIND
        elif max(counts) == 3 and min(counts) == 2:
            if d['J'] > 0:
                self.type = HandType.FIVE_OF_A_KIND
            else:
                self.type = HandType.FULL_HOUSE
        elif max(counts) == 3:
            if d['J'] > 0:
                self.type = HandType.FOUR_OF_A_KIND
            else:
                self.type = HandType.THREE_OF_A_KIND
        elif counts[0] == 1 and counts[1] == 2 and counts[2] == 2:
            if d['J'] == 2:
                self.type = HandType.FOUR_OF_A_KIND
            elif d['J'] == 1:
                self.type = HandType.FULL_HOUSE
            else:
                self.type = HandType.TWO_PAIR
        elif counts[-1] == 2:
            if d['J'] > 0:
                self.type = HandType.THREE_OF_A_KIND
            else:
                self.type = HandType.ONE_PAIR
        else:
            assert len(counts) == 5
            if d['J'] > 0:
                self.type = HandType.ONE_PAIR
            else:
                self.type = HandType.HIGH_CARD


part = 2
hands = []
with open('input') as f:
    for line in f:
        matches = re.match('([A-Z,0-9]{5}) ([0-9]+)', line)
        hands.append(Hand(matches[1], int(matches[2]), part=part))

hands = sorted(hands, reverse=True)

winnings = [h.bid * idx for idx, h in enumerate(hands, start=1)]

print(sum(winnings))

import IPython; IPython.embed()

# Input: List of hands and bids.

# Rank: weakest has rank 1, strongest has rank N for N cards
# Need to put cards in strenth order by following rules:
# 1) Type
# 2) Break ties by comparing individual cards, starting with the first.


# Total winnings: Sum of each hand's bid multiplied by its rank.
