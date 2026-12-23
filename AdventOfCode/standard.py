"""
Standard utility functions for Advent of Code.

Includes helpers for file I/O, string parsing, list/array operations,
2D grids, geometry/math, and graph algorithms

Not all of these are used for all advent of code, but it is a nice collection
of things we do often (or algorithms which are computationally best)
"""

import math
import re
from typing import Any, Collection, Optional, Sequence, Tuple, Union

Number = Union[int, float]


# ==============================================================================
# SECTION: File Handling
# ==============================================================================

def read_lines(_txt_path: str) -> list[str]:
    """Read a text file and return a list of lines without trailing newlines, used for reading the input of the
    advent of code

    Args:
        _txt_path: Path to the input text file.

    Returns:
        A list of strings, one per line in the file.
    """
    with open(_txt_path, "r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


# =============================================================================
# SECTION: Permutation
# =============================================================================
def permutations_without_replacement_fixed_length(items: list, r: int) -> list:
    """Generate all permutations of a fixed length r without repeating elements.

    Each element from items can appear at most once in a given permutation.
    Order matters, so [1, 2] and [2, 1] are treated as distinct.

    Args:
        items (list): The sequence of elements to permute.
        r (int): The exact length of each permutation. Should be non-negative.

    Returns:
        list[list]: A list of all permutations of length r. Returns [[]]
            if r is 0, or [] if r exceeds len(items).

    Examples:
        permutations_without_replacement_fixed_length([1, 2, 3], 2)
        [[1, 2], [1, 3], [2, 1], [2, 3], [3, 1], [3, 2]]
        permutations_without_replacement_fixed_length(['a', 'b'], 0)
        [[]]
    """
    if r == 0:
        return [[]]

    result = []
    for i, item in enumerate(items):
        # Create a new list excluding the current item at index i
        remaining_items = items[:i] + items[i + 1:]
        for perm in permutations_without_replacement_fixed_length(remaining_items, r - 1):
            result.append([item] + perm)
    return result


def permutations_without_replacement_non_fixed_length(items: list, r: int) -> list:
    """Generate all permutations of length 0 up to r without repeating elements.

    Each element from items can appear at most once in a given permutation.
    Includes the empty permutation [] as well as all shorter permutations
    up to length r

    Args:
        items (list): The sequence of elements to permute.
        r (int): The maximum length of each permutation. Should be non-negative

    Returns:
        list[list]: A list of all permutations with lengths ranging from 0
            to r, inclusive.

    Examples:
        permutations_without_replacement_non_fixed_length([1, 2], 2)
        [[], [1], [1, 2], [2], [2, 1]]
        permutations_without_replacement_non_fixed_length(['a', 'b'], 1)
        [[], ['a'], ['b']]
    """
    if r == 0:
        return [[]]

    result = [[]]  # Start by including the empty permutation
    for i, item in enumerate(items):
        remaining_items = items[:i] + items[i + 1:]
        for perm in permutations_without_replacement_non_fixed_length(remaining_items, r - 1):
            result.append([item] + perm)
    return result


def permutations_with_replacement_fixed_length(items: list, r: int) -> list:
    """Generate all permutations of a fixed length with repeating elements allowed.

    Each element from items can be chosen multiple times in the same
    permutation

    Args:
        items (list): The sequence of elements to permute
        r (int): The exact length of each permutation. Should be non-negative

    Returns:
        list[list]: A list of all permutations of length r, allowing
            repeated elements. Returns [[]] if r is 0.

    Examples:
        permutations_with_replacement_fixed_length([1, 2], 2)
        [[1, 1], [1, 2], [2, 1], [2, 2]]
        permutations_with_replacement_fixed_length(['a', 'b'], 0)
        [[]]
    """
    if r == 0:
        return [[]]

    result = []
    for item in items:
        for perm in permutations_with_replacement_fixed_length(items, r - 1):
            result.append([item] + perm)
    return result


def permutations_with_replacement_non_fixed_length(items: list, r: int) -> list:
    """Generate all permutations of length 0 up to r with repeating elements allowed

    Each element from items can be chosen multiple times in the same
    permutation. Includes all permutations of size 0, 1, ..., r without
    producing duplicate shorter permutations.

    Args:
        items (list): The sequence of elements to permute.
        r (int): The maximum length of each permutation. Should be non-negative.

    Returns:
        list[list]: A list of all permutations with lengths ranging from 0
            to r, inclusive, ordered from shortest to longest.

    Examples:
        permutations_with_replacement_non_fixed_length([1, 2], 2)
        [[], [1], [2], [1, 1], [2, 1], [1, 2], [2, 2]]
        permutations_with_replacement_non_fixed_length(['a', 'b'], 1)
        [[], ['a'], ['b']]
    """
    if r == 0:
        return [[]]

    shorter_perms = permutations_with_replacement_non_fixed_length(items, r - 1)
    result = list(shorter_perms)  # Keep all shorter permutations once (including [])

    for perm in shorter_perms:
        if len(perm) == r - 1:  # Only extend the longest ones to avoid duplicates
            for item in items:
                result.append([item] + perm)

    return result


# ==============================================================================
# SECTION: Strings
# ==============================================================================

def str_find_all_numbers_in_string(s: str) -> list[int]:
    """Extract all sequences of digits from a string and return them as integers.

    Example:
        "123 45I67" -> [123, 45, 67]

    Args:
        s: Input string to scan.

    Returns:
        A list of integers found in the string.
    """
    return [int(num) for num in re.findall(r"\d+", s)]


def str_get_all_numbers_separated(_str: str) -> list[str]:
    """Return all digit sequences separated by non-digit characters as strings

    Args:
        _str: Input string to scan.

    Returns:
        A list of numeric substrings.
    """
    return re.findall(r"\d+", _str)


def str_get_all_numbers(_str: str) -> list[int]:
    """Extract every individual digit character in a string as an integer

    Args:
        _str: Input string to scan.

    Returns:
        A list of single-digit integers.
    """
    return [int(s) for s in _str if s.isdigit()]


def str_find_substring_locations(large_string: str, substring: str) -> list[int]:
    """Find all starting indices of a substring in a larger string (including overlaps).

    Args:
        large_string: The string to search in.
        substring: The substring to search for.

    Returns:
        A list of starting indices where the substring is found.
    """
    locations: list[int] = []
    start = 0
    while True:
        start = large_string.find(substring, start)
        if start == -1:
            break
        locations.append(start)
        start += 1
    return locations


def str_find_substring_locations_multiple(
    _large_string: str, _array_with_vals: Sequence[str]
) -> list[dict[str, Union[str, int]]]:
    """Find all start and inclusive end indices for multiple substrings.

    Example:
        test_str = "This is a test, when a test is a test, martijn is a test as well"
        str_find_substring_locations_multiple(test_str, ["test", "martijn"])

    Args:
        _large_string: The string to search in.
        _array_with_vals: Substrings to search for.

    Returns:
        A list of dicts with keys 'match', 'start', and 'end' (inclusive).
    """
    matches: list[dict[str, Union[str, int]]] = []
    for val in _array_with_vals:
        for loc in str_find_substring_locations(_large_string, val):
            matches.append({
                "match": val,
                "start": loc,
                "end": loc + len(val) - 1,
            })
    return matches


# ==============================================================================
# SECTION: Arrays & Lists
# ==============================================================================

def count_occurences_manual(lst: Sequence[Any], target: Any) -> int:
    """Count occurrences of a target value in a sequence manually

    Args:
        lst: Sequence to search.
        target: Value to count.

    Returns:
        Number of times target appears in lst.
    """
    count = 0
    for x in lst:
        if x == target:
            count += 1
    return count


def array_count_number_of_val(_array: Sequence[Any], _val: Any) -> int:
    """Count how many times a given value appears in an array

    Args:
        _array: Sequence to inspect.
        _val: Value to count.

    Returns:
        Number of occurrences of _val.
    """
    num_val = 0
    for val in _array:
        if val == _val:
            num_val += 1
    return num_val


def array_are_all_val_larger_than(
    _array: Sequence[Number], _minimum_value: Number
) -> Tuple[bool, Number, int]:
    """Check if all elements in a sequence are strictly greater than a minimum.

    Args:
        _array: Sequence of numeric values.
        _minimum_value: Lower threshold (exclusive).

    Returns:
        A tuple (all_larger, failing_value, failing_index).
        If all pass, returns (True, -1, -1).
    """
    for idx, val in enumerate(_array):
        if val <= _minimum_value:
            return False, val, idx
    return True, -1, -1


def array_are_all_val_smaller_than(
    _array: Sequence[Number], _maximum_value: Number
) -> Tuple[bool, Number, int]:
    """Check if all elements in a sequence are strictly less than a maximum.

    Args:
        _array: Sequence of numeric values.
        _maximum_value: Upper threshold (exclusive).

    Returns:
        A tuple (all_smaller, failing_value, failing_index).
        If all pass, returns (True, -1, -1).
    """
    for idx, val in enumerate(_array):
        if val >= _maximum_value:
            return False, val, idx
    return True, -1, -1


def array_get_all_numbers(_array: Sequence[str]) -> list[str]:
    """Retrieve all numeric string elements in a sequence.

    Args:
        _array: A sequence of strings.

    Returns:
        A list of elements where `val.isdigit()` is True.
    """
    return [val for val in _array if val.isdigit()]


def array_get_all_numbers_and_loc(_array: Sequence[str]) -> list[list[Union[str, int]]]:
    """Retrieve all numeric string elements along with their indices.

    Args:
        _array: A sequence of strings.

    Returns:
        A list of [value, index] pairs where value is a numeric string.
    """
    return [[val, i_val] for i_val, val in enumerate(_array) if val.isdigit()]


def array_get_all_val(_array: Sequence[Any], _vals: Collection[Any]) -> list[Any]:
    """Retrieve all elements in _array that are present in _vals. so we can pass a series of values to it and
    find them insize of the _array

    Args:
        _array: Sequence of elements.
        _vals: Collection of values to include.

    Returns:
        A list of matching elements.
    """
    return [val for val in _array if val in _vals]


def array_get_all_val_and_loc(
    _array: Sequence[Any], _vals: Collection[Any]
) -> list[list[Any]]:
    """Retrieve all elements in `_array` that are in `_vals`, with their indices.

    Args:
        _array: Sequence of elements.
        _vals: Collection of values to include.

    Returns:
        A list of [value, index] pairs.
    """
    return [[val, i_val] for i_val, val in enumerate(_array) if val in _vals]


def array_get_all_non_val(
    _array: Sequence[Any], _vals_arent_in: Collection[Any]
) -> list[Any]:
    """Retrieve all elements in _array that are not present in _vals_arent_in

    Args:
        _array: Sequence of elements.
        _vals_arent_in: Collection of values to exclude.

    Returns:
        A list of non-excluded elements.
    """
    return [val for val in _array if val not in _vals_arent_in]


def array_get_all_non_val_and_loc(
    _array: Sequence[Any], _vals_arent_in: Collection[Any]
) -> list[list[Any]]:
    """Retrieve all elements not in _vals_arent_in, along with their indices.

    Args:
        _array: Sequence of elements.
        _vals_arent_in: Collection of values to exclude.

    Returns:
        A list of [value, index] pairs.
    """
    return [[val, i_val] for i_val, val in enumerate(_array) if val not in _vals_arent_in]


# ==============================================================================
# SECTION: Geometry & Rectangles
# ==============================================================================

def math_is_point_in_rectangle(
    px: Number, py: Number, x1: Number, y1: Number, x2: Number, y2: Number
) -> bool:
    """Check if a point (px, py) lies inside or on the boundary of a rectangle.

    Args:
        px: Point x-coordinate.
        py: Point y-coordinate.
        x1: Left x-coordinate of the rectangle.
        y1: Bottom y-coordinate of the rectangle.
        x2: Right x-coordinate of the rectangle.
        y2: Top y-coordinate of the rectangle.

    Returns:
        True if the point is within [x1, x2] and [y1, y2], else False.
    """
    return x1 <= px <= x2 and y1 <= py <= y2


def math_get_manhattan_distances_between_rectangles(
    x1: Number,
    y1: Number,
    x2: Number,
    y2: Number,
    x3: Number,
    y3: Number,
    x4: Number,
    y4: Number,
) -> Tuple[Number, Number]:
    """Calculate the horizontal and vertical gap (dx, dy) between two rectangles.

    Args:
        x1, y1: Bottom-left corner of the first rectangle.
        x2, y2: Top-right corner of the first rectangle.
        x3, y3: Bottom-left corner of the second rectangle.
        x4, y4: Top-right corner of the second rectangle.

    Returns:
        A tuple (dx, dy) representing the minimum axis-aligned gaps (0 if overlapping).
    """
    dx = max(x3 - x2, x1 - x4, 0)
    dy = max(y3 - y2, y1 - y4, 0)
    return dx, dy


def math_euclidean_distance_between_two_rectangles(
    x1: Number,
    y1: Number,
    x2: Number,
    y2: Number,
    x3: Number,
    y3: Number,
    x4: Number,
    y4: Number,
) -> float:
    """Calculate the shortest Euclidean distance between two axis-aligned rectangles

    Args:
        x1, y1: Bottom-left corner of the first rectangle.
        x2, y2: Top-right corner of the first rectangle.
        x3, y3: Bottom-left corner of the second rectangle.
        x4, y4: Top-right corner of the second rectangle.

    Returns:
        The Euclidean distance (0.0 if the rectangles overlap).
    """
    dx, dy = math_get_manhattan_distances_between_rectangles(
        x1, y1, x2, y2, x3, y3, x4, y4
    )
    return math.sqrt(dx * dx + dy * dy)


def math_manhattan_distance_between_two_rectangles(
    x1: Number,
    y1: Number,
    x2: Number,
    y2: Number,
    x3: Number,
    y3: Number,
    x4: Number,
    y4: Number,
) -> Number:
    """Calculate the Manhattan distance between two axis-aligned rectangles

    Args:
        x1, y1: Bottom-left corner of the first rectangle.
        x2, y2: Top-right corner of the first rectangle.
        x3, y3: Bottom-left corner of the second rectangle.
        x4, y4: Top-right corner of the second rectangle.

    Returns:
        The Manhattan distance dx + dy (0 if the rectangles overlap).
    """
    dx, dy = math_get_manhattan_distances_between_rectangles(
        x1, y1, x2, y2, x3, y3, x4, y4
    )
    return dx + dy


# ==============================================================================
# SECTION: Grids (2D)
# ==============================================================================

def grid_get_all_neighbours(
    _grid: Sequence[Sequence[Any]], _xco: int, _yco: int, _allow_diagonal: bool
) -> list[Any]:
    """Get all valid neighboring values around a cell (x, y) in a 2D grid.

    Args:
        _grid: 2D grid indexed as _grid[y][x]
        _xco: Column index (x)
        _yco: Row index (y)
        _allow_diagonal: Include diagonal neighbors if True; orthogonal only if False

    Returns:
        A list of neighboring cell values within grid bounds.
    """
    if _allow_diagonal:
        bord = [[1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1], [0, 1], [1, 1]]
    else:
        bord = [[1, 0], [0, -1], [-1, 0], [0, 1]]

    w_grid = len(_grid[0])
    h_grid = len(_grid)

    all_val: list[Any] = []
    for dx, dy in bord:
        xcheck = _xco + dx
        ycheck = _yco + dy
        if 0 <= xcheck < w_grid and 0 <= ycheck < h_grid:
            all_val.append(_grid[ycheck][xcheck])
    return all_val


def grid_get_all_neighbours_range(
    _grid: Sequence[Sequence[Any]],
    _x1: int,
    _y1: int,
    _x2: int,
    _y2: int,
    _allow_diagonal: bool,
) -> list[Any]:
    """Get all unique bordering values around a rectangular range in a 2D grid.

    Args:
        _grid: 2D grid indexed as _grid[y][x]
        _x1, _y1: Top-left corner of the rectangle (inclusive)
        _x2, _y2: Bottom-right corner of the rectangle (inclusive)
        _allow_diagonal: Include diagonal neighbors if True; orthogonal only if False

    Returns:
        A list of unique bordering cell values outside the rectangle and inside the grid.
    """
    if _allow_diagonal:
        bord = [[1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1], [0, 1], [1, 1]]
    else:
        bord = [[1, 0], [0, -1], [-1, 0], [0, 1]]

    w_grid = len(_grid[0])
    h_grid = len(_grid)

    all_coor: list[list[int]] = []
    for xco in range(_x1, _x2 + 1):
        for yco in range(_y1, _y2 + 1):
            for dx, dy in bord:
                xcheck = xco + dx
                ycheck = yco + dy
                if math_is_point_in_rectangle(
                    xcheck, ycheck, 0, 0, w_grid - 1, h_grid - 1
                ) and not math_is_point_in_rectangle(
                    xcheck, ycheck, _x1, _y1, _x2, _y2
                ):
                    if [xcheck, ycheck] not in all_coor:
                        all_coor.append([xcheck, ycheck])
    return [_grid[coor[1]][coor[0]] for coor in all_coor]


def grid_get_all_numbers_and_loc(_grid: Sequence[str]) -> list[list[int]]:
    """Find all horizontal multi-digit numbers and their locations in a character grid.

    Example:
        A row "..123...." at y=0 returns [[123, 2, 0, 3]].

    Args:
        _grid: Sequence of equal-length strings representing rows.

    Returns:
        A list of [number, x1, y1, length] entries.
    """
    w_grid = len(_grid[0])
    h_grid = len(_grid)

    all_val: list[list[int]] = []
    for yco in range(h_grid):
        xcomin = 0
        for xco in range(w_grid):
            if xco < xcomin:
                continue
            if _grid[yco][xco].isdigit():
                x1, y1 = xco, yco
                x2 = -1
                for xn in range(xco, w_grid):
                    if not _grid[yco][xn].isdigit():
                        x2 = xn
                        break
                if x2 == -1:
                    x2 = w_grid
                all_val.append([int(_grid[y1][x1:x2]), x1, y1, x2 - x1])
                xcomin = x2

    return all_val


def grid_get_all_loc_of_val(
    _grid: Sequence[Sequence[Any]], _val: Collection[Any]
) -> list[list[Any]]:
    """Get all locations of values present in `_val` within a 2D grid.

    Args:
        _grid: 2D grid indexed as _grid[y][x].
        _val: Collection of target values (e.g., ['#', 'x', '7']).

    Returns:
        A list of [value, x, y] entries.
    """
    w_grid = len(_grid[0])
    h_grid = len(_grid)

    return [
        [_grid[yco][xco], xco, yco]
        for yco in range(h_grid)
        for xco in range(w_grid)
        if _grid[yco][xco] in _val
    ]


def grid_get_all_loc_of_non_val(
    _grid: Sequence[Sequence[Any]], _val: Collection[Any]
) -> list[list[Any]]:
    """Get all locations of values NOT present in `_val` within a 2D grid.

    Args:
        _grid: 2D grid indexed as _grid[y][x].
        _val: Collection of values to exclude.

    Returns:
        A list of [value, x, y] entries.
    """
    w_grid = len(_grid[0])
    h_grid = len(_grid)

    return [
        [_grid[yco][xco], xco, yco]
        for yco in range(h_grid)
        for xco in range(w_grid)
        if _grid[yco][xco] not in _val
    ]


# ==============================================================================
# SECTION: Number Theory (GCD / LCM)
# ==============================================================================

def gcd(a: int, b: int) -> int:
    """Compute the greatest common divisor of two integers (so what can we divide both numbers by?)

    Args:
        a: First integer.
        b: Second integer.

    Returns:
        The greatest common divisor of a and b.
    """
    while b:
        a, b = b, a % b
    return a


def lcm_of_two_numbers(a: int, b: int) -> int:
    """Compute the least common multiple of two integers, so which number is in both these numbers there multiplication
    table

    Args:
        a: First integer
        b: Second integer

    Returns:
        The least common multiple of a and b.
    """
    return abs(a * b) // gcd(a, b)


def lcm_of_list(numbers: Sequence[int]) -> Optional[int]:
    """Compute the least common multiple of a sequence of integers

    Args:
        numbers: Sequence of integers.

    Returns:
        The LCM of all numbers, or None if the sequence is empty
    """
    if not numbers:
        return None
    result = numbers[0]
    for num in numbers[1:]:
        result = lcm_of_two_numbers(result, num)
    return result


# ==============================================================================
# SECTION: Graph Algorithms
# ==============================================================================

def floyd_warshall(graph: Sequence[Sequence[Number]]) -> list[list[float]]:
    """Compute shortest paths between all pairs of nodes in a node graph using Floyd-Warshall.

    Expects an adjacency matrix where graph[i][j] is the edge weight from node i
    to node j. A value of 0 indicates no direct edge (for i != j).

    Args:
        graph: Square adjacency matrix of edge weights.

    Returns:
        A 2D matrix of shortest path distances, with float('inf') where unreachable.
    """
    n = len(graph)
    dist: list[list[float]] = [
        [float("inf") if i != j else 0.0 for j in range(n)] for i in range(n)
    ]

    for i in range(n):
        for j in range(n):
            if graph[i][j] != 0:
                dist[i][j] = float(graph[i][j])

    for k in range(n):
        for i in range(n):
            for j in range(n):
                if (
                    dist[i][k] != float("inf")
                    and dist[k][j] != float("inf")
                    and dist[i][k] + dist[k][j] < dist[i][j]
                ):
                    dist[i][j] = dist[i][k] + dist[k][j]

    return dist






if __name__ == "__main__":
    sample_graph = [
        [0, 3, 0, 0, 0],
        [0, 0, 8, 5, -4],
        [0, 0, 0, 0, 0],
        [0, 0, 2, 0, 4],
        [0, 0, 0, 0, 0],
    ]
    result = floyd_warshall(sample_graph)
    for row in result:
        print(row)