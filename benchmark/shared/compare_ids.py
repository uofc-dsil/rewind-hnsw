"""Compares returned neighbor IDs across systems for each search width.

    python3 compare_ids.py <folder>

Reads <system>-ef<width>.txt files written by bench.cpp --save-ids (one line of space-separated
labels per request) and prints how many requests differ for every pair of systems at each width.
"""

import sys
from pathlib import Path


def read_answers(folder):
    """Loads <system>-ef<width>.txt files in folder into {ef: {system: [lines...]}}."""
    answers = {}
    for path in sorted(folder.glob("*-ef*.txt")):
        system, width = path.stem.rsplit("-ef", 1)
        file_lines = path.read_text(encoding="utf-8").splitlines()
        systems_at_width = answers.setdefault(int(width), {})
        systems_at_width[system] = file_lines
    return answers


def count_differing(first_lines, second_lines):
    """Counts positions where two lists of per-request label lines differ."""
    differing = 0
    for first_line, second_line in zip(first_lines, second_lines):
        if first_line != second_line:
            differing += 1
    return differing


def compare(folder):
    """Compares every pair of systems at each search width in folder and returns summary lines.
    Exits if two systems answered a different number of requests at the same width."""
    folder = Path(folder)
    answers = read_answers(folder)

    lines = []
    for width in sorted(answers):
        systems = sorted(answers[width])
        for position, first in enumerate(systems):
            for second in systems[position + 1 :]:
                first_lines = answers[width][first]
                second_lines = answers[width][second]
                if len(first_lines) != len(second_lines):
                    sys.exit(
                        f"{folder}: {first} and {second} answered a different number of requests "
                        f"at width {width}"
                    )
                differing = count_differing(first_lines, second_lines)
                lines.append(
                    f"{folder.name}  ef {width}  {first} and {second}: "
                    f"{differing} of {len(first_lines)} requests differ"
                )
    return lines


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for line in compare(sys.argv[1]):
        print(line)
