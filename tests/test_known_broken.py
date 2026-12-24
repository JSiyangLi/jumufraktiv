"""Executable records of defects that are known, reproduced, and not yet fixed.

Every test here is marked ``xfail(strict=True)`` and asserts the correct
behaviour. While the defect exists the suite stays green. When a change fixes it,
the test passes, which strict mode reports as a failure, so the record has to be
taken out. The test then moves, unmarked, to the file of its subject.

There is no record at present.
"""
