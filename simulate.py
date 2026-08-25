"""Compatibility entry point for :mod:`simulation`.

Use ``python simulation.py --weights RUN.npz`` in new scripts.  This small
wrapper keeps the former filename importable while deliberately forwarding to
the strict checkpoint-required command; it has no paper coefficients or
implicit pattern argument.
"""

from simulation import main


if __name__ == "__main__":
    main()
