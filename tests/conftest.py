"""Shared pytest setup.

Figures in tests must never open a window. Without this, matplotlib may pick an
interactive backend (TkAgg on Windows), which fails on machines with an incomplete
Tcl/Tk install. Agg renders to files only, the same as on CI.
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")
