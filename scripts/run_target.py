"""Analyse one TIC target end to end.

  .venv/bin/python -I scripts/run_target.py 261136679 --sectors 1 --tag calib_piMen
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root (tesspipe)

import argparse
import warnings

warnings.filterwarnings("ignore")

from tesspipe.pipeline import run_target

ap = argparse.ArgumentParser()
ap.add_argument("tic", type=int)
ap.add_argument("--sectors", type=str, default=None, help="comma-separated sector list")
ap.add_argument("--max-sectors", type=int, default=None)
ap.add_argument("--tag", type=str, default=None)
ap.add_argument("--no-pixel", action="store_true")
ap.add_argument("--no-triceratops", action="store_true")
ap.add_argument("--triceratops-on-fp", action="store_true", help="run TRICERATOPS even if vetting already failed")
a = ap.parse_args()
secs = [int(s) for s in a.sectors.split(",")] if a.sectors else None
run_target(a.tic, sectors=secs, max_sectors=a.max_sectors, tag=a.tag, do_pixel=not a.no_pixel,
           do_triceratops=not a.no_triceratops, triceratops_on_fp=a.triceratops_on_fp)
