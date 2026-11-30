"""Run with:  python -m glb_to_ps2memoryicon [model.glb]
Command line conversion:  python -m glb_to_ps2memoryicon.cli --help"""
import sys

from .gui.app import main

if __name__ == "__main__":
    sys.exit(main())
