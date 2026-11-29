"""Run with:  python -m ps2_icon_studio [model.glb]
Command line conversion:  python -m ps2_icon_studio.cli --help"""
import sys

from .gui.app import main

if __name__ == "__main__":
    sys.exit(main())
