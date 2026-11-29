"""Entry point for the packaged (PyInstaller) application.

    PS2IconStudio [model.glb]     start the GUI
    PS2IconStudio --selftest      import everything, convert a built-in sample and exit
                                  (exit code 0 = OK); used by the CI build to check the bundle
"""
import os
import sys
import tempfile

if not getattr(sys, "frozen", False):          # running from a source checkout
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def selftest() -> int:
    import importlib
    # the Qt libraries, PyOpenGL and every GUI module are bundled and import
    for mod in ("PySide6.QtWidgets", "PySide6.QtOpenGLWidgets", "OpenGL.GL", "ps2_icon_studio.gui.main_window"):
        importlib.import_module(mod)
    from ps2_icon_studio.core.converter import ConversionSettings, convert
    from ps2_icon_studio.core.glb_importer import load_glb
    from ps2_icon_studio.core.ps2_icn_reader import parse_icn
    from ps2_icon_studio.core.scene_evaluator import SceneEvaluator
    from ps2_icon_studio.sample_models import write_sample

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "robot.glb")
        write_sample("robot", path)
        model = load_glb(path)
        result = convert(model, SceneEvaluator(model), ConversionSettings())
        icn, rep = parse_icn(result.data, strict=True)
    ok = rep.end_offset == len(result.data) and icn.vertex_count > 0
    if sys.stdout is not None:
        print(f"selftest {'OK' if ok else 'FAILED'}: {icn.vertex_count} vertices, {icn.shape_count} shapes")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv[1:]:
        sys.exit(selftest())
    from ps2_icon_studio.gui.app import main
    sys.exit(main())
