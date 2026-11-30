"""Entry point for the packaged (PyInstaller) application.

    Glb-to-Ps2MemoryIcon [model.glb]     start the GUI
    Glb-to-Ps2MemoryIcon --selftest      import everything, convert a built-in sample and exit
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
    for mod in ("PySide6.QtWidgets", "PySide6.QtOpenGLWidgets", "OpenGL.GL", "glb_to_ps2memoryicon.gui.main_window"):
        importlib.import_module(mod)
    from glb_to_ps2memoryicon.core.converter import ConversionSettings, convert
    from glb_to_ps2memoryicon.core.glb_importer import load_glb
    from glb_to_ps2memoryicon.core.ps2_icn_reader import parse_icn
    from glb_to_ps2memoryicon.core.scene_evaluator import SceneEvaluator
    from glb_to_ps2memoryicon.sample_models import write_sample

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "robot.glb")
        write_sample("robot", path)
        model = load_glb(path)
        result = convert(model, SceneEvaluator(model), ConversionSettings())
        icn, rep = parse_icn(result.data, strict=True)
    import glb_to_ps2memoryicon.gui as gui_pkg
    icon = os.path.join(os.path.dirname(gui_pkg.__file__), "resources", "app_icon.png")
    ok = rep.end_offset == len(result.data) and icn.vertex_count > 0 and os.path.exists(icon)
    if sys.stdout is not None:
        print(f"selftest {'OK' if ok else 'FAILED'}: {icn.vertex_count} vertices, {icn.shape_count} shapes")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv[1:]:
        sys.exit(selftest())
    from glb_to_ps2memoryicon.gui.app import main
    sys.exit(main())
