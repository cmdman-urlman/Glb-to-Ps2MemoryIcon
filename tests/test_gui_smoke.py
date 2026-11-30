"""GUI smoke test: builds the main window, loads a sample, waits for the
background conversion and renders a frame. Skipped when no display/OpenGL."""
import os
import time

import pytest

pytest.importorskip("PySide6")


@pytest.mark.skipif(os.environ.get("PS2ICON_SKIP_GUI") == "1", reason="GUI tests disabled")
def test_main_window_converts_sample(tmp_path):
    from PySide6.QtGui import QSurfaceFormat
    from PySide6.QtWidgets import QApplication

    from glb_to_ps2memoryicon.gui.preview_renderer import default_surface_format
    QSurfaceFormat.setDefaultFormat(default_surface_format())
    app = QApplication.instance() or QApplication([])
    from glb_to_ps2memoryicon.gui.main_window import MainWindow
    w = MainWindow()
    w.show()
    w.open_sample("waving_worm")
    deadline = time.time() + 20
    while w.result is None and time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert w.result is not None
    assert w.result.icn.shape_count == 6
    for mode in ("ps2", "original", "split", "browser"):
        w._set_mode(mode)
        img = w.viewport.grab_image()
        assert not img.isNull()
    # changing a setting triggers a new conversion
    w.anim_tab.shapes.setValue(4)
    deadline = time.time() + 20
    while (w.result is None or w.result.icn.shape_count != 4) and time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert w.result.icn.shape_count == 4
    # copy/delete icons with other animations: the pickers list every clip, preview and export work
    et = w.export_tab
    assert [et.copy_variant.itemData(i) for i in range(et.copy_variant.count())] == \
        ["normal", "static", "clip:0", "clip:1"]
    et.copy_variant.setCurrentIndex(et.copy_variant.findData("clip:1"))
    et.delete_variant.setCurrentIndex(et.delete_variant.findData("static"))
    w.preview_variant("copy")
    assert "copy icon" in w.status.text()
    assert not w.viewport.grab_image().isNull()
    et.out_dir.setText(str(tmp_path))
    et.folder.setText("WORM")
    w.do_export("folder")
    assert sorted(os.listdir(tmp_path / "WORM")) == ["copy.icn", "delete.icn", "icon.icn", "icon.sys"]
    assert "copy.icn" in et.log.toPlainText()
    w.close()
