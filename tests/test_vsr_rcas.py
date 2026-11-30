"""Optional FSR 1 RCAS post-sharpening pass after RTX VSR (framegen/fsr.py, framegen/io.py, framegen/settings.py)."""
from __future__ import annotations

import io as std_io
import time
from types import SimpleNamespace

from framegen import io
from framegen.fsr import FsrScaler
from framegen.menu import Menu, _wrap
from framegen.remote import Remote
from framegen.settings import BY_KEY, Settings


class _FakeGL:
    GL_TEXTURE0 = 0x84C0
    GL_FRAMEBUFFER = 0x8D40
    GL_DRAW_FRAMEBUFFER = 0x8CA9
    GL_COLOR_BUFFER_BIT = 0x4000
    GL_TEXTURE_2D = 0x0DE1
    GL_TRIANGLES = 0x0004

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __getattr__(self, name: str):
        def _record(*args):
            self.calls.append((name, *args))
        return _record


def _sink(*, scaler: str = "vsr", vsr_sharpness: object = "off", fsr: object = None,
          vsr: object = None, vsr_args: object = (1920, 1080, False), vsr_why: str = "no driver") -> io.GLWindowSink:
    sink = io.GLWindowSink.__new__(io.GLWindowSink)
    sink.settings = Settings({"scaler": scaler, "vsr_sharpness": vsr_sharpness})
    sink.fsr = fsr
    sink.vsr = vsr
    sink._vsr_args = vsr_args
    sink.vsr_why = vsr_why
    sink.unavailable = {}
    return sink


def test_vsr_sharpness_spec_menu_and_remote_coercion(tmp_path):
    spec = BY_KEY["vsr_sharpness"]
    assert spec.default == "off"
    assert spec.choices == ("off", 0.0, 0.25, 0.5, 1.0)
    assert spec.applies == ("scaler", ("vsr",))
    assert len(_wrap(spec.help, 780 - 2 * 26, 0.5, 1)) <= 4

    for scaler, expected in (("fsr", False), ("bilinear", False), ("vsr", True)):
        m = Menu(Settings({"scaler": scaler}))
        keys = [Menu._row_key(r) for p in [None] + m.sections() for r in m.page_rows(p)]
        assert ("vsr_sharpness" in keys) is expected

    st = Settings.load(tmp_path / "settings.json")
    r = Remote(st, lambda _k, _v: True, lambda _k: None, lambda: [],
               commands=std_io.StringIO("set vsr_sharpness 0\nset vsr_sharpness 1\n"), out=std_io.StringIO())
    for _ in range(100):
        if r._q.qsize() == 2:
            break
        time.sleep(0.005)
    r.poll()
    assert st.vsr_sharpness == 1.0 and isinstance(st.vsr_sharpness, float)


def test_vsr_rcas_and_name():
    fsr = SimpleNamespace()
    assert _sink(vsr_sharpness="off", fsr=fsr)._vsr_rcas() is None
    assert _sink(vsr_sharpness="off", fsr=fsr)._name("vsr") == "RTX VSR q2"
    assert _sink(vsr_sharpness=0.5, fsr=None)._vsr_rcas() is None
    assert _sink(vsr_sharpness=0.5, fsr=None)._name("vsr") == "RTX VSR q2"

    active = _sink(vsr_sharpness=0.25, fsr=fsr, vsr=SimpleNamespace(quality=4))
    assert active._vsr_rcas() == 0.25
    assert active._name("vsr") == "RTX VSR q4 + RCAS"


def test_vsr_sharpness_disabled_reasons():
    assert _sink(fsr=SimpleNamespace(), vsr=None, vsr_args=None, vsr_why="missing").disabled("vsr_sharpness") == (
        "RTX VSR isn't available: missing."
    )
    assert _sink(fsr=None, vsr_args=(1920, 1080, False)).disabled("vsr_sharpness") == (
        "FSR 1 couldn't start on this GPU."
    )
    assert _sink(fsr=SimpleNamespace(), vsr_args=(1920, 1080, False)).disabled("vsr_sharpness") is None


def test_vsr_draw_branches_between_rcas_and_blitter():
    calls: list[tuple] = []
    fsr = SimpleNamespace(sharpen=lambda *a: calls.append(("sharpen", *a)))
    blitter = SimpleNamespace(copy=lambda *a: calls.append(("copy", *a)))

    off_sink = _sink(vsr_sharpness="off", fsr=fsr)
    off_sink.blitter = blitter
    off_sink._vsr_render = lambda dw, dh: (11, 22)
    off_sink._vsr_draw(7, 10, 20, 2560, 1440)
    assert calls == [("copy", 11, 2560, 1440, 22, (0, 0, 2560, 1440), (10, 1460, 2570, 20), False)]

    calls.clear()
    on_sink = _sink(vsr_sharpness=0.25, fsr=fsr)
    on_sink.blitter = blitter
    on_sink._vsr_render = lambda dw, dh: (11, 22)
    on_sink._vsr_draw(7, 10, 20, 2560, 1440)
    assert calls == [("sharpen", 11, 7, 10, 20, 2560, 1440, 0.25)]


def test_fsr_scaler_sharpen_gl_calls():
    gl = _FakeGL()
    scaler = FsrScaler.__new__(FsrScaler)
    scaler.GL, scaler.sharpness = gl, 0.5
    scaler.vao, scaler.rcas, scaler.u_origin, scaler.u_sharp = 3, 9, 4, 5

    scaler.sharpen(src_tex=12, dst_fbo=8, x0=10, y0=20, dw=1920, dh=1080, sharpness=0.25)
    assert gl.calls == [
        ("glBindVertexArray", 3),
        ("glActiveTexture", _FakeGL.GL_TEXTURE0),
        ("glBindFramebuffer", _FakeGL.GL_FRAMEBUFFER, 8),
        ("glViewport", 10, 20, 1920, 1080),
        ("glUseProgram", 9),
        ("glUniform2i", 4, 10, 20),
        ("glUniform1f", 5, 0.25),
        ("glBindTexture", _FakeGL.GL_TEXTURE_2D, 12),
        ("glDrawArrays", _FakeGL.GL_TRIANGLES, 0, 3),
        ("glUseProgram", 0),
        ("glBindVertexArray", 0),
    ]

    gl.calls.clear()
    scaler.sharpen(src_tex=12, dst_fbo=0, x0=0, y0=0, dw=1280, dh=720)
    assert ("glUniform1f", 5, 0.5) in gl.calls


def test_write_look_plus_vsr_with_and_without_rcas():
    def _run(sharpness):
        gl = _FakeGL()
        events: list[tuple] = []
        sink = _sink(vsr_sharpness=sharpness, fsr=SimpleNamespace(
            sharpen=lambda *a: events.append(("sharpen", *a)),
        ))
        sink.GL = gl
        sink.glfw = SimpleNamespace(
            get_framebuffer_size=lambda _win: (2560, 1440),
            window_should_close=lambda _win: False,
        )
        sink.win = object()
        sink.dx = None
        sink.w, sink.h = 1920, 1080
        sink.fill = "fit"
        sink.mode = "vsr"
        sink.overlay = False
        sink.overlay_of = None
        sink._waited = -1
        sink._frame_no = 0
        sink.cmd = None
        sink.remote = None
        sink.panorama = None
        sink._panorama_on = lambda _fw, _fh: False
        sink.interop = SimpleNamespace(upload=lambda _frame: None)
        sink.looks = SimpleNamespace(current=lambda: {"name": "test"}, rev=1)
        sink.look_gl = SimpleNamespace(
            plan=lambda _cur, _rev: "plan",
            input_target=lambda dw, dh: (55, 66),
            draw=lambda *a: events.append(("look_draw", *a)),
        )
        sink.timer = SimpleNamespace(begin=lambda: 1, end=lambda q, label: events.append(("timer", label)))
        sink._vsr_render = lambda dw, dh: (33, 44)
        sink._draw_ui = lambda *a: None
        sink._present = lambda: None
        sink.settle = lambda: None
        sink._events = lambda: None

        sink.write(SimpleNamespace(is_cuda=True), "60 fps")
        return events, gl.calls

    on_events, on_gl = _run(0.5)
    assert on_events[0] == ("sharpen", 33, 66, 0, 0, 2560, 1440, 0.5)
    assert on_events[1] == ("look_draw", "plan", 55, True, 0, 0, 0, 2560, 1440, True, 1)
    assert on_events[2] == ("timer", "RTX VSR q2 + RCAS + look 2560x1440")
    assert ("glViewport", 0, 0, 2560, 1440) in on_gl

    off_events, _ = _run("off")
    assert [e for e in off_events if e[0] == "sharpen"] == []
    assert off_events[0] == ("look_draw", "plan", 33, False, 0, 0, 0, 2560, 1440, True, 1)
    assert off_events[1] == ("timer", "RTX VSR q2 + look 2560x1440")
