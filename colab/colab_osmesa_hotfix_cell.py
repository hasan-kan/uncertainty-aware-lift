#@title OSMesa framebuffer düzeltmesi
# 3. adımın yazdığı pilot betiğini mevcut çalışma zamanında günceller.
if not worker_path.is_file():
    raise RuntimeError("Önce 3. adımda Pilot betiği hücresini çalıştır.")

render_fix = r'''
import os


def install():
    if os.environ.get("MUJOCO_GL") != "osmesa":
        return

    import mujoco
    import numpy as np
    from OpenGL import GL
    from robosuite.utils.binding_utils import MjRenderContext

    context = MjRenderContext
    if getattr(context, "_lift_osmesa_readback", False):
        return
    original_setup = context._set_mujoco_context_and_buffers
    original_render = context.render
    original_read = context.read_pixels

    def setup(self):
        # Read the single-sample color attachment directly, without a resolve blit.
        self.model._model.vis.quality.offsamples = 0
        original_setup(self)
        if self.con.offSamples:
            raise RuntimeError("OSMesa framebuffer tek örneğe geçirilemedi.")

    def bind(self):
        self.gl_ctx.make_current()
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)

    def render(self, *args, **kwargs):
        bind(self)
        return original_render(self, *args, **kwargs)

    def read_pixels(self, width, height, depth=False, segmentation=False):
        bind(self)
        if depth or segmentation:
            return original_read(self, width, height, depth=depth, segmentation=segmentation)
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("OSMesa offscreen framebuffer eksik.")

        GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, 0)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        GL.glPixelStorei(GL.GL_PACK_ROW_LENGTH, 0)
        GL.glPixelStorei(GL.GL_PACK_SKIP_ROWS, 0)
        GL.glPixelStorei(GL.GL_PACK_SKIP_PIXELS, 0)
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        GL.glReadPixels(0, 0, width, height, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, rgba)

        # Keep RoboSuite's bottom-up RGB contract. The loader and evaluator flip it.
        return np.ascontiguousarray(rgba[:, :, :3])

    context._set_mujoco_context_and_buffers = setup
    context.render = render
    context.read_pixels = read_pixels
    context._lift_osmesa_readback = True
    print("OSMesa framebuffer yaması etkin (MSAA kapalı, doğrudan RGBA okuma).", flush=True)
'''
(worker_path.parent / "lift_osmesa_readback.py").write_text(render_fix, encoding="utf-8")

worker = worker_path.read_text(encoding="utf-8")
anchor = "    env = suite.make(env_name=metadata[\"env_name\"], **env_kwargs)\n"
hook = "    from lift_osmesa_readback import install\n    install()\n"
if hook not in worker:
    if worker.count(anchor) != 1:
        raise RuntimeError("Pilot betiğinde ortam kurulum satırı bulunamadı.")
    worker_path.write_text(worker.replace(anchor, hook + anchor, 1), encoding="utf-8")
print("Yama hazır. Aynı oturumda 5. adımı tekrar çalıştır.")
