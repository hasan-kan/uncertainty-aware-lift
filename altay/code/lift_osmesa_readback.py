import os


class IncompleteFramebuffer(RuntimeError):
    pass


def install():
    if os.environ.get("MUJOCO_GL") != "osmesa":
        return

    import mujoco
    import numpy as np
    from OpenGL import GL
    from OpenGL.error import GLError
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

    def render(self, width, height, camera_id=None, segmentation=False):
        bind(self)
        original_render(self, width, height, camera_id, segmentation)
        self._lift_last_render = (width, height, camera_id, segmentation)

    def read_rgb(self, width, height):
        bind(self)
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            raise IncompleteFramebuffer(f"OSMesa offscreen framebuffer eksik (GL status {status:#x}).")

        GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, 0)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        GL.glPixelStorei(GL.GL_PACK_ROW_LENGTH, 0)
        GL.glPixelStorei(GL.GL_PACK_SKIP_ROWS, 0)
        GL.glPixelStorei(GL.GL_PACK_SKIP_PIXELS, 0)
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        GL.glReadPixels(0, 0, width, height, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, rgba)

        # Keep RoboSuite's bottom-up RGB contract. The loader and evaluator flip it.
        return np.ascontiguousarray(rgba[:, :, :3])

    def read_pixels(self, width, height, depth=False, segmentation=False):
        if depth or segmentation:
            bind(self)
            return original_read(self, width, height, depth=depth, segmentation=segmentation)
        try:
            return read_rgb(self, width, height)
        except (IncompleteFramebuffer, GLError) as error:
            if isinstance(error, GLError) and error.err != GL.GL_INVALID_FRAMEBUFFER_OPERATION:
                raise
            last_render = getattr(self, "_lift_last_render", None)
            if last_render is None:
                raise

            # Recreate only MuJoCo's GL resources while the sim render lock is held.
            self.gl_ctx.make_current()
            self.con.free()
            self._set_mujoco_context_and_buffers()
            render(self, *last_render)
            rgb = read_rgb(self, width, height)
            print("OSMesa framebuffer recovered; rerendered the same camera.", flush=True)
            return rgb

    context._set_mujoco_context_and_buffers = setup
    context.render = render
    context.read_pixels = read_pixels
    context._lift_osmesa_readback = True
    print("OSMesa framebuffer yaması etkin (MSAA kapalı, doğrudan RGBA okuma).", flush=True)
