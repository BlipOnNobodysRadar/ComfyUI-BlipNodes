"""ComfyUI v0.45 drop-in. Both hooks live only in this interpreter."""
import os

import folder_paths
from comfy.cli_args import args
from comfy_api.latest import ComfyExtension, io, ui

from . import fast_h3_vae, fast_nvenc
from .fast_h3_dit import H3FastDiTApply
from nodes import VAEDecode

class H3FastSaveVideoNVENC(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3FastSaveVideoNVENC", display_name="H3 Fast Save Video (NVENC)",
            category="video", is_output_node=True,
            inputs=[io.Video.Input("video"), io.String.Input("filename_prefix", default="video/ComfyUI"),
                    io.Combo.Input("container", options=["mp4", "mkv"]),
                    io.Combo.Input("encoder", options=["h264_nvenc", "libx264", "hevc_nvenc", "av1_nvenc"]),
                    io.Int.Input("quality", default=18, min=0, max=51)],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo], outputs=[io.Video.Output("video")])

    @classmethod
    def execute(cls, video, filename_prefix, container, encoder, quality):
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(), *video.get_dimensions())
        name = f"{name}_{counter:05}_.{container}"
        path = os.path.join(folder, name)
        metadata = {}
        if not args.disable_metadata:
            metadata.update(cls.hidden.extra_pnginfo or {})
            if cls.hidden.prompt is not None:
                metadata["prompt"] = cls.hidden.prompt
        cls_video = fast_nvenc.video.VideoFromComponents
        # Comfy has a native AV1 codec ID. Explicit HEVC shares H.264's MP4/MKV
        # container configuration and selects its separate encoder in accelerated_save.
        codec = "av1" if encoder == "av1_nvenc" else "h264"
        if type(video) is cls_video:
            method = cls_video.save_to
            original = method.__wrapped__ if getattr(method, "_h3_fastpath", False) else method
            fast_nvenc.accelerated_save(original, video, path, container, codec, metadata or None,
                                        crf=quality, encoder=encoder)
        else:
            if encoder == "hevc_nvenc":
                raise ValueError("Explicit HEVC output requires a CreateVideo tensor input")
            video.save_to(path, format=container, codec=codec, metadata=metadata or None, crf=quality)
        return io.NodeOutput(video, ui=ui.PreviewVideo([ui.SavedResult(name, subfolder, io.FolderType.output)]))


class FastPath(ComfyExtension):
    async def get_node_list(self):
        return [H3FastSaveVideoNVENC]


async def comfy_entrypoint():
    return FastPath()


class H3FastVAEDecode(VAEDecode):
    """Explicit workflow name for the existing v1 H3 VAE decode hook."""


# The stock loader selects the class registry first. Keep the original v1
# extension entry point available to clients which call it directly.
NODE_CLASS_MAPPINGS = {
    "H3FastSaveVideoNVENC": H3FastSaveVideoNVENC,
    "H3FastVAEDecode": H3FastVAEDecode,
    "H3FastDiTApply": H3FastDiTApply,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3FastSaveVideoNVENC": "H3 Fast Save Video (NVENC)",
    "H3FastVAEDecode": "H3 Fast VAE Decode",
    "H3FastDiTApply": "H3 Fast DiT Apply",
}


fast_h3_vae.install(fast_nvenc.prepare_hooks())
