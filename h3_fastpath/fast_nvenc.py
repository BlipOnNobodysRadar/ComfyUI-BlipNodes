"""Accelerate the RGB tensor path of ComfyUI's video writer."""
from contextlib import contextmanager
import errno
from fractions import Fraction
from functools import wraps
import inspect
import io
import json
import logging
import math
import os
from pathlib import Path
import tempfile

import av
import torch
from comfy.cli_args import args
from comfy_api.latest._input_impl import video_types as video

LOG = logging.getLogger(__name__)
SOFTWARE_ENCODER = {"h264_nvenc": "libx264", "hevc_nvenc": "libx265", "av1_nvenc": "libsvtav1"}
# Bound conversion scratch to 32 MiB of FP32 + uint8 RGB, or one large frame.
CONVERSION_BYTES = 32 << 20
AV_INT_MAX = (1 << 31) - 1


def rgb8(images):
    # The input may be a strided view of the VAE output.
    work = images.detach().to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
    return work.clamp_(0, 1).mul_(255).add_(0.5).to(torch.uint8).cpu().numpy()


def nvidia_available():
    return not args.cpu and torch.version.cuda is not None and torch.cuda.is_available()


def open_video_stream(output, encoder, rate, width, height, quality, preset):
    stream = output.add_stream(encoder, rate=rate)
    stream.width, stream.height = width, height
    stream.pix_fmt = "yuv420p"
    if encoder.endswith("_nvenc"):
        stream.options = {"preset": "p4", "rc": "vbr", "cq": str(quality), "b": "0"}
    elif encoder == "libsvtav1":
        stream.options = video.video_encoder_options(video.VideoCodec.AV1, quality)
    elif encoder == "libx265" and quality == 0:
        stream.options = {"preset": "veryfast", "x265-params": "lossless=1"}
    else:
        stream.options = {"preset": preset or "veryfast", "crf": str(quality), "threads": "0"}
    video.set_video_color_properties(stream.codec_context, "sRGB")
    # add_stream merely allocates the context. Check driver, resolution and format
    # before starting the muxer, adding audio, converting frames or writing a header.
    stream.codec_context.open()
    return stream


class HardwareEncoderError(Exception):
    """Failure in the NVENC codec itself, eligible for a fresh software attempt."""


def codec_call(hardware, fn, *args):
    if not hardware:
        return fn(*args)
    try:
        return fn(*args)
    except (av.error.ExitError, InterruptedError, MemoryError):
        raise
    except (av.FFmpegError, ValueError, OSError, RuntimeError) as exc:
        if getattr(exc, "errno", None) in (errno.EINTR, errno.ECANCELED, errno.ENOSPC,
                                           errno.EROFS, getattr(errno, "EDQUOT", -9999)):
            raise
        raise HardwareEncoderError(str(exc)) from exc


@contextmanager
def staged_output(path):
    if not isinstance(path, (str, os.PathLike)):
        # PyAV also accepts BytesIO. Commit only the successful compressed stream.
        with io.BytesIO() as staged:
            yield staged
            path.write(staged.getbuffer())
            if isinstance(path, io.BytesIO):
                path.truncate()
        return
    dest = Path(path)
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".h3-", suffix=dest.suffix, delete=False) as f:
        staged = Path(f.name)
    try:
        yield staged
        os.replace(staged, dest)
    finally:
        staged.unlink(missing_ok=True)


def encode(output, stream, components, rate, metadata, hardware=False):
    if components.metadata and not args.disable_metadata:
        for key, value in components.metadata.items():
            output.metadata[key] = value if isinstance(value, str) else json.dumps(value)
    for key, value in (metadata or {}).items():
        output.metadata[key] = json.dumps(value)
    audio = components.audio
    if audio:
        hz = int(audio["sample_rate"])
        samples = math.ceil(len(components.images) * hz / rate)
        waveform = audio["waveform"][0, :, :samples]
        layout = {1: "mono", 2: "stereo", 6: "5.1"}[waveform.shape[0]]
        audio_stream = output.add_stream("aac", rate=hz, layout=layout)
    scaler = av.video.reformatter.VideoReformatter()
    images = components.images
    frames_per_chunk = max(1, CONVERSION_BYTES // (5 * images[0].numel()))
    for start in range(0, len(images), frames_per_chunk):
        for pixels in rgb8(images[start:start + frames_per_chunk]):
            frame = av.VideoFrame.from_numpy_buffer(pixels, format="rgb24")
            frame = scaler.reformat(frame, format="yuv420p", dst_colorspace=video.BT709_NCL)
            video.set_video_color_properties(frame, "sRGB")
            output.mux(codec_call(hardware, stream.encode, frame))
        del pixels
    output.mux(codec_call(hardware, stream.encode, None))
    if audio:
        frame = av.AudioFrame.from_ndarray(waveform.detach().float().cpu().contiguous().numpy(),
                                           format="fltp", layout=layout)
        frame.sample_rate, frame.pts = hz, 0
        output.mux(audio_stream.encode(frame))
        output.mux(audio_stream.encode(None))


def accelerated_save(original, self, path, format=video.VideoContainer.AUTO, codec=video.VideoCodec.AUTO,
                     metadata=None, bit_depth=None, crf=None, color_space=None, preset=None,
                     chroma_subsampling=None, *, encoder="auto"):
    kwargs, container, codec_id = video.video_output_config(path, format, codec)
    components = self.get_components()
    images = components.images
    depth = self.get_bit_depth() if bit_depth is None else bit_depth
    color = self.get_color_space() if color_space is None else color_space
    chroma = self.get_chroma_subsampling() if chroma_subsampling is None else chroma_subsampling
    explicit_other_codec = encoder in ("hevc_nvenc", "av1_nvenc")
    if (container not in (video.VideoContainer.MP4, video.VideoContainer.MKV)
            or (codec_id != video.VideoCodec.H264 and not explicit_other_codec) or depth > 8 or color != "sRGB"
            or components.alpha is not None or chroma not in (None, "420")
            or images.ndim != 4 or images.shape[-1] != 3 or min(images.shape) == 0
            or images.shape[1] % 2 or images.shape[2] % 2 or not images.is_floating_point()
            or (components.audio and components.audio["waveform"].shape[1] not in (1, 2, 6))):
        if encoder == "hevc_nvenc":
            raise ValueError("HEVC output requires an even-sized 8-bit SDR RGB tensor video with 4:2:0 chroma")
        return original(self, path, format, codec, metadata, bit_depth, crf, color_space, preset, chroma_subsampling)

    rate = components.frame_rate
    if not isinstance(rate, Fraction):
        rate = Fraction(str(rate))
    if not (-AV_INT_MAX - 1 <= rate.numerator <= AV_INT_MAX and rate.denominator <= AV_INT_MAX):
        rate = Fraction(round(float(rate) * 1000), 1000)
    quality = 18 if crf is None else crf
    hardware = "h264_nvenc" if encoder in ("auto", "libx264") else encoder
    encoders = [SOFTWARE_ENCODER[hardware]]
    if encoder != "libx264" and nvidia_available() and quality > 0 and preset is None:
        encoders.insert(0, hardware)
    for name in encoders:
        try:
            with staged_output(path) as staged, av.open(staged, **kwargs) as output:
                hw = name == hardware
                stream = codec_call(hw, open_video_stream, output, name, rate, images.shape[2],
                                    images.shape[1], quality, preset)
                encode(output, stream, components, rate, metadata, hw)
        except HardwareEncoderError as exc:
            LOG.warning("H3FastPath %s failed (%s), retrying %s from frame zero", name, exc, encoders[-1])
            continue
        LOG.info("H3FastPath encoder=%s", name)
        return


def prepare_hooks():
    cls = video.VideoFromComponents
    if os.getenv("H3_FAST_NVENC", "1") == "0":
        return []
    original = cls.save_to
    params = ("path", "format", "codec", "metadata", "bit_depth", "crf", "color_space", "preset", "chroma_subsampling")
    signature = inspect.signature(original)
    if tuple(signature.parameters)[1:] != params:
        raise TypeError(f"Incompatible VideoFromComponents.save_to{signature}")
    signature.bind(None, *([None] * len(params)))
    signature.bind(None, **dict.fromkeys(params))
    if getattr(original, "_h3_fastpath", False):
        return []

    @wraps(original)
    def save_to(self, *args, **kwargs):
        return accelerated_save(original, self, *args, **kwargs)

    save_to._h3_fastpath = True
    return [(cls, "save_to", original, save_to)]


def install():
    for cls, name, _, replacement in prepare_hooks():
        setattr(cls, name, replacement)
