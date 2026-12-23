"""Decode a bounded set of timestamped video frames. Run in a subprocess with a timeout."""
import argparse
import base64
import io
import json
import math
import os
import resource
import sys

import av
from PIL import Image


# The largest frame read: as many pixels as 4096 x 2304 (4K). A frame is decoded whole before it is made small, and a clip of a few
# megabytes can declare frames that take gigabytes; the memory a clip is lent (media_worker.py CLIP_CHARGE) is measured at this size.
MAX_FRAME_PIXELS = 4096 * 2304
# What the decoder process may allocate (its data segment, RLIMIT_DATA, about 140 MiB more than it comes to hold). The largest of the usual
# formats at 4096 x 2304, AV1 with 10 bits, takes 733 MiB of it (566 held), HEVC 4:4:4 with 12 bits 705, H.264 4:2:2 with 10 bits and 16
# reference frames 695. A stream that needs more (H.264 4:4:4 with 10 bits and 16 reference frames: 880), or a container whose first frame is
# decoded while it is opened, fails here, in this process, and never takes the memory of the worker and the calls beside it.
MAX_DATA = 800 << 20


class VideoError(ValueError):
    """The clip cannot be used; the message is ours, in plain words, and safe to show to a client."""


def sample(clip, max_frames):
    """Up to max_frames timestamped frames of the clip: a path (the file is opened and read by PyAV as it
    decodes, never whole), an open binary file, or the clip's bytes. Whatever goes wrong, the error is a VideoError:
    one of our own messages, or "not a readable video" for anything the decoder or the image library
    raises (their text, such as "[Errno 1094995529] Invalid data found when processing input: '<none>'",
    stays out of the answer; the cause is chained for the log)."""
    try:
        return _sample(clip, max_frames)
    except VideoError:
        raise
    except (MemoryError, BlockingIOError) as e:  # at MAX_DATA (a thread that cannot start says EAGAIN)
        raise VideoError("the video needs too much memory to decode (at most %d MiB)" % (MAX_DATA >> 20)) from e
    except Exception as e:  # noqa: BLE001  (PyAV, Pillow, ...)
        raise VideoError("not a readable video") from e


def _sample(clip, max_frames):
    if not 1 <= max_frames <= 100:
        raise VideoError("max_frames must be an integer between 1 and 100")
    # A file object supplies the clip (PyAV reads it in pieces, and a path given to PyAV itself would need the
    # file protocol allowed). Nested network/file protocols (e.g. playlists) stay disabled.
    if isinstance(clip, (str, os.PathLike)):
        with open(clip, "rb") as f:
            return _sample(f, max_frames)
    source = io.BytesIO(clip) if isinstance(clip, (bytes, bytearray)) else clip
    # max_pixels: FFmpeg's own check, here for the frame it may decode while it opens the file, below for the stream itself
    limit = {"max_pixels": str(MAX_FRAME_PIXELS)}
    with av.open(source, options={"protocol_whitelist": "", **limit}) as container:
        if not container.streams.video:
            raise VideoError("the clip has no video stream")
        stream = container.streams.video[0]
        codec = stream.codec_context
        if codec.width * codec.height > MAX_FRAME_PIXELS:
            raise VideoError("the video's frames are %d x %d; at most %d pixels a frame are read (4096 x 2304, 4K)" % (codec.width, codec.height, MAX_FRAME_PIXELS))
        if codec.width * codec.height == 0:  # some formats tell a frame's size only by decoding one, which the limit stopped
            raise VideoError("the size of the video's frames cannot be read; at most %d pixels a frame are read (4096 x 2304, 4K)" % MAX_FRAME_PIXELS)
        codec.thread_count = 2
        codec.options = limit  # for a stream that grows later on
        start = float((stream.start_time or 0) * stream.time_base)
        duration = float(stream.duration * stream.time_base) if stream.duration else float(container.duration or 0) / av.time_base
        if not math.isfinite(duration) or duration <= 0:
            raise VideoError("video duration is unavailable")
        fps = float(stream.average_rate or 0)
        available = stream.frames or (max(1, math.ceil(duration * fps)) if fps > 0 else max_frames)
        count = min(max_frames, available)
        end = max(0.0, duration - (1 / fps if fps > 0 else 0.001))
        frames = []
        total_bytes = 0
        for i in range(count):
            target = start + (end * i / (count - 1) if count > 1 else 0)
            container.seek(int(target / stream.time_base), stream=stream, backward=True)
            selected = None
            for frame in container.decode(stream):
                selected = frame
                if frame.pts is not None and float(frame.pts * stream.time_base) >= target - 1e-6:
                    break
            if selected is None:
                raise VideoError("could not decode a requested video frame")
            image = selected.to_image()  # RGB
            image.thumbnail((768, 768), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=85)
            data = base64.b64encode(buf.getvalue()).decode()
            total_bytes += len(data)
            if total_bytes > 64 << 20:
                raise VideoError("decoded video frames exceed 64 MiB")
            timestamp = max(0.0, float(selected.pts * stream.time_base) - start) if selected.pts is not None else target - start
            frames.append({"timestamp": round(timestamp, 3), "url": "data:image/jpeg;base64," + data})
        return {"duration": round(duration, 3), "frames": frames}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--max-frames", type=int, default=32)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_DATA, (MAX_DATA, MAX_DATA))
    try:
        result = sample(args.input, args.max_frames)
        print(json.dumps({"ok": True, **result}))
    except VideoError as e:
        if e.__cause__ is not None:  # the decoder's own words: for the encoder's log, not for the client
            print("video decoder: %r" % (e.__cause__,), file=sys.stderr)
        print(json.dumps({"ok": False, "error": str(e)}))
        raise SystemExit(1)
    except Exception as e:  # noqa: BLE001  (reading the file)
        print("video decoder: %r" % (e,), file=sys.stderr)
        print(json.dumps({"ok": False, "error": "not a readable video"}))
        raise SystemExit(1)
