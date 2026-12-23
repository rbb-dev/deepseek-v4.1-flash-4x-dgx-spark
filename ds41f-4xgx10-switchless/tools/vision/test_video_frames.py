"""CPU tests for video sampling; requires PyAV and Pillow, no model or GPU."""
import base64
from fractions import Fraction
import io
import json
import lzma
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

import av
from PIL import Image
from video_frames import sample


def clip():
    buf = io.BytesIO()
    with av.open(buf, 'w', format='mp4') as output:
        stream = output.add_stream('mpeg4', rate=1)
        stream.width = stream.height = 64
        stream.pix_fmt = 'yuv420p'
        for i, color in enumerate(['red', 'green', 'blue']):
            frame = av.VideoFrame.from_image(Image.new('RGB', (64, 64), color))
            frame.pts, frame.time_base = i, Fraction(1, 1)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return buf.getvalue()


# One gray VP9 frame of 16000 x 8000 in WebM, packed: its encoder takes 8 GB, so the test does not make it.
VP9_16K = lzma.decompress(base64.b64decode(
    '/Td6WFoAAATm1rRGAgAhARwAAAAQz1jM4J7ZAzRdAA0SW5M6k4+ZdJxU3IWWXWaursNP0rPnFneBfg9q9DyaNGjVWu+RZjBhpcMuACIWCR9d7K2pdbMu3mjj'
    'iMYS2+MxlR2dBZC0b0Qzb1nN8sJip0SXn0Nt1Yuaju3nDXhLaEUzOdpDJ8xjJhI2W7QVqLkJOGaP/aqOQW7DrCzhndaV1opYhvJg5VQRIT+UAdnHmaJ3ZoBG'
    'AVGZgxSJPaj11EQA7KmBHwgsakELk75u3Kp4bAHrhUWKyK9dMHRkoVrDCn06vqa828AXMU73zXKi7lwnQgItWEBXNqMfe2N88jYuju8/vTT5SCCOJPJtQzzn'
    'N+pbyyrTEPGYzSXZ+UTQiR65OOUqv1YVbh60Pe8A+jS2juPj6Pz9uLkw80f62x5dN3p0jTStLgBbYtbrMJTv9zD7AmtOvVofLXrqr5UG7CWsgdlu/R+9mafs'
    'V4/xhNAULAWWx1784h9TYsioIsIYjb1jFk/NDt9Q5OF4cEsTiOAm4yL/qONzdHqP6lz38CJvFeqg2ga3iAv56o3afJIsUADYUI4oeTpzmYQ2zvgVZaGSCBWS'
    '2NmhhdHcCEcSdEbXuWNwAvdxn9paoYI0N25kHFeam8WczRtQ9COkhxPeQZq6uuIzjn7pswPKSidCW+3DwEqmsIxTZrHMQ/TcEIXY0/NPWgE7kxJ7V2sC5h3+'
    'ghgHrXqJvWLhadTiUWqZ4IFB91vxHNG9av0fMLEs5NpWADcPJ89Kfb3PDDFHKs6S7nuWe/QglXPhNKozgiSsj0oQAx4rLK2QAONzhKn7TKtEdz5lk5gET3d2'
    'mvew0wnGai41xscyHvysOFjiRxYMVX1DLHzTjo1lFHG9uEIHfwcUlgDjyfihYpZuebBsg7qrFoiK8cJOy/d6hlj9eMt6ML740NfJaJd7CrofkLA/NPLvUnj6'
    'dOLkiY/+LPJsZEgVXyqFOAsXhsLsibCRFf5epJBePNJUUNwvqnyGbUFiE12qSAACHK4R5dA9P3Iz7LHoAhtfUpy1DEzP/1wpIkshxrbRfrOrdI4mPnO4v9uD'
    'D1ZeC8NvLUKOZHAMm+H8fx/6IbIqbX0R9IGo9MjYK5KHemCmj1APzocAq9WgQ6xUvdoAAdAG2r0CAG5rcuixxGf7AgAAAAAEWVo='))


# 30 frames of AV1 with 10 bits at 4096 x 2304, gray with a white box that moves: the usual format whose decoder holds the most memory.
AV1_4K = lzma.decompress(base64.b64decode(
    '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'
    'AAAmvOJiscRn+wIAAAAABFla'))


def gray_clip(width, height, codec='mjpeg', pix_fmt='yuvj420p', fmt='mp4'):
    buf = io.BytesIO()
    with av.open(buf, 'w', format=fmt) as output:
        stream = output.add_stream(codec, rate=1)
        stream.width, stream.height, stream.pix_fmt = width, height, pix_fmt
        stream.codec_context.thread_count = 1  # a thread a core would each keep frames of this size
        frame = av.VideoFrame(width, height, pix_fmt)
        for plane in frame.planes:
            plane.update(bytes([128]) * plane.buffer_size)
        frame.pts, frame.time_base = 0, Fraction(1, 1)
        for packet in list(stream.encode(frame)) + list(stream.encode()):
            output.mux(packet)
    return buf.getvalue()


def growing_clip():
    """Two MPEG-TS streams end to end on the same ids: 320 x 240, then 4400 x 2400."""
    raw = b''
    for start, (w, h) in enumerate([(320, 240), (4400, 2400)]):
        buf = io.BytesIO()
        with av.open(buf, 'w', format='mpegts') as output:
            stream = output.add_stream('mpeg4', rate=10)
            stream.width, stream.height, stream.pix_fmt = w, h, 'yuv420p'
            for i in range(10):
                frame = av.VideoFrame.from_image(Image.new('RGB', (w, h), 'red'))
                frame.pts, frame.time_base = i + 10 * start, Fraction(1, 10)
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        raw += buf.getvalue()
    return raw


class SamplingTests(unittest.TestCase):
    def test_timestamps_and_scene_order(self):
        result = sample(clip(), 3)
        self.assertEqual(result['duration'], 3.0)
        self.assertEqual([f['timestamp'] for f in result['frames']], [0.0, 1.0, 2.0])
        for frame, channel in [(result['frames'][0], 0), (result['frames'][-1], 2)]:
            image = Image.open(io.BytesIO(base64.b64decode(frame['url'].split(',', 1)[1])))
            self.assertEqual(image.size, (64, 64))
            pixel = image.convert('RGB').getpixel((32, 32))
            self.assertGreater(pixel[channel], 200)
            self.assertTrue(all(v < 30 for i, v in enumerate(pixel) if i != channel))

    def test_frame_count_caps_and_single_frame(self):
        raw = clip()
        self.assertEqual(len(sample(raw, 100)['frames']), 3)
        one = sample(raw, 1)['frames']
        self.assertEqual(len(one), 1)
        self.assertEqual(one[0]['timestamp'], 0.0)
        for count in [0, 101]:
            with self.assertRaises(ValueError):
                sample(raw, count)

    def decode(self, raw, suffix, frames=1):
        """The decoder as the worker runs it, a process of its own: (its answer, its peak memory in MiB)."""
        code = ("import re, runpy, sys\n"
                "sys.argv = sys.argv[1:]\n"
                "try: runpy.run_path(sys.argv[0], run_name='__main__')\n"
                "finally: print(re.search(r'VmHWM:\\s+(\\d+)', open('/proc/self/status').read())[1], file=sys.stderr)")
        with tempfile.NamedTemporaryFile(suffix=suffix) as f:
            f.write(raw)
            f.flush()
            p = subprocess.run([sys.executable, '-c', code, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'video_frames.py'), f.name,
                                '--max-frames', str(frames)], capture_output=True, text=True)
        return json.loads(p.stdout), int(p.stderr.split()[-1]) // 1024

    def test_a_frame_over_4k_is_refused_before_it_is_decoded(self):
        """A few megabytes can declare frames of gigabytes: refused, the limit said, little memory taken. Some formats tell a frame's size only
        by decoding one, which FFmpeg does while it opens the file (all three here): the limit holds there too."""
        for codec, raw, suffix, said in [('mjpeg', gray_clip(16000, 8000), '.mp4', 'cannot be read; at most 9437184 pixels'),
                                         ('png', gray_clip(16000, 8000, 'png', 'rgb24', 'mov'), '.mov', 'cannot be read; at most 9437184 pixels'),
                                         ('vp9', VP9_16K, '.webm', 'at most 9437184 pixels')]:
            answer, peak = self.decode(raw, suffix)
            self.assertFalse(answer['ok'], codec)
            self.assertIn(said, answer['error'], codec)
            self.assertLess(peak, 200, codec)  # MiB; decoded, the frame alone is 183 or 366 and its RGB forms 366 and 488
        # a format that tells the size without a decode: the answer names it
        answer, _ = self.decode(gray_clip(4400, 2400, 'libx264', 'yuv420p', 'mp4'), '.mp4')
        self.assertIn('4400 x 2400; at most 9437184 pixels', answer['error'])

    def test_the_hardest_usual_format_at_4k_is_read(self):
        """AV1 with 10 bits: under the decoder's limit, and within the memory a clip is lent."""
        answer, peak = self.decode(AV1_4K, '.mp4', 8)
        self.assertTrue(answer['ok'], answer.get('error'))
        self.assertEqual(len(answer['frames']), 8)
        self.assertLess(peak, 664)  # MiB: what CLIP_CHARGE counts for the decoder (its shared libraries are in the peak too)

    def test_the_decoder_process_has_a_limit_of_its_own(self):
        """Whatever a stream asks for, the process stops at MAX_DATA with an answer, never the worker's container at its limit."""
        with tempfile.NamedTemporaryFile('w', suffix='.py') as f:  # the script itself, its decoder replaced by one that keeps allocating
            src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'video_frames.py')).read()
            f.write(src.replace("        return _sample(clip, max_frames)\n    except VideoError:", "        return [b'x' * (16 << 20) for _ in range(100)]\n    except VideoError:", 1))
            f.flush()
            p = subprocess.run([sys.executable, f.name, 'none'], capture_output=True, text=True)
        self.assertEqual(json.loads(p.stdout), {'ok': False, 'error': 'the video needs too much memory to decode (at most 800 MiB)'}, p.stderr[-300:])

    def test_4k_is_read_either_way_round(self):
        for w, h in [(4096, 2304), (2160, 3840)]:
            self.assertEqual(len(sample(gray_clip(w, h), 1)['frames']), 1)

    def test_a_stream_that_grows_past_4k_is_refused(self):
        """The header says 320 x 240, a later frame is larger than 4K: FFmpeg's own check (max_pixels) stops it."""
        with self.assertRaisesRegex(ValueError, 'not a readable video'):
            sample(growing_clip(), 20)

    def test_broken_clip(self):
        with self.assertRaises(Exception):
            sample(b'not a video', 3)

    def test_audio_without_video_is_rejected(self):
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(8000)
            output.writeframes(b'\x00' * 16000)
        with self.assertRaisesRegex(ValueError, 'no video stream'):
            sample(buf.getvalue(), 3)


class PathTests(unittest.TestCase):
    """The clip is a file that PyAV reads as it decodes."""

    def padded_clip(self):
        # a free box after the clip: the file is far larger than any one read
        return clip() + struct.pack('>I4s', 8 + (2 << 20), b'free') + b'\0' * (2 << 20)

    def test_a_path_is_opened_and_read_in_pieces(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'clip')
            with open(path, 'wb') as f:
                f.write(self.padded_clip())
            result = sample(path, 3)
            self.assertEqual([f['timestamp'] for f in result['frames']], [0.0, 1.0, 2.0])
            reads = []

            class Counting(io.FileIO):
                def readinto(self, b):
                    reads.append(len(b))
                    return super().readinto(b)

            with io.BufferedReader(Counting(path, 'rb'), buffer_size=1 << 15) as f:
                self.assertEqual(len(sample(f, 3)['frames']), 3)
            self.assertTrue(reads)
            self.assertLess(max(reads), 1 << 20, 'no read takes the file whole')

    def test_the_command_line_takes_a_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'clip')
            with open(path, 'wb') as f:
                f.write(clip())
            r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'video_frames.py'),
                                path, '--max-frames', '2'], capture_output=True, timeout=60)
            self.assertEqual((r.returncode, len(json.loads(r.stdout)['frames'])), (0, 2), r.stderr)

    def test_bytes_are_still_taken(self):
        self.assertEqual(len(sample(clip(), 3)['frames']), 3)


if __name__ == '__main__':
    unittest.main()
