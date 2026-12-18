"""Standalone camera debug window process.

Started by `TrackedPoseProvider.start_preview()` and fed length-prefixed
JPEG frames over a localhost TCP socket. Running the preview in its own
process keeps image conversion and windowing completely off the raylib
render thread.
"""

import argparse
import socket
import struct
import sys
import time

import cv2
import numpy as np
import pyray as pr

cv2.setNumThreads(1)

WIDTH, HEIGHT = 960, 360
WINDOW_W, WINDOW_H = 960, 360
PREVIEW_FPS = 12


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()

    sock = socket.create_connection(("127.0.0.1", args.port), timeout=5.0)
    sock.setblocking(False)

    pr.init_window(WINDOW_W, WINDOW_H, "FYP camera preview")
    pr.set_target_fps(PREVIEW_FPS)
    image = pr.gen_image_color(WIDTH, HEIGHT, (0, 0, 0, 255))
    texture = pr.load_texture_from_image(image)

    buf = bytearray()
    expected = None
    last_rx = time.monotonic()
    while not pr.window_should_close():
        if time.monotonic() - last_rx > 5.0:
            break
        while True:
            try:
                chunk = sock.recv(65536)
            except BlockingIOError:
                break
            except OSError:
                chunk = b""
            if not chunk:
                if chunk == b"":
                    pr.close_window()
                    pr.unload_texture(texture)
                    pr.unload_image(image)
                    sock.close()
                    return
                break
            buf.extend(chunk)
            last_rx = time.monotonic()

        # decode all complete frames, keep only the latest
        while True:
            if expected is None:
                if len(buf) < 4:
                    break
                expected = struct.unpack("!I", bytes(buf[:4]))[0]
                del buf[:4]
            if len(buf) < expected:
                break
            jpg = bytes(buf[:expected])
            del buf[:expected]
            expected = None
            arr = np.frombuffer(jpg, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                continue
            if img.shape[1] != WIDTH or img.shape[0] != HEIGHT:
                img = cv2.resize(img, (WIDTH, HEIGHT),
                                 interpolation=cv2.INTER_AREA)
            rgba = cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
            raw = rgba.tobytes()
            pr.ffi.memmove(image.data, raw, len(raw))
            pr.update_texture(texture, image.data)

        pr.begin_drawing()
        pr.clear_background((12, 14, 18, 255))
        pr.draw_texture_ex(texture, (0.0, 0.0), 0.0,
                           WINDOW_W / WIDTH, pr.WHITE)
        pr.end_drawing()

    sock.close()
    pr.unload_texture(texture)
    pr.unload_image(image)
    pr.close_window()


if __name__ == "__main__":
    main()
