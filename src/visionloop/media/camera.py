"""Records a camera (or a media file) with ffmpeg and pushes it into a graph in chunks."""

import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from ..data import REALTIME, MediaSegment
from ..graph import Node

log = logging.getLogger(__name__)


def camera_input(device=None, platform=None):
    """ffmpeg input arguments for a camera: avfoundation on macOS (`device` is an index or name,
    default 0), v4l2 on Linux (an index or a /dev path, default /dev/video0), dshow on Windows
    (`device` is the camera's name, required)."""
    platform = platform or sys.platform
    if platform == "darwin":
        # avfoundation only accepts the rates the camera offers; 30 is the common one.
        return ["-f", "avfoundation", "-framerate", "30", "-i", "%s:none" % (0 if device is None else device)]
    if platform.startswith("linux"):
        path = device if isinstance(device, str) and device.startswith("/") else "/dev/video%s" % (device or 0)
        return ["-f", "v4l2", "-i", path]
    if platform.startswith("win"):
        if not device:
            raise ValueError(
                "on Windows, pass the camera's name as device " "(ffmpeg -list_devices true -f dshow -i dummy)"
            )
        return ["-f", "dshow", "-i", "video=%s" % device]
    raise ValueError("no default camera input for %s: pass input_args" % platform)


class MediaSource(Node):
    """A node that records the default camera (or `device`, or a video file as `source`) in
    chunks of `chunk_s` seconds and pushes each one into the graph as a MediaSegment
    (mode REALTIME) as soon as it's complete. Each chunk is a standalone MP4 (H.264, no audio)
    that starts with a keyframe, in a temporary directory.

    Call `start()` once the graph is built, and `stop()` to end the recording (the last, shorter
    chunk is pushed too). A file source ends by itself: `finished` is set, `wait()` returns.
    graph.close() calls `close()`, which stops ffmpeg if needed and removes the temporary folder.
    The default chunk is 4 s.
    `realtime` (default True) reads a file at its own speed, as if it came from a camera.

    `fps` and `max_width` limit what is encoded; `input_args` replaces the camera input (any
    ffmpeg input, e.g. ["-f", "lavfi", "-i", "testsrc"] or an RTSP URL after "-i").
    Needs ffmpeg on PATH (and, on macOS, camera access for the terminal)."""

    def __init__(
        self,
        device=None,
        source=None,
        chunk_s=4.0,
        fps=15,
        max_width=1280,
        realtime=True,
        input_args=None,
        workdir=None,
        name="camera",
        ffmpeg="ffmpeg",
        clock=time.monotonic,
    ):
        self.device = device
        self.source = source
        self.chunk_s = float(chunk_s)
        self.fps = fps
        self.max_width = max_width
        self.realtime = realtime
        self.input_args = input_args
        self.workdir = workdir
        self.name = name
        self.ffmpeg = ffmpeg
        self.clock = clock
        self.finished = threading.Event()  # ffmpeg exited and every chunk was pushed
        self.chunks = 0
        self.dir = None
        self._proc = None
        self._thread = None
        self._stderr = b""

    def input(self):
        if self.input_args:
            return list(self.input_args)
        if self.source:
            return (["-re"] if self.realtime else []) + ["-i", self.source]
        return camera_input(self.device)

    def command(self, list_path, pattern):
        chunk = "%g" % self.chunk_s
        vf = "fps=%s,scale='min(%d,iw)':-2" % (self.fps, self.max_width)
        return [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            *self.input(),
            "-an",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-tune",
            "zerolatency",
            "-pix_fmt",
            "yuv420p",
            "-force_key_frames",
            "expr:gte(t,n_forced*%s)" % chunk,
            "-f",
            "segment",
            "-segment_time",
            chunk,
            "-reset_timestamps",
            "1",
            "-segment_format",
            "mp4",
            "-segment_list",
            list_path,
            "-segment_list_type",
            "csv",
            "-segment_list_flags",
            "+live",
            pattern,
        ]

    def start(self):
        if not hasattr(self, "graph"):
            raise RuntimeError("add the MediaSource to a Graph before starting it")
        if self._proc is not None:
            raise RuntimeError("already started")
        self.dir = tempfile.mkdtemp(prefix=self.name + "-", dir=self.workdir)
        list_path = os.path.join(self.dir, "chunks.csv")
        cmd = self.command(list_path, os.path.join(self.dir, "%05d.mp4"))
        log.info("[%s] %s", self.name, " ".join(cmd))
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        threading.Thread(target=self._read_stderr, daemon=True).start()
        self._thread = threading.Thread(target=self._watch, args=(list_path,), name=self.name, daemon=True)
        self._thread.start()
        return self

    def _read_stderr(self):
        with self._proc.stderr:
            self._stderr = self._proc.stderr.read()

    def _watch(self, list_path):
        done = 0
        while True:
            exited = self._proc.poll() is not None
            done = self._push_new(list_path, done)
            if exited:
                break
            time.sleep(0.1)
        self._proc.wait()
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        if self._proc.returncode not in (0, 255) and not self.chunks:  # 255: stopped with q / a signal
            log.error(
                "[%s] ffmpeg failed (%s): %s",
                self.name,
                self._proc.returncode,
                self._stderr.decode(errors="replace").strip()[-500:],
            )
        log.info("[%s] stopped after %d chunks", self.name, self.chunks)
        self.finished.set()

    def _push_new(self, list_path, done):
        try:
            with open(list_path) as f:
                lines = [line.strip() for line in f if line.strip()]
        except FileNotFoundError:
            return done
        for line in lines[done:]:
            name, start, end = line.rsplit(",", 2)
            path = os.path.join(self.dir, name)
            seg = MediaSegment(
                self.chunks, REALTIME, round(float(start), 3), round(float(end), 3), path=path, closed_at=self.clock()
            )
            self.chunks += 1
            self.graph.push(seg, source=self)
        return len(lines)

    @property
    def running(self):
        return self._proc is not None and not self.finished.is_set()

    @property
    def error(self):
        """ffmpeg's error output, if it failed."""
        return self._stderr.decode(errors="replace").strip() if self._proc and self._proc.returncode else ""

    def wait(self, timeout=None):
        """Until a file source has been read to the end (or `stop()`); True if it finished."""
        return self.finished.wait(timeout)

    def stop(self, timeout=10.0):
        """Ends the recording; the last chunk is pushed before this returns."""
        if self._proc is None:
            return
        if self._proc.poll() is None:
            try:
                self._proc.stdin.write(b"q")  # ffmpeg finishes the current chunk and exits
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass
            try:
                self._proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
        self.finished.wait(timeout)

    def close(self):
        """Stops ffmpeg if it's still running and removes the chunks still on disk (its temporary
        folder). Called by graph.close()."""
        if self._proc is not None and self._proc.poll() is None:
            self.stop(timeout=5.0)
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait()
        if self.dir:
            shutil.rmtree(self.dir, ignore_errors=True)
