"""Record a consenting live attempt using the emulator's existing encoder."""

import json
import shutil
import subprocess
import time
from pathlib import Path


class NativeRecording:
    """Original H.264 stream, no cloud upload or synthetic video frames."""

    def __init__(self, adb: str, address: str, directory: Path):
        self.adb, self.address, self.directory = adb, address, Path(directory)
        self.process = None
        self.stream = None
        self.pid = None
        self.commandline = None
        self.report = {"status": "not_started", "scope": "attempt_video", "uploads": False}

    def command(self, *arguments, timeout=15):
        return subprocess.run(
            [self.adb, "-s", self.address, *arguments],
            capture_output=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def pids(self):
        response = self.command("shell", "pidof", "screenrecord")
        return {int(x) for x in response.stdout.decode("ascii", "ignore").split() if x.isdecimal()}

    def save(self):
        (self.directory / "recording.local.json").write_text(
            json.dumps(self.report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def start(self):
        if self.pids():
            raise RuntimeError("已有其他录屏正在运行，未启动本任务录像")
        if shutil.disk_usage(self.directory.parent).free <= 35 * 1024**3:
            raise OSError("录像空间不足，尚未开战")
        self.directory.mkdir(parents=True, exist_ok=False)
        target = self.directory / "screen.h264"
        self.stream = target.open("xb")
        self.report.update(status="starting", started_at=time.time(), file=target.name)
        self.save()
        self.process = subprocess.Popen(
            [
                self.adb,
                "-s",
                self.address,
                "exec-out",
                "screenrecord",
                "--output-format=h264",
                "--bit-rate",
                "8000000",
                "--time-limit",
                "0",
                "-",
            ],
            stdout=self.stream,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            pids = self.pids()
            if len(pids) == 1:
                candidate = next(iter(pids))
                commandline = self.command("exec-out", "cat", f"/proc/{candidate}/cmdline").stdout
                if (
                    self.process.poll() is not None
                    or b"screenrecord\x00" not in commandline
                    or b"8000000" not in commandline
                    or b"--output-format=h264" not in commandline
                ):
                    raise RuntimeError("无法核对新录屏的进程身份")
                self.pid, self.commandline = candidate, commandline
                if target.stat().st_size:
                    self.report.update(status="recording", encoder_pid=self.pid)
                    self.save()
                    return
            if self.process.poll() is not None:
                break
            time.sleep(0.1)
        self.stop()
        raise RuntimeError("没有取得本次录像的有效数据，尚未开战")

    def stop(self):
        if self.process is None:
            return
        if self.pid is not None:
            current = self.command("exec-out", "cat", f"/proc/{self.pid}/cmdline").stdout
            if current == self.commandline:
                self.command("shell", "kill", "-2", str(self.pid))
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)
        if self.stream is not None:
            self.stream.close()
        target = self.directory / "screen.h264"
        self.report.update(
            status="closed",
            stopped_at=time.time(),
            bytes=target.stat().st_size,
            encoder_exit_code=self.process.returncode,
        )
        self.save()
        self.process = None
