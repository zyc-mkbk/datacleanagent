"""Offline Linux replay boundary. Run on the host as a trusted launcher."""

from __future__ import annotations

import ctypes
import errno
import json
import os
from pathlib import Path
import socket
import subprocess
import re
import sys
import tempfile


def network_is_denied() -> bool:
    """Check the inherited filter and isolated network namespace from the child."""
    if sys.platform != "linux":
        return False
    try:
        status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
        if status["NoNewPrivs"].strip() != "1" or status["Seccomp"].strip() != "2":
            return False
        devices = {line.split(":", 1)[0].strip() for line in Path("/proc/net/dev").read_text().splitlines() if ":" in line}
        if devices - {"lo"}:
            return False
        for family in (socket.AF_INET, socket.AF_INET6):
            try:
                with socket.socket(family, socket.SOCK_STREAM):
                    return False
            except PermissionError:
                pass
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as local:
                local.connect("/nonexistent-linux-replay-socket")
                return False
        except PermissionError:
            pass
        return True
    except (KeyError, OSError, ValueError):
        return False


def offline_command(argv, *, cwd, read_roots, write_roots):
    """Construct an isolated command with networking denied, including child processes."""
    return _command(argv, cwd, read_roots, write_roots, network=False)


def frozen_command(argv, *, cwd, read_roots, write_roots):
    """Expose one explicit GPU only to the offline frozen graph pipeline."""
    index = os.environ.get("DCA_GRAPH_CUDA_DEVICE", "")
    if not index:
        return offline_command(argv, cwd=cwd, read_roots=read_roots, write_roots=write_roots)
    if not re.fullmatch(r"0|[1-9][0-9]*", index):
        raise ValueError("DCA_GRAPH_CUDA_DEVICE must be one physical GPU index")
    uuid = subprocess.check_output(
        ["/usr/bin/nvidia-smi", "-i", index, "--query-gpu=uuid", "--format=csv,noheader"],
        text=True, timeout=10,
    ).strip()
    if not re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", uuid):
        raise ValueError("could not identify the selected GPU")
    return _command(argv, cwd, read_roots, write_roots, network=False, gpu=(index, uuid))


def worker_command(argv, *, cwd, read_roots, write_roots):
    """Construct an online Worker. Caller MUST pass its curated environment to subprocess."""
    return _command(argv, cwd, read_roots, write_roots, network=True)


def _command(argv, cwd, read_roots, write_roots, *, network, gpu=None):
    spec = {"gpu": gpu, "network": network, "cwd": str(Path(cwd).resolve(strict=True)),
            "read": [str(Path(p).resolve(strict=True)) for p in read_roots],
            "write": [str(Path(p).resolve(strict=True)) for p in write_roots]}
    return [sys.executable, "-I", str(Path(__file__).resolve()), json.dumps(spec), *map(str, argv)]


def _network_filter(gpu=False):
    # No new sockets or outgoing connections. Existing process-local socketpairs
    # remain available to asyncio. io_uring is disabled inside this offline job.
    sec = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    sec.seccomp_init.argtypes = [ctypes.c_uint32]
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sec.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    sec.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = sec.seccomp_init(0x7fff0000)
    if not ctx:
        raise RuntimeError("cannot create Linux replay seccomp filter")
    with tempfile.TemporaryFile() as backing:
        fd = os.dup(backing.fileno())
    try:
        if gpu:
            # CUDA uses Unix-domain sockets internally. Kernel network isolation,
            # denial of connect, and a socket-domain restriction remain in force.
            class ArgCompare(ctypes.Structure):
                _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_uint), ("a", ctypes.c_uint64), ("b", ctypes.c_uint64)]
            sec.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint, ctypes.POINTER(ArgCompare)]
            non_unix = ArgCompare(0, 1, socket.AF_UNIX, 0)  # SCMP_CMP_NE
            if sec.seccomp_rule_add_array(ctx, 0x50000 | errno.EPERM, sec.seccomp_syscall_resolve_name(b"socket"), 1, ctypes.byref(non_unix)) != 0:
                raise RuntimeError("cannot filter the GPU socket family")
        names = (b"connect", b"io_uring_setup", b"io_uring_enter", b"io_uring_register")
        for name in names if gpu else (b"socket", *names):
            number = sec.seccomp_syscall_resolve_name(name)
            if number < 0 or sec.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, number, 0) != 0:
                raise RuntimeError("cannot restrict Linux syscall " + name.decode())
        if sec.seccomp_export_bpf(ctx, fd) != 0:
            raise RuntimeError("cannot export offline seccomp filter")
        os.lseek(fd, 0, os.SEEK_SET)
        os.set_inheritable(fd, True)
        return fd
    except BaseException:
        os.close(fd)
        raise
    finally:
        sec.seccomp_release(ctx)


def launch(spec, argv):
    cmd = ["/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session",
           "--cap-drop", "ALL", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    if spec["network"]:
        cmd.append("--share-net")
    for name in ("/usr", "/bin", "/sbin", "/lib", "/lib64"):
        p = Path(name)
        if p.is_symlink():
            cmd.extend(["--symlink", os.readlink(p), name])
        elif p.is_dir():
            cmd.extend(["--ro-bind", name, name])
    config_files = ["/etc/ld.so.cache", "/etc/alternatives"]
    if spec["network"]:
        config_files.extend(["/etc/hosts", "/etc/resolv.conf", "/etc/nsswitch.conf", "/etc/ssl/certs"])
    for name in config_files:
        if Path(name).exists():
            cmd.extend(["--ro-bind", name, name])
    roots = {Path(p).resolve(strict=True): "--ro-bind" for p in [sys.prefix, sys.base_prefix, *spec["read"]]}
    roots.update({Path(p).resolve(strict=True): "--bind" for p in spec["write"]})
    for p, mode in sorted(roots.items(), key=lambda item: len(item[0].parts)):
        if p == Path("/") or (mode == "--bind" and (p in (Path("/usr"), Path("/tmp"), Path("/home")) or not p.is_dir())):
            raise ValueError("invalid Linux replay mount")
        if mode == "--ro-bind" and (p == Path("/usr") or Path("/usr") in p.parents):
            continue
        cmd.extend([mode, str(p), str(p)])
    # bwrap creates ancestor directories without exposing their host contents.
    cwd = Path(spec["cwd"])
    if not any(cwd == p or p in cwd.parents for p in roots):
        cmd.extend(["--dir", str(cwd)])
    if spec["network"]:
        # The worker subprocess is started with an explicit allowlisted environment.
        sandbox_env = dict(os.environ)
    else:
        keep = ("HOME", "TMPDIR", "PATH", "LANG", "LC_ALL", "PYTHONPATH", "GRAPH_REVIEW_PATH")
        sandbox_env = {k: os.environ[k] for k in keep if k in os.environ}
        sandbox_env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        cmd.extend(["--seccomp", str(_network_filter(gpu=bool(spec.get("gpu"))))])
    if spec.get("gpu"):
        index, uuid = spec["gpu"]
        for device in ("/dev/nvidia" + index, "/dev/nvidiactl", "/dev/nvidia-uvm"):
            if not Path(device).is_char_device():
                raise RuntimeError("selected GPU device is unavailable")
            cmd.extend(["--dev-bind", device, device])
        sandbox_env["CUDA_VISIBLE_DEVICES"] = uuid
        sandbox_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    sandbox_env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"})
    cmd.extend(["--remount-ro", "/", "--chdir", str(cwd), "--", *argv])
    os.execve(cmd[0], cmd, sandbox_env)


if __name__ == "__main__":
    launch(json.loads(sys.argv[1]), sys.argv[2:])
