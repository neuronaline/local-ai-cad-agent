"""Linux process sandbox for untrusted project Python code."""
from __future__ import annotations

import ctypes
import errno
import os
import shutil
import site
import sys
from pathlib import Path

_BWRAP = shutil.which("bwrap")
OPENSCAD_LIBRARY_DIR = Path(__file__).resolve().parent.parent / "vendor" / "openscad"


class SandboxUnavailableError(RuntimeError):
    """The host cannot set up the CAD sandbox."""


_DENIED_SYSCALLS = (
    "ptrace",
    "process_vm_readv",
    "process_vm_writev",
    "mount",
    "umount2",
    "pivot_root",
    "open_by_handle_at",
    "bpf",
    "perf_event_open",
    "uselib",
)


def seccomp_filter_fd() -> int:
    """Return a libseccomp BPF fd that denies networking and host escape syscalls."""
    try:
        lib = ctypes.CDLL("libseccomp.so.2")
    except OSError as error:
        raise SandboxUnavailableError("libseccomp is required for CAD sandboxing.") from error

    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_rule_add.restype = ctypes.c_int
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.seccomp_export_bpf.restype = ctypes.c_int
    lib.seccomp_release.argtypes = [ctypes.c_void_p]

    allow = 0x7FFF0000
    deny = 0x00050000 | errno.EPERM
    context = lib.seccomp_init(allow)
    if not context:
        raise SandboxUnavailableError("Unable to initialize the CAD seccomp filter.")
    fd = os.memfd_create("cad-agent-seccomp", os.MFD_CLOEXEC)
    try:
        for name in _DENIED_SYSCALLS:
            syscall = lib.seccomp_syscall_resolve_name(name.encode())
            if syscall >= 0 and lib.seccomp_rule_add(context, deny, syscall, 0) != 0:
                raise SandboxUnavailableError(f"Unable to block sandbox syscall: {name}")
        if lib.seccomp_export_bpf(context, fd) != 0:
            raise SandboxUnavailableError("Unable to export the CAD seccomp filter.")
        os.lseek(fd, 0, os.SEEK_SET)
        return fd
    except Exception:
        os.close(fd)
        raise
    finally:
        lib.seccomp_release(context)


def command(
    workspace: Path,
    arguments: list[str],
    *,
    writable: bool,
    timeout_seconds: int,
    writable_tmp: bool = True,
    executable: str = "/venv/bin/python",
) -> tuple[list[str], int]:
    """Build a fail-closed Bubblewrap command and its inherited seccomp fd."""
    if not _BWRAP:
        raise SandboxUnavailableError("bubblewrap (bwrap) is required for CAD sandboxing.")
    workspace = workspace.resolve()
    python_root = Path(sys.prefix).resolve()
    if executable == "/venv/bin/python" and not (python_root / "bin" / "python").is_file():
        if (python_root / "bin" / "python3").is_file():
            executable = "/venv/bin/python3"
        elif Path(sys.executable).is_file():
            try:
                rel = Path(sys.executable).resolve().relative_to(python_root)
                executable = f"/venv/{rel.as_posix()}"
            except ValueError:
                executable = str(sys.executable)
    bind_mode = "--bind" if writable else "--ro-bind"
    tmp_mount = ["--tmpfs", "/tmp"]
    if not writable_tmp:
        tmp_mount.extend(["--remount-ro", "/tmp"])
    seccomp_fd = seccomp_filter_fd()
    path_dirs = ["/venv/bin", "/usr/local/bin", "/usr/bin", "/bin"]
    extra_binds: list[str] = [
        "--ro-bind-try", "/opt", "/opt",
    ]
    openscad_bin = shutil.which("openscad")
    if openscad_bin:
        scad_real = Path(openscad_bin).resolve()
        scad_dir = scad_real.parent
        try:
            scad_dir.relative_to(python_root)
        except ValueError:
            try:
                scad_dir.relative_to("/usr")
            except ValueError:
                extra_binds.extend(["--ro-bind-try", str(scad_dir), str(scad_dir)])
                if str(scad_dir) not in path_dirs:
                    path_dirs.append(str(scad_dir))
        scad_runtime = scad_dir.parent / "openscad"
        if scad_runtime.is_dir():
            extra_binds.extend([
                "--ro-bind-try", str(scad_runtime), str(scad_runtime),
                "--ro-bind-try", str(scad_runtime), "/venv/openscad",
            ])

    repo_scad = Path(__file__).resolve().parent.parent / ".venv" / "openscad"
    if repo_scad.is_dir():
        extra_binds.extend([
            "--ro-bind-try", str(repo_scad), str(repo_scad),
            "--ro-bind-try", str(repo_scad), "/venv/openscad",
        ])
        repo_scad_bin = repo_scad.parent / "bin"
        if repo_scad_bin.is_dir() and str(repo_scad_bin) not in path_dirs:
            extra_binds.extend(["--ro-bind-try", str(repo_scad_bin), str(repo_scad_bin)])
            path_dirs.append(str(repo_scad_bin))

    # The user's packages only when Python itself uses them, and never ahead of
    # the environment's own: another numpy there would replace the tested one.
    python_env_vars: list[str] = []
    user_site = Path(site.getusersitepackages()).resolve()
    if site.ENABLE_USER_SITE and user_site.is_dir():
        own_packages = f"/venv/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
        extra_binds.extend(["--ro-bind-try", str(user_site), str(user_site)])
        python_env_vars.extend(["--setenv", "PYTHONPATH", f"{own_packages}:{user_site}"])

    openscad_env_vars: list[str] = []
    if OPENSCAD_LIBRARY_DIR.is_dir():
        extra_binds.extend(["--ro-bind", str(OPENSCAD_LIBRARY_DIR), "/openscad-libraries"])
        openscad_env_vars.extend(["--setenv", "OPENSCADPATH", "/openscad-libraries"])

    sandbox = [
        _BWRAP,
        "--die-with-parent",
        "--new-session",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-uts",
        "--disable-userns",
        "--proc", "/proc",
        "--dev", "/dev",
        *tmp_mount,
        *extra_binds,
        "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--ro-bind", "/etc", "/etc",
        "--ro-bind", str(python_root), "/venv",
        bind_mode, str(workspace), "/workspace",
        *(
            [bind_mode, str(workspace), str(workspace)]
            if str(workspace) != "/workspace"
            else []
        ),
        "--chdir", "/workspace",
        "--clearenv",
        "--setenv", "HOME", "/tmp",
        "--setenv", "PATH", ":".join(path_dirs),
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "--setenv", "TMPDIR", "/tmp",
        "--setenv", "LANG", "C.UTF-8",
        *python_env_vars,
        *openscad_env_vars,
        "--setenv", "OPENBLAS_NUM_THREADS", "1",
        "--setenv", "MKL_NUM_THREADS", "1",
        "--setenv", "OMP_NUM_THREADS", "1",
        "--setenv", "NUMEXPR_NUM_THREADS", "1",
        "--seccomp", str(seccomp_fd),
        "--",
        "/usr/bin/prlimit",
        f"--cpu={timeout_seconds + 5}",
        "--fsize=536870912",
        "--nofile=512",
        "--nproc=256",
        "--as=17179869184",
        "--",
        executable,
        *arguments,
    ]
    return sandbox, seccomp_fd
