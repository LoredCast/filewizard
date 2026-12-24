"""
Runs pandoc, and the TeX engine it starts for PDF output, so that a document can't read the
server's files (settings, keys, other users' uploads) or make requests.

- pandoc gets --sandbox, which stops its readers and writers from opening files and URLs.
- That does not cover TeX, whose PDF driver can embed any file it may open. So the command also
  runs under Landlock (Linux 5.13+), where it can open only programs, fonts and its own job
  directory. PDF output is refused where Landlock is missing, unless ALLOW_UNSANDBOXED_TEX is set.

The file is also the launcher that applies Landlock:  python -I sandbox.py RULES_JSON COMMAND...
It therefore imports only the standard library.
"""

import ctypes
import functools
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# Programs, libraries, fonts and TeX files. Not /etc, /proc or /usr as a whole: those can hold
# configuration, environment variables or an app installed below them.
SYSTEM_READ_PATHS = (
    "/bin", "/sbin", "/lib", "/lib64", "/usr/bin", "/usr/sbin", "/usr/lib", "/usr/lib64", "/usr/libexec", "/usr/share",
    "/usr/local/bin", "/usr/local/lib", "/usr/local/share/fonts", "/usr/local/share/texmf", "/usr/local/texlive",
    "/etc/ld.so.cache", "/etc/fonts", "/etc/texmf", "/etc/papersize", "/etc/paperspecs", "/etc/localtime",
    "/var/lib/texmf", "/var/cache/fontconfig", "/dev/urandom", "/dev/random", "/dev/zero",
)
SYSTEM_WRITE_PATHS = ("/dev/null",)

TEX_REFUSED = (
    "Pandoc can't make PDFs on this server: Landlock, which keeps documents from reading the server's files, is "
    "not available (it needs Linux 5.13 or newer and can be switched off at boot). Convert to PDF with LibreOffice "
    "or Calibre instead. The administrator can enable Landlock, or set ALLOW_UNSANDBOXED_TEX=true if everyone who "
    "can upload is trusted."
)

# --- Landlock (linux/landlock.h); the system call numbers are the same on all architectures ---
_CREATE_RULESET, _ADD_RULE, _RESTRICT_SELF = 444, 445, 446
_EXECUTE, _WRITE_FILE, _READ_FILE, _READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
_REFER, _TRUNCATE, _IOCTL_DEV = 1 << 13, 1 << 14, 1 << 15
_FS_ABI_1 = (1 << 13) - 1
_FILE_RIGHTS = _EXECUTE | _WRITE_FILE | _READ_FILE | _TRUNCATE | _IOCTL_DEV
_PR_SET_NO_NEW_PRIVS = 38


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("fs", ctypes.c_uint64), ("net", ctypes.c_uint64)]


class _PathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("access", ctypes.c_uint64), ("fd", ctypes.c_int32)]


def _syscall(number: int, *args) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.syscall(ctypes.c_long(number), *args)
    if result < 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    return result


@functools.lru_cache(maxsize=1)
def landlock_abi() -> int:
    """The kernel's Landlock version; 0 if it is missing, switched off or blocked by the container runtime."""
    try:
        return _syscall(_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    except (OSError, AttributeError, TypeError):
        return 0


def restrict_self(read: Iterable[str], write: Iterable[str]) -> None:
    """Limits this process, and everything it starts, to the given files and directories. Raises if it can't."""
    abi = landlock_abi()
    if abi < 1:
        raise OSError("Landlock is not available")
    handled = _FS_ABI_1 | (_REFER if abi >= 2 else 0) | (_TRUNCATE if abi >= 3 else 0) | (_IOCTL_DEV if abi >= 5 else 0)
    # From version 4 on: no TCP connections and no listening either.
    attr = _RulesetAttr(handled, 0b11 if abi >= 4 else 0)
    ruleset = _syscall(_CREATE_RULESET, ctypes.byref(attr), ctypes.c_size_t(16 if abi >= 4 else 8), ctypes.c_uint32(0))
    for paths, rights in ((read, _EXECUTE | _READ_FILE | _READ_DIR), (write, handled & ~_IOCTL_DEV)):
        for path in paths:
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            except OSError:
                continue  # not there: nothing to allow
            try:
                allowed = rights if os.path.isdir(path) else rights & _FILE_RIGHTS
                _syscall(_ADD_RULE, ctypes.c_int(ruleset), ctypes.c_int(1),
                         ctypes.byref(_PathAttr(allowed, fd)), ctypes.c_uint32(0))
            finally:
                os.close(fd)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, ctypes.c_ulong(1), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0)):
        raise OSError(ctypes.get_errno(), "prctl failed")
    _syscall(_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0))
    os.close(ruleset)


# --- pandoc ---

def is_pandoc(command: List[str]) -> bool:
    return bool(command) and Path(command[0]).name in ("pandoc", "pandoc.exe")


def pandoc_binary(name: str) -> str:
    """The pandoc that comes with the pypandoc_binary package; distribution builds lack data files --sandbox needs."""
    if name != "pandoc":
        return name  # the administrator configured a path
    try:
        import pypandoc
    except ImportError:
        return name
    bundled = Path(pypandoc.__file__).parent / "files" / "pandoc"
    return str(bundled) if os.access(bundled, os.X_OK) else name


def _environment(work_dir: Path) -> Dict[str, str]:
    """Nothing from the app's environment (it can hold SECRET_KEY) except the search path and TeX's own settings."""
    env = {k: v for k, v in os.environ.items() if k == "PATH" or k.startswith(("TEXMF", "TEXINPUTS", "OSFONTDIR"))}
    env.update(
        HOME=str(work_dir), TMPDIR=str(work_dir), LANG="C.UTF-8",
        shell_escape="f", openout_any="p",  # TeX: no shell commands, no writing outside its directory
        # When pandoc makes a PDF it fetches remote images even with --sandbox. This proxy does not exist.
        http_proxy="http://127.0.0.1:9", https_proxy="http://127.0.0.1:9",
        HTTP_PROXY="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9",
    )
    if not landlock_abi():
        env["openin_any"] = "p"  # some protection with the images' TeX: no \input of outside files; not enough on its own
    return env


def _files_in(command: List[str]) -> List[str]:
    """Existing files named by absolute path in the command: the input, and e.g. a configured --reference-doc=FILE."""
    values = [part for arg in command for part in (arg, arg.partition("=")[2])]
    return [v for v in values if v.startswith("/") and os.path.isfile(v)]


def sandbox_pandoc(command: List[str], work_dir: Path, output: Path, includes: Iterable[str] = (),
                   allow_unsandboxed_tex: bool = False) -> Tuple[List[str], Dict[str, str]]:
    """
    Returns the command to run instead of a pandoc command, and its environment. Only `work_dir`
    is writable, so the output has to go there. `includes` are files the document may include,
    relative to the directory the command runs in.
    """
    arguments = [arg for arg in command[1:] if arg != "--sandbox" and not arg.startswith("--sandbox=")]
    command = [pandoc_binary(command[0]), "--sandbox", *arguments]
    # With --sandbox, documents can include only files that the command line names. This option takes
    # any number of them and has no effect on output other than EPUB.
    command += [f"--epub-embed-font={name}" for name in includes]
    if landlock_abi():
        rules = {"read": [*SYSTEM_READ_PATHS, *_files_in(command)], "write": [*SYSTEM_WRITE_PATHS, str(work_dir)]}
        command = [sys.executable, "-I", os.path.abspath(__file__), json.dumps(rules), *command]
    elif output.suffix.lower() == ".pdf" and not allow_unsandboxed_tex:
        raise ValueError(TEX_REFUSED)
    return command, _environment(work_dir)


def main(argv: Optional[List[str]] = None) -> None:
    rules, *command = sys.argv[1:] if argv is None else argv
    rules = json.loads(rules)
    restrict_self(rules["read"], rules["write"])
    os.execvpe(command[0], command, os.environ)


if __name__ == "__main__":
    main()
