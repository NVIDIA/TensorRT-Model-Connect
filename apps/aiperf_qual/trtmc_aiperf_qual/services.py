# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Start and stop the candidate/reference HTTP servers (trtmc-perf-serve, later trtmc-server)."""

from __future__ import annotations

import errno
import fcntl
import inspect
import json
import os
import re
import select
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from . import cancel
from .config import Environment

_REAL_OS_KILL = os.kill
_REAL_OS_KILLPG = os.killpg

_SUBREAPER_SCRIPT = """
import ctypes, errno, json, os, select, signal, subprocess, sys, time

PR_SET_CHILD_SUBREAPER = 36
PR_GET_CHILD_SUBREAPER = 37

class _StartupTerm(BaseException):
    pass

def _wait_status_to_rc(status):
    if os.WIFSIGNALED(status):
        return -os.WTERMSIG(status)
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    return status

def _start(pid):
    try:
        with open(f"/proc/{pid}/stat", "rb") as h:
            fields = h.read().rsplit(b") ", 1)[1].split()
        if not fields or fields[0] == b"Z" or len(fields) <= 19:
            return None
        return fields[19].decode("ascii", errors="ignore")
    except (OSError, IndexError, ValueError):
        return None

def _waitid_echild(child=None, on_child_exit=None):
    if (hasattr(os, "waitid") and hasattr(os, "P_ALL")
            and hasattr(os, "WEXITED") and hasattr(os, "WNOWAIT") and hasattr(os, "WNOHANG")):
        try:
            os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOWAIT | os.WNOHANG)
            return False
        except ChildProcessError:
            return True
        except OSError:
            pass
    while True:
        try:
            p, status = os.waitpid(-1, os.WNOHANG)
            if p == 0:
                return False
            if child is not None and p == child.pid:
                rc = _wait_status_to_rc(status)
                child.returncode = rc
                if on_child_exit is not None:
                    on_child_exit(rc)
        except ChildProcessError:
            return True

def _reap_zombies(child=None, on_child_exit=None):
    if child is not None:
        if child.returncode is not None:
            if on_child_exit is not None:
                on_child_exit(child.returncode)
        else:
            rc = child.poll()
            if rc is not None and on_child_exit is not None:
                on_child_exit(rc)
    while True:
        try:
            p, status = os.waitpid(-1, os.WNOHANG)
            if p == 0:
                return _waitid_echild(child, on_child_exit)
            if child is not None and p == child.pid:
                rc = _wait_status_to_rc(status)
                child.returncode = rc
                if on_child_exit is not None:
                    on_child_exit(rc)
        except ChildProcessError:
            return _waitid_echild(child, on_child_exit)

def _descendants_raw(root_pid, child=None, on_child_exit=None):
    echild = _reap_zombies(child, on_child_exit)
    if echild and (child is None or child.returncode is not None):
        return {}, True, True
    entries = {}
    unreadable = False
    parent_pid_s = str(os.getppid())
    root_pid_s = str(root_pid)
    try:
        with os.scandir("/proc") as it:
            for e in it:
                if not e.name.isdigit() or e.name == root_pid_s or e.name == parent_pid_s:
                    continue
                try:
                    with open(f"/proc/{e.name}/stat", "rb") as h:
                        fields = h.read().rsplit(b") ", 1)[1].split()
                    if not fields or fields[0] == b"Z" or len(fields) <= 19:
                        continue
                    entries[int(e.name)] = (int(fields[1]), fields[19].decode("ascii", errors="ignore"))
                except OSError as err:
                    if err.errno not in (errno.ENOENT, errno.ESRCH):
                        unreadable = True
                    continue
                except (IndexError, ValueError):
                    continue
    except OSError:
        return {}, False, echild
    found = {root_pid}
    while True:
        children = {p for p, (ppid, _) in entries.items() if ppid in found and p not in found}
        if not children:
            break
        found.update(children)
    found.discard(root_pid)
    result = {str(p): entries[p][1] for p in found if p in entries}
    verified = (not unreadable) and (bool(result) or echild)
    return result, verified, echild

def _descendants(root_pid, child=None, on_child_exit=None):
    result, verified, _ = _descendants_raw(root_pid, child, on_child_exit)
    return result if verified else None

def _kill_descendants(root_pid, sig, child, on_child_exit=None):
    if child is not None:
        if child.returncode is not None:
            if on_child_exit is not None:
                on_child_exit(child.returncode)
        else:
            rc = child.poll()
            if rc is not None:
                if on_child_exit is not None:
                    on_child_exit(rc)
            else:
                try:
                    os.killpg(child.pid, sig)
                except OSError:
                    pass
    desc, _, _ = _descendants_raw(root_pid, child, on_child_exit)
    for pid_s, st in desc.items():
        pid = int(pid_s)
        if _start(pid) == st:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
    return _descendants_raw(root_pid, child, on_child_exit)

def _poll_in(fd, timeout_s):
    if hasattr(select, "poll"):
        p = select.poll()
        p.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
        return bool(p.poll(max(0, int(timeout_s * 1000))))
    r, _, _ = select.select([fd], [], [], max(0.0, timeout_s))
    return bool(r)

def _finish_startup_term(child, send=None, on_child_exit=None):
    me = os.getpid()
    while True:
        _kill_descendants(me, signal.SIGKILL, child, on_child_exit)
        rem, verified, echild = _descendants_raw(me, child, on_child_exit)
        if echild and verified and not rem:
            if send is not None:
                send({"event": "clean_exit"})
            return 0
        time.sleep(0.02)

def main():
    event_w = int(sys.argv[1])
    ctrl_r = int(sys.argv[2])
    cwd = sys.argv[3] or None
    hard_s = float(sys.argv[4]) if sys.argv[4] else None
    cmd = sys.argv[5:]
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    ev = os.fdopen(event_w, "w", buffering=1)
    def send(obj):
        try:
            ev.write(json.dumps(obj) + "\\n")
            ev.flush()
        except OSError:
            pass
    subreaper_ok = False
    try:
        libc = ctypes.CDLL("libc.so.6")
        if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0:
            check = ctypes.c_int(0)
            if libc.prctl(PR_GET_CHILD_SUBREAPER, ctypes.byref(check), 0, 0, 0) == 0 and check.value == 1:
                subreaper_ok = True
    except Exception as err:
        send({"event": "error", "stage": "pre_spawn", "error": f"PR_SET_CHILD_SUBREAPER failed: {type(err).__name__}: {err}"})
        send({"event": "clean_exit"})
        return 1
    if not subreaper_ok:
        send({"event": "error", "stage": "pre_spawn", "error": "PR_SET_CHILD_SUBREAPER registration failed"})
        send({"event": "clean_exit"})
        return 1
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    term_flag = [False]
    in_startup = [True]
    def _on_term(_signum, _frame):
        term_flag[0] = True
        if in_startup[0]:
            raise _StartupTerm()
    signal.signal(signal.SIGTERM, _on_term)
    active_child = [None]
    child_exited = [False]
    def on_child_exit(rc):
        if not child_exited[0]:
            child_exited[0] = True
            send({"event": "exit", "returncode": rc})
    try:
        return _run_supervised(cmd, cwd, hard_s, ctrl_r, send, term_flag, in_startup, active_child, child_exited, on_child_exit)
    except _StartupTerm:
        in_startup[0] = False
        send({"event": "error", "stage": "post_spawn", "error": "terminated during startup"})
        return _finish_startup_term(active_child[0], send=send, on_child_exit=on_child_exit)

def _run_supervised(cmd, cwd, hard_s, ctrl_r, send, term_flag, in_startup, active_child, child_exited, on_child_exit):
    if term_flag[0]:
        send({"event": "error", "stage": "pre_spawn", "error": "terminated before spawn"})
        send({"event": "clean_exit"})
        return 0
    send({"event": "ready", "subreaper": True})
    try:
        perm = os.read(ctrl_r, 1)
    except _StartupTerm:
        send({"event": "error", "stage": "pre_spawn", "error": "terminated before spawn permission"})
        send({"event": "clean_exit"})
        return 0
    except OSError:
        perm = b""
    if perm != b"G" or term_flag[0]:
        send({"event": "error", "stage": "pre_spawn", "error": "spawn aborted before permission"})
        send({"event": "clean_exit"})
        return 0
    try:
        child = subprocess.Popen(cmd, cwd=cwd, start_new_session=True, close_fds=True)
        active_child[0] = child
    except _StartupTerm:
        in_startup[0] = False
        send({"event": "error", "stage": "post_spawn", "error": "terminated during spawn"})
        return _finish_startup_term(active_child[0], send=send, on_child_exit=on_child_exit)
    except BaseException as err:
        in_startup[0] = False
        if isinstance(err, OSError) and active_child[0] is None and _waitid_echild(None, on_child_exit):
            send({"event": "error", "stage": "pre_spawn", "error": f"{type(err).__name__}: {err}"})
            send({"event": "clean_exit"})
            return 1
        send({"event": "error", "stage": "post_spawn", "error": f"{type(err).__name__}: {err}"})
        _finish_startup_term(active_child[0], send=send, on_child_exit=on_child_exit)
        return 1
    try:
        os.chdir("/")
    except OSError:
        pass
    me = os.getpid()
    closing = False
    if term_flag[0]:
        in_startup[0] = False
        return _finish_startup_term(child, send=send, on_child_exit=on_child_exit)
    send({"event": "spawn", "pid": child.pid, "start": _start(child.pid), "subreaper": True})
    in_startup[0] = False
    hard_deadline = (time.monotonic() + hard_s) if hard_s is not None else None
    hard_killed = False
    buf = b""
    while True:
        if not child_exited[0]:
            rc = child.poll()
            if rc is not None:
                on_child_exit(rc)
        if child_exited[0]:
            _reap_zombies(child, on_child_exit)
        if hard_deadline is not None and not hard_killed and time.monotonic() >= hard_deadline:
            _kill_descendants(me, signal.SIGKILL, child, on_child_exit)
            if not child_exited[0]:
                rc = child.poll()
                if rc is not None:
                    on_child_exit(rc)
            if child_exited[0]:
                rem, verified, echild = _descendants_raw(me, child, on_child_exit)
                if echild and verified and not rem:
                    hard_killed = True
        if term_flag[0]:
            _kill_descendants(me, signal.SIGKILL, child, on_child_exit)
            closing = True
        if closing:
            if not child_exited[0]:
                rc = child.poll()
                if rc is not None:
                    on_child_exit(rc)
            if child_exited[0]:
                rem, verified, echild = _descendants_raw(me, child, on_child_exit)
                if echild and verified and not rem:
                    send({"event": "clean_exit"})
                    return 0
                _kill_descendants(me, signal.SIGKILL, child, on_child_exit)
            else:
                _kill_descendants(me, signal.SIGKILL, child, on_child_exit)
            time.sleep(0.02)
            continue
        timeout = 0.02
        if hard_deadline is not None and not hard_killed:
            timeout = min(timeout, max(0.002, hard_deadline - time.monotonic()))
        try:
            ready = _poll_in(ctrl_r, timeout)
        except (OSError, ValueError):
            _kill_descendants(me, signal.SIGKILL, child, on_child_exit)
            closing = True
            continue
        if not ready:
            continue
        try:
            chunk = os.read(ctrl_r, 4096)
        except OSError:
            _kill_descendants(me, signal.SIGKILL, child, on_child_exit)
            closing = True
            continue
        if not chunk:
            # Control pipe EOF means the controller closed or exited; terminate the supervised tree.
            _kill_descendants(me, signal.SIGKILL, child, on_child_exit)
            closing = True
            continue
        buf += chunk
        while b"\\n" in buf:
            line, buf = buf.split(b"\\n", 1)
            cmd_text = line.decode("utf-8", errors="ignore").strip()
            if cmd_text == "descendants":
                rem, verified, echild = _descendants_raw(me, child, on_child_exit)
                send({"event": "descendants", "pids": rem if verified else None, "echild": bool(echild and verified)})
            elif cmd_text.startswith("kill:"):
                try:
                    sig = int(cmd_text.split(":", 1)[1])
                except ValueError:
                    sig = signal.SIGKILL
                rem, verified, echild = _kill_descendants(me, sig, child, on_child_exit)
                send({"event": "killed", "remaining": rem if verified else None, "echild": bool(echild and verified)})
            elif cmd_text == "close":
                closing = True
                break
    send({"event": "clean_exit"})
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except _StartupTerm:
        sys.exit(_finish_startup_term(None))
"""


def _poll_fd_readable(fd: int, timeout_s: float) -> bool:
    """Wait until ``fd`` is readable/closed without ``select.select``'s FD_SETSIZE (1024) limit."""
    if fd < 0:
        return False
    if hasattr(select, "poll"):
        poller = select.poll()
        poller.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
        events = poller.poll(max(0, int(max(0.0, timeout_s) * 1000)))
        return bool(events)
    ready, _, _ = select.select([fd], [], [], max(0.0, timeout_s))
    return bool(ready)


class _SupervisedProcess:
    """Popen-compatible handle backed by a Linux PR_SET_CHILD_SUBREAPER helper process.

    Because the kernel reparents all surviving descendants (even ``start_new_session=True, env={}``
    children whose parent exited immediately) to the per-attempt subreaper PID rather than PID 1,
    every descendant stays attributable until explicitly reaped."""

    def __init__(self, reaper: Any, pid: int, root_start: str | None,
                 event_r: int, ctrl_w: int) -> None:
        self._reaper = reaper
        self.pid = pid
        self.root_start = root_start
        self.reaper_pid = reaper.pid
        self.returncode: int | None = None
        self._event_r = event_r
        self._ctrl_w = ctrl_w
        self._buf = b""
        self._lock = threading.Lock()
        self._closed = False
        self._reaper_lost = False
        self._saw_clean_exit = False
        self._last_echild = False

    def _drain_events(self, wait_s: float = 0.0, *, want: str | None = None,
                      drain_to_eof: bool = False) -> dict[str, Any] | None:
        deadline = time.monotonic() + max(0.0, wait_s)
        while True:
            while b"\n" in self._buf:
                line, self._buf = self._buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line.decode("utf-8", errors="replace"))
                except ValueError:
                    continue
                ev = msg.get("event")
                if ev == "exit":
                    self.returncode = int(msg.get("returncode", 0))
                elif ev == "clean_exit":
                    self._saw_clean_exit = True
                if want is not None and ev == want:
                    return msg
            if self._event_r < 0:
                return None
            if want is None and not drain_to_eof and self.returncode is not None:
                return None
            rem = deadline - time.monotonic()
            if rem <= 0 and wait_s > 0:
                return None
            try:
                ready = _poll_fd_readable(self._event_r, max(0.0, rem) if wait_s > 0 else 0.0)
            except (OSError, ValueError):
                return None
            if not ready:
                return None
            try:
                chunk = os.read(self._event_r, 4096)
            except OSError:
                return None
            if not chunk:
                if not self._closed and self._reaper.poll() is not None:
                    self._reaper_lost = True
                    if self.returncode is None:
                        sigchld_ign = signal.getsignal(signal.SIGCHLD) == signal.SIG_IGN
                        if sigchld_ign and not self._saw_clean_exit:
                            self.returncode = -1
                        else:
                            self.returncode = self._reaper.returncode if self._reaper.returncode is not None else -1
                return None
            self._buf += chunk

    def poll(self) -> int | None:
        with self._lock:
            if self.returncode is not None:
                return self.returncode
            self._drain_events(0.0)
            if self.returncode is None and not self._closed and self._reaper.poll() is not None:
                # Drain any already-buffered exit event on the pipe before assuming reaper loss.
                self._drain_events(0.05, drain_to_eof=True)
                if self.returncode is None:
                    self._reaper_lost = True
                    sigchld_ign = signal.getsignal(signal.SIGCHLD) == signal.SIG_IGN
                    if sigchld_ign and not self._saw_clean_exit:
                        self.returncode = -1
                    else:
                        self.returncode = self._reaper.returncode if self._reaper.returncode is not None else -1
            return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        while True:
            rc = self.poll()
            if rc is not None:
                return rc
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise subprocess.TimeoutExpired(str(self.pid), timeout or 0.0)
                step = min(0.05, rem)
            else:
                step = 0.05
            with self._lock:
                self._drain_events(step)
                if self.returncode is not None:
                    return self.returncode
            if not self._closed and self._reaper.poll() is not None:
                with self._lock:
                    self._drain_events(0.05, drain_to_eof=True)
                    if self.returncode is not None:
                        return self.returncode
                    self._reaper_lost = True
                    sigchld_ign = signal.getsignal(signal.SIGCHLD) == signal.SIG_IGN
                    if sigchld_ign and not self._saw_clean_exit:
                        self.returncode = -1
                    else:
                        self.returncode = self._reaper.returncode if self._reaper.returncode is not None else -1
                return self.returncode

    def terminate(self) -> None:
        if self.poll() is None:
            os.kill(self.pid, signal.SIGTERM)

    def kill(self) -> None:
        if self.poll() is None:
            os.kill(self.pid, signal.SIGKILL)

    def subreaper_descendants(self, timeout_s: float = 0.5) -> dict[int, str] | None:
        with self._lock:
            self._last_echild = False
            if self._closed or self._reaper_lost or self._ctrl_w < 0 or self._reaper.poll() is not None:
                if not self._closed and self._reaper.poll() is not None:
                    self._reaper_lost = True
                return None
            try:
                os.write(self._ctrl_w, b"descendants\n")
            except OSError:
                self._reaper_lost = True
                return None
            msg = self._drain_events(timeout_s, want="descendants")
            if msg is None:
                return None
            raw = msg.get("pids")
            if not isinstance(raw, Mapping):
                return None
            self._last_echild = bool(msg.get("echild"))
            return {int(k): str(v) for k, v in raw.items() if str(k).isdigit()}

    def subreaper_kill(self, sig: int, timeout_s: float = 0.5) -> dict[int, str] | None:
        with self._lock:
            self._last_echild = False
            if self._closed or self._reaper_lost or self._ctrl_w < 0 or self._reaper.poll() is not None:
                if not self._closed and self._reaper.poll() is not None:
                    self._reaper_lost = True
                return None
            try:
                os.write(self._ctrl_w, f"kill:{int(sig)}\n".encode("ascii"))
            except OSError:
                self._reaper_lost = True
                return None
            msg = self._drain_events(timeout_s, want="killed")
            if msg is None:
                return None
            raw = msg.get("remaining")
            if not isinstance(raw, Mapping):
                return None
            self._last_echild = bool(msg.get("echild"))
            return {int(k): str(v) for k, v in raw.items() if str(k).isdigit()}

    def close_reaper(self, *, wait_s: float = 0.5) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._ctrl_w >= 0:
                try:
                    os.write(self._ctrl_w, b"close\n")
                except OSError:
                    pass
                try:
                    os.close(self._ctrl_w)
                except OSError:
                    pass
                self._ctrl_w = -1
            if self._event_r >= 0:
                # Drain any already-sent or closing exit events (even across short reads) before closing.
                if self.returncode is None or wait_s > 0:
                    self._drain_events(max(0.05, wait_s) if self.returncode is None else min(0.05, wait_s), drain_to_eof=True)
                try:
                    os.close(self._event_r)
                except OSError:
                    pass
                self._event_r = -1
        if wait_s > 0:
            try:
                self._reaper.wait(timeout=wait_s)
            except subprocess.TimeoutExpired:
                pass


def _cleanup_failed_subreaper(reaper: Any, *, event_r: int, ctrl_w: int,
                              marker: str | None, min_start: int | None,
                              spawned_pid: int | None = None,
                              spawned_start: str | None = None,
                              pre_spawn_error: bool = False,
                              spawn_permitted: bool = True,
                              initial_buf: bytes = b"") -> None:
    """Stop and verify an entire subreaper + child tree if the startup handshake fails or times out.
    Raises ``GpuStateError`` if the subreaper died abnormally or cannot confirm kernel ECHILD after
    a child may have been spawned."""
    reaper_pid = getattr(reaper, "pid", None)
    reaper_start = _pid_starttime(reaper_pid) if isinstance(reaper_pid, int) else None
    if ctrl_w >= 0:
        try:
            os.write(ctrl_w, b"kill:9\nclose\n" if spawn_permitted else b"A")
        except OSError:
            pass
        try:
            os.close(ctrl_w)
        except OSError:
            pass
    known: dict[int, str] = {}
    if isinstance(spawned_pid, int) and spawned_start is not None:
        known[spawned_pid] = spawned_start
    elif isinstance(spawned_pid, int):
        st = _pid_starttime(spawned_pid)
        if st is not None:
            known[spawned_pid] = st
    if isinstance(reaper_pid, int) and reaper_start is not None:
        known[reaper_pid] = reaper_start
    # Capture any already-reparented descendants before signalling the subreaper.
    if isinstance(reaper_pid, int):
        pre_tree, _, _ = _process_tree_checked(
            reaper_pid, marker=marker, root_start=reaper_start, known_starts=known,
            min_start=min_start, reaper_pid=reaper_pid,
        )
        _merge_tree(known, pre_tree)
    # Give a still-live subreaper a bounded chance to SIGKILL its reparented descendants and emit an
    # explicit clean_exit event confirming ECHILD before forcefully killing the subreaper itself.
    saw_clean_exit = False
    ev_buf = initial_buf

    def _consume_ev_buf() -> None:
        nonlocal ev_buf, saw_clean_exit
        while b"\n" in ev_buf:
            line, ev_buf = ev_buf.split(b"\n", 1)
            if not line.strip():
                continue
            try:
                msg = json.loads(line.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            if isinstance(msg, Mapping) and msg.get("event") == "clean_exit":
                saw_clean_exit = True

    def _drain_cleanup_events(wait_limit: float) -> None:
        nonlocal ev_buf
        _consume_ev_buf()
        if event_r < 0:
            return
        end_at = time.monotonic() + max(0.0, wait_limit)
        while True:
            rem = end_at - time.monotonic()
            try:
                ready = _poll_fd_readable(event_r, min(0.02, max(0.0, rem)))
            except (OSError, ValueError):
                break
            if ready:
                try:
                    chunk = os.read(event_r, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                ev_buf += chunk
                _consume_ev_buf()
                if saw_clean_exit:
                    break
            elif rem <= 0 or (hasattr(reaper, "poll") and reaper.poll() is not None):
                break

    reaper_confirmed_clean = False
    try:
        if hasattr(reaper, "poll") and reaper.poll() is None:
            if isinstance(reaper_pid, int) and reaper_start is not None and _pid_starttime(reaper_pid) == reaper_start:
                try:
                    os.kill(reaper_pid, signal.SIGTERM)
                except OSError:
                    pass
            elif hasattr(reaper, "terminate"):
                try:
                    reaper.terminate()
                except OSError:
                    pass
            _drain_cleanup_events(min(FORCE_STOP_S, 2.0) if spawn_permitted else min(FORCE_STOP_S, 0.25))
            if hasattr(reaper, "wait") and _bounded_wait(reaper, min(FORCE_STOP_S, 2.0) if spawn_permitted else min(FORCE_STOP_S, 0.25)):
                _drain_cleanup_events(0.05)
                reaper_confirmed_clean = saw_clean_exit
        elif hasattr(reaper, "poll"):
            _drain_cleanup_events(0.05)
            reaper_confirmed_clean = saw_clean_exit
    except Exception:
        pass
    finally:
        if event_r >= 0:
            try:
                os.close(event_r)
            except OSError:
                pass
    for pid, st in list(known.items()):
        if pid == reaper_pid:
            continue
        if _pid_starttime(pid) == st:
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    try:
        if hasattr(reaper, "kill") and reaper.poll() is None:
            reaper.kill()
        if hasattr(reaper, "wait") and reaper.poll() is None:
            _bounded_wait(reaper, FORCE_STOP_S)
    except Exception:
        pass
    scan_ok = True
    scan_err: str | None = None
    last_fresh: dict[int, str] = {}
    for _ in range(3):
        fresh, ok, err = _process_tree_checked(
            reaper_pid or 0, marker=marker, root_start=reaper_start,
            known_starts=known, min_start=min_start,
        )
        scan_ok, scan_err, last_fresh = ok, err, fresh
        _merge_tree(known, fresh)
        living = {}
        for p, s in known.items():
            pst, pok = _pid_starttime_checked(p)
            if not pok:
                scan_ok = False
                scan_err = scan_err or f"/proc/{p}/stat unreadable"
            if pst == s or p in fresh or not pok:
                living[p] = s
        if not living and (not hasattr(reaper, "poll") or reaper.poll() is not None) and ok and scan_ok:
            break
        attempted, succeeded = _signal_tree(reaper_pid or 0, living, signal.SIGKILL, root_start=reaper_start)
        wait_s = FORCE_STOP_S if (succeeded or not attempted) else min(FORCE_STOP_S, 0.05)
        if hasattr(reaper, "wait") and reaper.poll() is None:
            _bounded_wait(reaper, wait_s)
        _wait_tree_exit(living, wait_s)
        if attempted and not succeeded:
            break
    remaining = []
    for p, s in known.items():
        pst, pok = _pid_starttime_checked(p)
        if not pok:
            scan_ok = False
            scan_err = scan_err or f"/proc/{p}/stat unreadable"
        if pst == s or p in last_fresh or not pok:
            remaining.append(p)
    if hasattr(reaper, "poll") and reaper.poll() is None and isinstance(reaper_pid, int) and reaper_pid not in remaining:
        remaining.append(reaper_pid)
    if remaining:
        raise GpuStateError(
            f"failed to clean up subreaper/child process(es) {sorted(remaining)} after handshake failure; refusing to continue"
        )
    if not scan_ok:
        raise GpuStateError(
            f"cannot verify subreaper handshake cleanup (/proc scan failed: {scan_err}); refusing to continue"
        )
    if spawn_permitted and not pre_spawn_error and not reaper_confirmed_clean:
        rc = reaper.poll() if hasattr(reaper, "poll") else None
        raise GpuStateError(
            f"subreaper exited abnormally without clean_exit confirmation after spawn permission (rc={rc}); "
            "detached descendants cannot be proven dead"
        )


def _spawn_supervised(command: Any, *, stdout: Any, stderr: Any, env: Mapping[str, str],
                      cwd: Any = None, hard_timeout_s: float | None = None,
                      deadline: float | None = None, owner: list[Any] | None = None) -> Any:
    """Launch ``command`` under a Linux PR_SET_CHILD_SUBREAPER helper (even through transparent Popen wrappers)."""
    if not sys.platform.startswith("linux"):
        proc = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env, cwd=cwd, start_new_session=True)
        if owner is not None:
            owner.append(proc)
        return proc
    if deadline is not None and time.monotonic() >= deadline:
        raise subprocess.TimeoutExpired(list(command), max(0.0, hard_timeout_s or 0.0))
    # Only enable the out-of-process hard timeout watchdog when os.kill is not fault-injected.
    effective_hard = hard_timeout_s if (hard_timeout_s is not None and os.kill is _REAL_OS_KILL and os.killpg is _REAL_OS_KILLPG) else None
    min_start = _boot_jiffies()
    marker = env.get(SERVER_INSTANCE_ENV)
    event_r = event_w = ctrl_r = ctrl_w = -1
    reaper: Any = None
    handed_off = False
    spawn_permitted = False
    spawn_msg: dict[str, Any] | None = None
    pre_spawn_error = False
    proc_obj: Any = None
    buf = b""
    try:
        event_r, event_w = os.pipe()
        ctrl_r, ctrl_w = os.pipe()
        reaper_cmd = [
            sys.executable, "-c", _SUBREAPER_SCRIPT, str(event_w), str(ctrl_r),
            str(cwd) if cwd is not None else "", "" if effective_hard is None else f"{max(0.0, effective_hard):.6f}",
            *map(str, command),
        ]
        reaper = subprocess.Popen(
            reaper_cmd, stdout=stdout, stderr=stderr, env=env, start_new_session=True,
            pass_fds=(event_w, ctrl_r),
        )
        fd_w, event_w = event_w, -1
        if fd_w >= 0:
            try:
                os.close(fd_w)
            except OSError:
                pass
        fd_r, ctrl_r = ctrl_r, -1
        if fd_r >= 0:
            try:
                os.close(fd_r)
            except OSError:
                pass
        # Minimal mock test doubles without a real OS subprocess interface skip the pipe handshake.
        if not (hasattr(reaper, "wait") and hasattr(reaper, "poll") and isinstance(getattr(reaper, "pid", None), int)):
            for fd_close in (event_r, ctrl_w):
                if fd_close >= 0:
                    try:
                        os.close(fd_close)
                    except OSError:
                        pass
            event_r = ctrl_w = -1
            proc_obj = reaper
            if owner is not None:
                owner.append(reaper)
            handed_off = True
            return reaper

        default_deadline = time.monotonic() + 10.0
        spawn_deadline = min(default_deadline, deadline) if deadline is not None else default_deadline

        def _read_event(read_deadline: float) -> tuple[dict[str, Any] | None, bool]:
            nonlocal buf
            while True:
                if b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    try:
                        parsed = json.loads(line.decode("utf-8", errors="replace"))
                        return (parsed if isinstance(parsed, Mapping) else None), False
                    except ValueError:
                        return None, False
                rem = read_deadline - time.monotonic()
                if rem <= 0:
                    return None, True
                ready = _poll_fd_readable(event_r, min(0.05, rem))
                if ready:
                    chunk = os.read(event_r, 4096)
                    if not chunk:
                        return None, False
                    buf += chunk
                elif reaper.poll() is not None:
                    return None, False

        ready_msg, timed_out = _read_event(spawn_deadline)
        if isinstance(ready_msg, Mapping) and ready_msg.get("event") == "error" and ready_msg.get("stage") == "pre_spawn":
            pre_spawn_error = True
        if timed_out or not isinstance(ready_msg, Mapping) or ready_msg.get("event") != "ready" or ready_msg.get("subreaper") is not True:
            if timed_out and deadline is not None:
                raise subprocess.TimeoutExpired(list(command), max(0.0, hard_timeout_s or 0.0))
            detail = (ready_msg or {}).get("error") if isinstance(ready_msg, Mapping) else None
            detail = detail or ("subreaper ready handshake timed out" if timed_out else "subreaper failed before ready")
            raise OSError(detail)
        if time.monotonic() >= spawn_deadline:
            if deadline is not None:
                raise subprocess.TimeoutExpired(list(command), max(0.0, hard_timeout_s or 0.0))
            raise OSError("subreaper spawn handshake timed out before permission")
        spawn_permitted = True
        os.write(ctrl_w, b"G")
        spawn_msg, timed_out = _read_event(spawn_deadline)
        if isinstance(spawn_msg, Mapping) and spawn_msg.get("event") == "error" and spawn_msg.get("stage") == "pre_spawn":
            pre_spawn_error = True
        if timed_out or not isinstance(spawn_msg, Mapping) or spawn_msg.get("event") != "spawn" or spawn_msg.get("subreaper") is not True:
            if timed_out and deadline is not None:
                raise subprocess.TimeoutExpired(list(command), max(0.0, hard_timeout_s or 0.0))
            detail = (spawn_msg or {}).get("error") if isinstance(spawn_msg, Mapping) else None
            detail = detail or ("subreaper spawn handshake timed out" if timed_out else "subreaper failed to spawn command")
            raise OSError(detail)
        proc_obj = _SupervisedProcess(reaper, int(spawn_msg["pid"]), spawn_msg.get("start"), event_r, ctrl_w)
        proc_obj._buf = buf
        if owner is not None:
            owner.append(proc_obj)
        handed_off = True
        return proc_obj
    finally:
        owned_by_caller = handed_off or (owner is not None and proc_obj is not None and proc_obj in owner)
        if not owned_by_caller:
            for fd in (event_w, ctrl_r):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            if reaper is not None and hasattr(reaper, "wait") and hasattr(reaper, "poll") and isinstance(getattr(reaper, "pid", None), int):
                spawned_pid = int(spawn_msg["pid"]) if isinstance(spawn_msg, Mapping) and str(spawn_msg.get("pid", "")).isdigit() else None
                spawned_start = spawn_msg.get("start") if isinstance(spawn_msg, Mapping) else None
                _cleanup_failed_subreaper(
                    reaper, event_r=event_r, ctrl_w=ctrl_w, marker=marker, min_start=min_start,
                    spawned_pid=spawned_pid, spawned_start=spawned_start,
                    pre_spawn_error=pre_spawn_error, spawn_permitted=spawn_permitted,
                    initial_buf=buf,
                )
            else:
                for fd in (event_r, ctrl_w):
                    if fd >= 0:
                        try:
                            os.close(fd)
                        except OSError:
                            pass


class ServiceError(RuntimeError):
    pass


class GpuStateError(BaseException):
    """The GPU is left in a state that no measurement may follow (an MPS daemon that would not stop). A
    BaseException, so no phase, precision fallback, or per-model handler swallows it: the run stops."""


# Copy i > 0 of a backend listens on <its port> + offset + i: the two backends' copies never share a port (both
# sides' copies run at once with acc_overlap), for up to MAX_COPIES copies a side.
REPLICA_PORT_OFFSETS = {"trtmc": 20, "reference": 50}
MAX_COPIES = 16
REPLICA_HEADROOM_MIB = 24 * 1024  # GPU memory left free next to the replicas
REPLICA_GROWTH = 1.5  # a replica's peak over its memory once loaded (activations, KV cache)


def _teardown_served_process(
    *,
    process: Any,
    proc_owner: list[Any],
    log_handle: Any,
    out: Path,
    port: int,
    marker: str,
    root_start: str | None,
    min_start: int | None,
    force_stop: dict[str, bool],
    state: dict[str, Any],
) -> None:
    """Stop a supervised server process with SIGINT deferred and re-entrant safety across retry/outer-finally."""
    teardown_main_thread = threading.current_thread() is threading.main_thread()
    prev_teardown_sigint: Any = None
    teardown_sigint_deferred = False

    def _defer_teardown_sigint(_signum: int, _frame: Any) -> None:
        nonlocal teardown_sigint_deferred
        teardown_sigint_deferred = True

    def _install_teardown_sigint() -> None:
        nonlocal prev_teardown_sigint
        if not teardown_main_thread or prev_teardown_sigint is not None:
            return
        try:
            prev_teardown_sigint = signal.signal(signal.SIGINT, _defer_teardown_sigint)
        except (ValueError, OSError):
            prev_teardown_sigint = None

    try:
        mem_text: str | None = None
        try:
            _install_teardown_sigint()
            if process is None and proc_owner:
                process = proc_owner[0]
            if process is not None and root_start is None:
                root_start = getattr(process, "root_start", None) or _pid_starttime(process.pid)
            if process is not None and not force_stop["flag"] and not state.get("mem_read"):
                try:
                    mem_text = json.dumps(memory_nodes(process.pid), indent=2) + "\n"
                    state["mem_read"] = True
                except Exception:  # noqa: BLE001 - diagnostic read failure must never delay stopping
                    mem_text = None
        except KeyboardInterrupt as exc:
            state["interrupt"] = state.get("interrupt") or exc
            force_stop["flag"] = True
            mem_text = None
            try:
                _install_teardown_sigint()
            except KeyboardInterrupt:
                pass
        if process is None and proc_owner:
            process = proc_owner[0]
        if process is not None and root_start is None:
            root_start = getattr(process, "root_start", None) or _pid_starttime(process.pid)
        if teardown_sigint_deferred:
            state["sigint_deferred"] = True
            force_stop["flag"] = True
        try:
            if process is not None and not state.get("stopped"):
                for attempt_idx in range(2):
                    try:
                        _invoke_stop(process, force=(force_stop["flag"] or attempt_idx > 0), port=port,
                                     marker=marker, root_start=root_start, min_start=min_start)
                        state["stopped"] = True
                        break
                    except KeyboardInterrupt as exc:
                        state["interrupt"] = state.get("interrupt") or exc
                        force_stop["flag"] = True
                        try:
                            _install_teardown_sigint()
                        except KeyboardInterrupt:
                            pass
            elif process is None:
                state["stopped"] = True
        except BaseException as err:
            state["stop_error"] = err
            state["stopped"] = True
        finally:
            if log_handle is not None and not state.get("log_closed"):
                state["log_closed"] = True
                try:
                    log_handle.close()
                except OSError:
                    pass
        if (process is not None and mem_text is None and not state.get("mem_read")
                and state.get("interrupt") is None and not teardown_sigint_deferred):
            try:
                mem_text = json.dumps(memory_nodes(process.pid), indent=2) + "\n"
                state["mem_read"] = True
            except KeyboardInterrupt as exc:
                state["interrupt"] = exc
                mem_text = None
            except Exception:  # noqa: BLE001
                mem_text = None
        if mem_text is not None:
            _atomic_write_text(out / MEMORY_NODES, mem_text)
    finally:
        if teardown_sigint_deferred:
            state["sigint_deferred"] = True
        if teardown_main_thread and prev_teardown_sigint is not None:
            try:
                signal.signal(signal.SIGINT, prev_teardown_sigint)
            except (ValueError, OSError):
                pass


def _serve_env(environment: Environment) -> dict[str, str]:
    repo = environment.path("repo")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": f"{repo}/apps/perf_serving:{repo}/apps/benchmark:{repo}/core/builder:{repo}"}
    if environment.values.get("hf_hub_cache"):  # the cache that checkpoint retention manages
        env["HF_HUB_CACHE"] = str(environment["hf_hub_cache"])
        # Remote-code modules are generated Python, separate from immutable checkpoint snapshots.
        env.setdefault("HF_MODULES_CACHE", str(Path(environment["hf_hub_cache"]).parent / "hf-modules"))
    # The machine's own additions, for example the cuDNN a Jetson Thor's serving interpreter must load.
    env.update({key: str(value) for key, value in (environment.values.get("serve_env") or {}).items()})
    return env


def build_env(environment: Environment) -> dict[str, str]:
    """Environment of bundle builds and checkpoint downloads (online, plus the environment's build_env). The
    runtime's build directory leads CMAKE_PREFIX_PATH: a family build that loads its own native library (BLIP's
    FP32 kernels) finds the one the worker serves with, since the source-tree build installs no native package."""
    env = {**_serve_env(environment), **{key: str(value) for key, value in
                                         (environment.values.get("build_env") or {}).items()}}
    env.pop("HF_HUB_OFFLINE", None)
    if environment.values.get("runtime_root"):
        prefixes = [str(environment["runtime_root"]), *env.get("CMAKE_PREFIX_PATH", "").split(os.pathsep)]
        env["CMAKE_PREFIX_PATH"] = os.pathsep.join(dict.fromkeys(prefix for prefix in prefixes if prefix))
    return env


@contextmanager
def gpu_exclusive(environment: Environment) -> Iterator[None]:
    """Hold the host's GPU lock (``gpu_lock`` in the environment): bundle builds and timing phases take it,
    so no measurement overlaps a build on the same GPU. Acc phases run without it."""
    path = environment.values.get("gpu_lock")
    if not path:
        yield
        return
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _required_prepared_paths(model: Mapping[str, Any]) -> list[str]:
    """Relative paths inside a model's reference environment that must exist for reuse/preflight/build.

    Directory requirements end with ``/``; all other entries must be regular files (or symlinks to files).
    """
    paths: list[str] = []
    candidate = model.get("candidate") or {}
    reference = model.get("reference") or {}
    cand_dir = candidate.get("model_directory")
    if isinstance(cand_dir, str) and cand_dir:
        paths.append(cand_dir.rstrip("/") + "/")
        for rel in candidate.get("required_files") or ():
            if isinstance(rel, str) and rel:
                paths.append(str(Path(cand_dir) / rel))
    ref_dir = reference.get("model_directory")
    if isinstance(ref_dir, str) and ref_dir:
        paths.append(ref_dir.rstrip("/") + "/")
        for rel in reference.get("required_files") or ():
            if isinstance(rel, str) and rel:
                paths.append(str(Path(ref_dir) / rel))
    for rel in reference.get("prepare_outputs") or ():
        if isinstance(rel, str) and rel:
            paths.append(rel)
    options = reference.get("options") or {}
    if isinstance(options, Mapping):
        for val in options.values():
            if isinstance(val, str) and val.startswith("trtmc-reference/"):
                paths.append(val)
    seen: list[str] = []
    for p in paths:
        if p not in seen:
            seen.append(p)
    return seen


def _reference_env_command(environment: Environment, model: Mapping[str, Any], *, check_only: bool = False) -> list[str]:
    reference = model.get("reference") or {}
    command = [str(environment["serve_python"]), "-m", "trtmc_perf_serving", "reference-env",
               "--root", str(environment.path("reference_env_root"))]
    if reference.get("requirements"):
        command += ["--requirements", str(environment.path("repo") / reference["requirements"])]
    if reference.get("build_isolation") is False:
        command.append("--no-build-isolation")
    if reference.get("prepare"):
        command += ["--prepare", str(environment.path("repo") / reference["prepare"])]
    for path in reference.get("prepare_inputs") or ():  # what the preparation reads besides itself
        command += ["--prepare-input", str(environment.path("repo") / path)]
    for rel in _required_prepared_paths(model):
        command += ["--require-path", rel]
    if check_only:
        command.append("--check-only")
    return command


def cached_reference_python(environment: Environment, model: Mapping[str, Any]) -> str | None:
    """Return an existing validated cached reference interpreter without creating or modifying anything."""
    reference = model.get("reference") or {}
    if not reference.get("requirements") and not reference.get("prepare"):
        serve = str(environment.values.get("serve_python") or "")
        return serve if serve and Path(serve).is_file() else None
    if not environment.values.get("reference_env_root") or not environment.values.get("serve_python"):
        return None
    if not environment.values.get("repo"):
        return None
    ref_root = environment.path("reference_env_root")
    if not ref_root.is_dir():
        return None
    completed = subprocess.run(
        _reference_env_command(environment, model, check_only=True),
        capture_output=True, text=True, env=build_env(environment),
        cwd=environment.path("repo"), timeout=300,
    )
    if completed.returncode != 0:
        return None
    lines = completed.stdout.strip().splitlines()
    if not lines:
        return None
    try:
        parsed = json.loads(lines[-1])
    except ValueError:
        return None
    py = parsed.get("python") if isinstance(parsed, dict) else None
    return str(py) if isinstance(py, str) and py else None


def reference_python(environment: Environment, model: Mapping[str, Any]) -> str:
    """The native reference's interpreter: the serving one, or an environment that layers the model's
    ``reference.requirements`` (a file relative to the repository) on it, created once and cached."""
    reference = model.get("reference") or {}
    if not reference.get("requirements") and not reference.get("prepare"):
        return str(environment["serve_python"])
    command = _reference_env_command(environment, model, check_only=False)
    completed = subprocess.run(command, capture_output=True, text=True, env=build_env(environment),
                               cwd=environment.path("repo"), timeout=10800)
    if completed.returncode != 0:
        raise ServiceError(f"reference environment for {model['catalog_profile']} failed: {completed.stderr[-800:]}")
    return json.loads(completed.stdout.strip().splitlines()[-1])["python"]


def platform_fingerprint(environment: Environment, python: str | None = None) -> dict[str, Any]:
    """Fingerprint of a serving environment (GPU architecture, framework and CUDA versions)."""
    completed = subprocess.run([python or str(environment["serve_python"]), "-m", "trtmc_perf_serving", "platform"],
                               capture_output=True, text=True, env=_serve_env(environment),
                               cwd=environment.path("repo"), check=True)
    return json.loads(completed.stdout.strip().splitlines()[-1])


def platform_id(fingerprint: Mapping[str, Any]) -> str:
    """Readable, stable platform name: GPU architecture plus a hash of the whole fingerprint."""
    from .suites import canonical, sha256_text

    return f"{fingerprint.get('gpu_arch', 'unknown')}-{sha256_text(canonical(dict(fingerprint)))[:10]}"


def _open_regular_file(path: Path, flags: int, mode: str, *, perm: int = 0o644) -> Any:
    """Open ``path`` without blocking on FIFOs or following symlinks; reject non-regular files."""
    try:
        fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, perm)
    except OSError as error:
        raise ServiceError(f"refusing to open non-regular or blocked path {path}: {error}") from error
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ServiceError(f"refusing to use non-regular file {path}")
        try:
            os.set_blocking(fd, True)
        except OSError:
            pass
        return os.fdopen(fd, mode)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _write_regular_text(path: Path, text: str) -> None:
    with _open_regular_file(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, "w") as handle:
        handle.write(text)


def _read_regular_text_tail(path: Path, limit: int = 600) -> str:
    try:
        with _open_regular_file(path, os.O_RDONLY, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max(limit * 4, 4096)))
            return handle.read().decode("utf-8", errors="replace")[-limit:]
    except (OSError, ServiceError):
        return ""


@contextmanager
def serving(environment: Environment, model: dict[str, Any], backend: str, out: Path, *,
            mode: str = "eager", precision: str | None = None, deterministic: bool = False,
            isolate_requests: bool = False, python: str | None = None, keep_artifacts: bool = False, memory_probe: bool = False,
            port: int | None = None, extra_env: Mapping[str, str] | None = None,
            service: str = "perf-serving", model_name: str = "trtmc",
            compile_fallback: str | None = None,
            _register_execution_service: bool = True) -> Iterator[dict[str, Any]]:
    """Run one server for the model; yields its URL and /v1/serving/info.

    backend: ``trtmc`` (candidate) or ``reference`` (generic HF adapters, run in ``python``: the model's
    reference environment). A ``compile`` mode reference that stopped serving (torch.compile failed on some
    request) fails the work it served when that work ends. ``compile_fallback``: why this eager server replaces a
    compile one (recorded with its evidence).
    """
    if service == "trtmc-server":
        if backend != "trtmc" or isolate_requests or memory_probe or keep_artifacts:
            raise ServiceError("trtmc-server supports persistent text candidate profiling only")
        settings = {"bundle": str(environment.path("bundle_root") / model["candidate"]["bundle"]),
                    "model_name": model_name, "binary": str(environment["server_binary"]),
                    "runtime_root": str(environment["runtime_root"]),
                    "port": port or int(environment["ports"]["candidate"])}
        with text_serving(environment, settings, out, extra_env=extra_env) as running:
            yield running
        return
    if service != "perf-serving":
        raise ServiceError(f"unknown serving service: {service}")
    repo = environment.path("repo")
    port = port or int(environment["ports"]["candidate" if backend == "trtmc" else "reference"])
    out.mkdir(parents=True, exist_ok=True)
    command = [python or str(environment["serve_python"]), "-m", "trtmc_perf_serving", "serve",
               "--manifest-root", str(repo / "families"), "--profile", model["catalog_profile"],
               "--backend", backend, "--port", str(port), "--full-observations",
               "--records", str(out / "records.jsonl"), "--scratch", str(out / "scratch")]
    if operation := model.get("operation"):
        command += ["--operation", operation]
    for key, value in (model.get("catalog_request") or {}).items():
        command += ["--set", f"request.{key}={json.dumps(value)}"]
    reference = model["reference"]
    if reference.get("latent_adapter"):
        command += ["--latent-replay-adapter", str(repo / reference["latent_adapter"])]
    if model["candidate"].get("revision"):  # the pinned checkpoint (tokenizer, latent replay, reference)
        command += ["--revision", str(model["candidate"]["revision"])]
    if backend == "trtmc":
        command += ["--bundle", str(environment.path("bundle_root") / model["candidate"]["bundle"]),
                    "--runtime-root", str(environment["runtime_root"]), "--worker", str(environment["worker"])]
        if isolate_requests:
            command.append("--isolate-requests")
    else:
        command += ["--mode", mode, "--precision", precision or reference.get("precision", "fp32")]
        if reference.get("trust_remote_code"):
            command.append("--trust-remote-code")
        if deterministic:
            command.append("--deterministic")
        if reference.get("model_directory"):  # written into the reference environment by reference.prepare
            if not python:
                raise ServiceError("a reference model_directory needs the model's reference environment")
            command += ["--reference-model", str((Path(python).parent.parent / reference["model_directory"]).resolve())]
        elif reference.get("model"):
            command += ["--reference-model", reference["model"]]
        if reference.get("revision") and not reference.get("model_directory"):  # a local directory has none
            command += ["--reference-revision", str(reference["revision"])]
        if reference.get("options"):
            command += ["--reference-options", json.dumps(reference["options"])]
        if reference.get("adapter"):  # the family's own native pipeline
            command += ["--reference-adapter", str(repo / reference["adapter"])]
    if environment.media_root() is not None:  # requests name their media by digest
        command += ["--media-root", str(environment.media_root())]
    if keep_artifacts:  # checks that read output artifacts (audio, images) after the run
        command.append("--keep-artifacts")
    if memory_probe:  # peak GPU memory per call; only meaningful while this server is alone on the GPU
        command.append("--memory-probe")
    env = _serve_env(environment)
    if backend != "trtmc" and not reference.get("offline"):
        # References may fetch what their checkpoint does not carry (pipeline parts, remote code); one whose
        # gated repository refuses even the checks for optional files declares ``reference.offline``.
        env.pop("HF_HUB_OFFLINE", None)
    env.update(extra_env or {})
    marker = uuid.uuid4().hex
    env[SERVER_INSTANCE_ENV] = marker
    _write_regular_text(out / "command.json", json.dumps(command))
    if not _port_free(port):  # another server there would answer for this one
        raise ServiceError(f"port {port} is in use")
    log_handle: Any = None
    min_start = _boot_jiffies()
    process: Any = None
    proc_owner: list[Any] = []
    root_start: str | None = None
    url = f"http://127.0.0.1:{port}"
    force_stop = {"flag": False}
    fatal_error: BaseException | None = None
    teardown_state: dict[str, Any] = {
        "stopped": False, "log_closed": False, "mem_read": False,
        "stop_error": None, "interrupt": None, "sigint_deferred": False,
    }
    try:
        try:
            log_handle = _open_regular_file(out / "server.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, "w")
            spawn_params = inspect.signature(_spawn_supervised).parameters
            spawn_kw: dict[str, Any] = {"stdout": log_handle, "stderr": subprocess.STDOUT, "env": env, "cwd": repo}
            if "owner" in spawn_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in spawn_params.values()):
                spawn_kw["owner"] = proc_owner
            process = _spawn_supervised(command, **spawn_kw)
            root_start = getattr(process, "root_start", None) or _pid_starttime(process.pid)
            info = _wait_ready(process, url, out)
            if info.get("backend") != backend:
                raise ServiceError(f"port {port} answered as {info.get('backend')!r}, not this {backend} server")
            if backend == "trtmc":  # which TensorRT and CUDA libraries the loaded bundle actually runs on
                _write_regular_text(out / LOADED_LIBRARIES, json.dumps(loaded_libraries(process.pid), indent=2) + "\n")
            from . import diagnostics
            from .execution import service as execution_service

            identity = {**info, "side": "candidate" if backend == "trtmc" else "reference", "mode": mode,
                        "precision": model["candidate"]["precision"] if backend == "trtmc" else
                        info.get("precision", precision or reference.get("precision", "fp32")),
                        **({"compile_fallback": compile_fallback} if compile_fallback else {})}
            diagnostics.record_service(identity["side"], identity)
            with ExitStack() as service_stack:
                if _register_execution_service:
                    service_stack.enter_context(execution_service(identity))
                try:
                    yield {"url": url, "info": info, "records": out / "records.jsonl", "mode": mode,
                           "backend": backend, "pid": process.pid, "out": out, "instance": marker,
                           "_force_stop": lambda: force_stop.__setitem__("flag", True)}
                except BaseException as body_error:
                    if isinstance(body_error, (GpuStateError, cancel.Cancelled)):
                        fatal_error = body_error
                    if backend != "trtmc" and mode == "compile":
                        force_stop["flag"] = True
                    raise
            if backend != "trtmc" and mode == "compile" and (reason := _stopped_serving(url)):
                force_stop["flag"] = True
                raise ServiceError(f"the torch.compile reference stopped serving: {reason}")
        except BaseException as outer_error:
            if isinstance(outer_error, GpuStateError) or (isinstance(outer_error, cancel.Cancelled) and fatal_error is None):
                fatal_error = outer_error
            raise
        finally:
            _teardown_served_process(
                process=process, proc_owner=proc_owner, log_handle=log_handle,
                out=out, port=port, marker=marker, root_start=root_start,
                min_start=min_start, force_stop=force_stop, state=teardown_state,
            )
    finally:
        # Outer safety net: if a real SIGINT hit before _teardown_served_process installed its SIGINT
        # deferral handler, the signal has already been converted to KeyboardInterrupt and this outer
        # finally guarantees the supervised process and its subreaper are still stopped.
        if not teardown_state["stopped"] or (log_handle is not None and not teardown_state["log_closed"]):
            force_stop["flag"] = True
            _teardown_served_process(
                process=process, proc_owner=proc_owner, log_handle=log_handle,
                out=out, port=port, marker=marker, root_start=root_start,
                min_start=min_start, force_stop=force_stop, state=teardown_state,
            )
        stop_error = teardown_state["stop_error"]
        teardown_interrupt = teardown_state["interrupt"]
        teardown_sigint_deferred = teardown_state["sigint_deferred"]
        if isinstance(fatal_error, GpuStateError):
            raise fatal_error
        if isinstance(stop_error, GpuStateError):
            raise stop_error
        if fatal_error is not None:
            raise fatal_error
        if stop_error is not None:
            raise stop_error
        if teardown_interrupt is not None:
            raise teardown_interrupt
        if teardown_sigint_deferred:
            raise KeyboardInterrupt()


LOADED_LIBRARIES = "loaded-libraries.json"
MEMORY_NODES = "memory-nodes.json"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write diagnostic text via a unique regular temp file + os.replace() so a FIFO or symlink at ``path``
    never blocks teardown or masks fatal errors."""
    tmp: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        try:
            data = text.encode("utf-8")
            view = memoryview(data)
            written = 0
            while written < len(data):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("short write")
                written += n
        finally:
            os.close(fd)
        os.replace(tmp, path)
        tmp = None
    except Exception:  # noqa: BLE001 - diagnostic write failure must never block or mask fatal errors
        pass
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass


def memory_nodes(group: int) -> dict[str, dict[str, float]]:
    """Where a server's process group holds its memory, per NUMA node, and each node's free GiB, read before it
    stops: the resident GiB of its anonymous mappings (heap, stacks) and of its file mappings (a file mapping's
    copy-on-write pages count with it; numa_maps does not split a mapping's nodes by kind). Where GPU memory is a
    NUMA node of its own (GB300), CPU memory placed there is slower for the CPU: a diagnostic of timing
    differences between server instances."""
    held: dict[str, dict[str, float]] = {"anonymous_mappings_gib": {}, "file_mappings_gib": {}, "node_free_gib": {}}
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            if int(stat_path.read_text().rsplit(") ", 1)[1].split()[2]) != group:
                continue
            lines = (stat_path.parent / "numa_maps").read_text().splitlines()
        except (OSError, IndexError, ValueError):
            continue
        for line in lines:
            fields = line.split()
            page = next((int(field[18:]) * 1024 for field in fields if field.startswith("kernelpagesize_kB=")), 4096)
            kind = held["file_mappings_gib" if " file=" in line else "anonymous_mappings_gib"]
            for field in fields:
                node, _, pages = field.partition("=")
                if node[:1] == "N" and node[1:].isdigit() and pages.isdigit():
                    kind[node] = kind.get(node, 0.0) + int(pages) * page / 2**30
    for meminfo in sorted(Path("/sys/devices/system/node").glob("node[0-9]*/meminfo")):
        try:
            free = next(line.split()[3] for line in meminfo.read_text().splitlines() if "MemFree:" in line)
            held["node_free_gib"][f"N{meminfo.parent.name[4:]}"] = int(free) / 2**20
        except (OSError, StopIteration, IndexError, ValueError):
            continue
    return {kind: {node: round(value, 3) for node, value in nodes.items()} for kind, nodes in held.items()}
LIBRARY_NAMES = ("libnvinfer", "libnvonnxparser", "libcudart", "libcublas", "libcudnn")


def server_processes(group: int) -> set[int]:
    """Include native workers that created their own process group."""
    entries = {}
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat_path.read_text().rsplit(") ", 1)[1].split()
            entries[int(stat_path.parent.name)] = (int(fields[1]), int(fields[2]))
        except (OSError, IndexError, ValueError):
            continue
    found = {pid for pid, (_, pgrp) in entries.items() if pgrp == group} | {group}
    while True:
        children = {pid for pid, (parent, _) in entries.items() if parent in found}
        if children <= found:
            return found
        found.update(children)


def loaded_libraries(group: int, names: tuple[str, ...] = LIBRARY_NAMES) -> list[str]:
    """The TensorRT and CUDA shared libraries mapped by the processes of a server's process group (its worker
    loads TensorRT at run time, from wherever the library path resolves it)."""
    found: set[str] = set()
    processes = server_processes(group)
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            if int(stat_path.parent.name) not in processes:
                continue
            maps = (stat_path.parent / "maps").read_text()
        except (OSError, IndexError, ValueError):
            continue
        found.update(line.split()[-1] for line in maps.splitlines()
                     if "/" in line and any(name in line.rsplit("/", 1)[-1] for name in names))
    return sorted(found)


GPU_FIELDS = ("uuid", "name", "driver_version", "clocks.max.sm", "clocks.max.mem", "power.limit", "persistence_mode",
              "compute_mode")


def gpu_identity(environment: Environment) -> dict[str, Any]:
    """Where a result was measured: the host and the GPU (UUID, driver, clocks, power limit, persistence and
    compute mode); fields that cannot be read are absent. The libraries TRTMC ran on are ``loaded_libraries``."""
    identity: dict[str, Any] = {"hostname": socket.gethostname()}
    selector = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",")[0].strip()
    try:
        line = subprocess.run(["nvidia-smi", *(["-i", selector] if selector else []), f"--query-gpu={','.join(GPU_FIELDS)}",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60,
                              check=True).stdout.splitlines()[0]
        identity["gpu"] = dict(zip(GPU_FIELDS, (value.strip() for value in line.split(","))))
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return identity


def _port_free(port: int) -> bool:
    import socket as sockets

    try:
        with sockets.socket(sockets.AF_INET, sockets.SOCK_STREAM) as probe:
            probe.setsockopt(sockets.SOL_SOCKET, sockets.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False


def gpu_memory_mib() -> tuple[int, int] | None:
    """(used, total) MiB of the first visible GPU, or None without nvidia-smi."""
    try:
        line = cancel.output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             60).splitlines()[0]
        used, total = (int(value) for value in line.split(","))
        return used, total
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def replicas_that_fit(before: tuple[int, int] | None, after: tuple[int, int] | None, wanted: int,
                      reserve_mib: int = 0) -> int:
    """How many copies of a server fit: ``after`` (one copy loaded) - ``before`` is one copy's memory;
    each needs REPLICA_GROWTH times that at its peak, with REPLICA_HEADROOM_MIB and ``reserve_mib`` left free."""
    if wanted <= 1 or before is None or after is None:
        return 1
    one = max(after[0] - before[0], 1)
    room = after[1] - before[0] - REPLICA_HEADROOM_MIB - reserve_mib
    return max(1, min(wanted, int(room // (one * REPLICA_GROWTH))))


def copy_port(environment: Environment, backend: str, index: int) -> int:
    """Copy ``index`` of a backend's server: its configured port, then <port> + offset + index (disjoint)."""
    base = int(environment["ports"]["candidate" if backend == "trtmc" else "reference"])
    return base if index == 0 else base + REPLICA_PORT_OFFSETS[backend] + index


MPS_CONTROL = re.compile(r"Control (\d+)\] Starting control daemon")
MPS_SERVER = re.compile(r"Starting new server (\d+)")
MPS_START_S, MPS_QUIT_S, MPS_EXIT_S = 30, 120, 60  # the daemon's log line; its quit; its processes' exit


def _alive(pid: int) -> bool:
    """A process that still runs (a zombie has exited: only its parent has not collected it)."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


MPS_PROGRAMS = ("nvidia-cuda-mps-control", "nvidia-cuda-mps-server")


def _ours(pid: int, pipe: str) -> bool:
    """A process of this run's daemon: an MPS program whose environment names this run's private pipe directory
    (a logged pid that the system reused, or a log naming another process, is never signalled)."""
    try:
        program = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0", 1)[0].decode(errors="replace")
        environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return False
    return os.path.basename(program) in MPS_PROGRAMS and f"CUDA_MPS_PIPE_DIRECTORY={pipe}".encode() in environ


def _mps_pids(directory: Path) -> list[int]:
    """The daemon's control and server processes, as its log names them ([] before it logged)."""
    try:
        text = (directory / "log" / "control.log").read_text(errors="replace")
    except OSError:
        return []
    return [int(pid) for pattern in (MPS_CONTROL, MPS_SERVER) for pid in pattern.findall(text)]


def _mps_devices(env: Mapping[str, str]) -> str | None:
    """CUDA_VISIBLE_DEVICES as GPU UUIDs (MPS renumbers its clients' devices), None when unset. Raises
    ServiceError for ordinals that do not name one GPU unambiguously (several GPUs not in PCI bus order)."""
    entries = [entry.strip() for entry in (env.get("CUDA_VISIBLE_DEVICES") or "").split(",") if entry.strip()]
    if not entries or all(entry.startswith(("GPU-", "MIG-")) for entry in entries):
        return ",".join(entries) or None
    try:
        lines = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                               text=True, timeout=60, check=True).stdout.splitlines()
    except (OSError, subprocess.SubprocessError) as error:
        raise ServiceError(f"GPU UUIDs unavailable: {error}") from error
    uuids = dict(tuple(part.strip() for part in line.split(",", 1)) for line in lines if "," in line)
    if len(uuids) > 1 and env.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ServiceError("CUDA ordinals in CUDA_VISIBLE_DEVICES are ambiguous without CUDA_DEVICE_ORDER=PCI_BUS_ID")
    try:
        return ",".join(entry if entry.startswith(("GPU-", "MIG-")) else uuids[entry] for entry in entries)
    except KeyError as error:
        raise ServiceError(f"no GPU {error} for CUDA_VISIBLE_DEVICES") from error


def _mps_stop(env: Mapping[str, str], directory: Path) -> None:
    """Quit the daemon and make sure its processes exited (signalled if they outlive the quit; only processes that
    ``_ours`` confirms); raises GpuStateError when one still runs, so nothing follows on this GPU. Nothing to do
    when no daemon logged."""
    pids = _mps_pids(directory)
    if not pids:
        return
    pipe = str(env["CUDA_MPS_PIPE_DIRECTORY"])
    running = lambda candidates: [pid for pid in candidates if _alive(pid) and _ours(pid, pipe)]  # noqa: E731
    try:
        completed = subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=dict(env),
                                   capture_output=True, timeout=MPS_QUIT_S)
        note = f"quit exited {completed.returncode}"
    except (OSError, subprocess.SubprocessError) as error:
        note = f"quit failed: {type(error).__name__}"
    for sig, wait_s in ((None, MPS_EXIT_S), (signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        living = running(pids)
        for pid in living if sig else []:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.time() + wait_s
        while living and time.time() < deadline:
            time.sleep(1)
            living = running(living)
        if not living:
            return
    raise GpuStateError(f"MPS processes {living} still run after the daemon's quit ({note})")


@contextmanager
def mps(environment: Environment, directory: Path) -> Iterator[dict[str, str]]:
    """With ``acc_mps`` (environment), a CUDA MPS daemon of its own (private pipe directory): the processes given
    the yielded variables share the GPU's SMs concurrently instead of time-slicing it; others are unaffected.
    The daemon and its clients name the GPU by UUID. Yields {} without it or when the daemon does not start (the
    copies then time-slice, still correct); a daemon that started is stopped and its exit verified either way."""
    if not environment.values.get("acc_mps"):
        yield {}
        return
    # A directory of this attempt's own (a retry gets the next one): its log names only this daemon's processes.
    directory = next(path for path in (directory, *(directory.with_name(f"{directory.name}-{n}") for n in range(2, 100)))
                     if not path.exists())
    variables = {"CUDA_MPS_PIPE_DIRECTORY": str(directory / "pipe"), "CUDA_MPS_LOG_DIRECTORY": str(directory / "log")}
    for path in variables.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    env = {**_serve_env(environment), **variables}
    try:
        devices = _mps_devices(env)
        if devices:
            env["CUDA_VISIBLE_DEVICES"] = variables["CUDA_VISIBLE_DEVICES"] = devices
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, check=True, capture_output=True, timeout=60)
        deadline = time.time() + MPS_START_S
        while not _mps_pids(directory) and time.time() < deadline:
            time.sleep(0.5)
        if not _mps_pids(directory):
            raise ServiceError("the MPS daemon did not log its start")
    except (OSError, subprocess.SubprocessError, ServiceError) as error:
        (directory / "mps-unavailable.txt").write_text(f"{type(error).__name__}: {error}\n")
        _mps_stop(env, directory)
        yield {}
        return
    try:
        yield variables
    finally:  # after the clients stopped (the caller's servers exit first)
        _mps_stop(env, directory)


def _cm_is_active(cm: Any) -> bool:
    gen = getattr(cm, "gen", None)
    return bool(gen is not None and getattr(gen, "gi_suspended", False))


@contextmanager
def serving_replicas(environment: Environment, model: dict[str, Any], backend: str, out: Path, *, count: int,
                     mps_env: Mapping[str, str] | None = None, reserve_mib: int = 0,
                     **options: Any) -> Iterator[dict[str, Any]]:
    """Up to ``count`` copies of one server on the GPU, as many as its free memory holds (the first copy
    measures what one needs; the others then start together); yields the first copy's service with ``urls`` of
    all and ``replicas``. Each copy still serves one request at a time; clients spread their requests over
    ``urls`` and ``footprint_mib`` (one copy's memory, when measured). ``mps_env``: an MPS daemon's variables the
    caller already runs (both sides' copies at once), instead of a daemon of their own; ``reserve_mib``: memory
    held back for the other side's growth while it runs."""
    count = min(count, MAX_COPIES)
    before = gpu_memory_mib()  # one copy's footprint, also when it is the only one (the other side reserves for it)
    entered: list[Any] = []
    pending_enter: list[Any] = []
    body_error: BaseException | None = None
    try:
        if mps_env is not None:
            shared = dict(mps_env)
        else:
            if count > 1:
                mps_cm = mps(environment, out.parent / f"{out.name}-mps")
                pending_enter.append(mps_cm)
                shared = mps_cm.__enter__()
                entered.append(mps_cm)
                pending_enter.remove(mps_cm)
            else:
                shared = {}
        first_cm = serving(environment, model, backend, out, extra_env=shared, **options)
        pending_enter.append(first_cm)
        first = first_cm.__enter__()
        entered.append(first_cm)
        pending_enter.remove(first_cm)
        urls = [first["url"]]
        records_paths = [first["records"]] if first.get("records") is not None else []
        pids = [first["pid"]] if first.get("pid") is not None else []
        force_stops = [first["_force_stop"]] if callable(first.get("_force_stop")) else []
        # The other copies start together (sized above for their peak); each one that starts serves.
        after = gpu_memory_mib() if before else None
        copies = [serving(environment, model, backend, out.parent / f"{out.name}-replica{index}",
                          port=copy_port(environment, backend, index), extra_env=shared,
                          _register_execution_service=False, **options)
                  for index in range(1, replicas_that_fit(before, after, count, reserve_mib))]
        if copies:
            def _prefer_error(current: BaseException | None, candidate: BaseException | None) -> BaseException | None:
                if candidate is None:
                    return current
                if current is None:
                    return candidate
                def _rank(err: BaseException) -> int:
                    if isinstance(err, GpuStateError):
                        return 3
                    if isinstance(err, cancel.Cancelled):
                        return 2
                    if not isinstance(err, Exception):
                        return 1
                    return 0
                return candidate if _rank(candidate) > _rank(current) else current

            failure: BaseException | None = None
            state_lock = threading.Lock()
            live_entered: list[tuple[Any, dict[str, Any]]] = []
            task_errors: list[BaseException] = []

            stop_launching = threading.Event()
            running_workers = [0]
            state_cv = threading.Condition(state_lock)

            def _start_copy(cm: Any) -> dict[str, Any] | None:
                with state_cv:
                    if stop_launching.is_set():
                        return None
                    running_workers[0] += 1
                    pending_enter.append(cm)
                try:
                    if stop_launching.is_set():
                        return None
                    try:
                        svc = cm.__enter__()
                    except BaseException as err:
                        with state_cv:
                            task_errors.append(err)
                        raise
                    with state_cv:
                        live_entered.append((cm, svc))
                        if cm in pending_enter:
                            pending_enter.remove(cm)
                    return svc
                finally:
                    with state_cv:
                        if cm in pending_enter and not _cm_is_active(cm):
                            pending_enter.remove(cm)
                        running_workers[0] -= 1
                        state_cv.notify_all()

            cancelled_here = False
            submitted: list[tuple[Any, Any]] = []
            pool = ThreadPoolExecutor(max_workers=len(copies))
            try:
                try:
                    with pool:
                        for copy in copies:
                            try:
                                submitted.append((copy, pool.submit(_start_copy, copy)))
                            except BaseException as submit_error:  # noqa: BLE001 - drain already-submitted/enqueued tasks
                                failure = _prefer_error(failure, submit_error)
                                stop_launching.set()
                                if not isinstance(submit_error, Exception) and not cancel.EVENT.is_set():
                                    cancel.EVENT.set()
                                    cancelled_here = True
                                break
                        futures = [fut for _, fut in submitted]
                        while futures:  # every submitted start finishes before any outcome is read
                            try:
                                wait(futures)
                                break
                            except BaseException as error:  # noqa: BLE001 - interrupted while waiting: drain submitted starts
                                failure = _prefer_error(failure, error)
                                if not cancel.EVENT.is_set():  # the starts still under way give up instead of finishing
                                    cancel.EVENT.set()
                                    cancelled_here = True
                except BaseException as pool_error:  # noqa: BLE001 - capture pool.__exit__ interrupt and still drain
                    failure = _prefer_error(failure, pool_error)
                    with state_cv:
                        active = running_workers[0] > 0
                    if active and not isinstance(pool_error, Exception) and not cancel.EVENT.is_set():
                        cancel.EVENT.set()
                        cancelled_here = True
            finally:
                # Signal any queued work not to enter and keep draining across repeated interrupts until
                # every worker thread and active start has exited, before registering/tearing down copies.
                stop_launching.set()
                while True:
                    try:
                        pool.shutdown(wait=True, cancel_futures=True)
                        with state_cv:
                            while running_workers[0] > 0:
                                state_cv.wait(timeout=0.05)
                        break
                    except BaseException as drain_error:  # noqa: BLE001 - never abandon live worker threads on SIGINT
                        failure = _prefer_error(failure, drain_error)
                        if not cancel.EVENT.is_set():
                            cancel.EVENT.set()
                            cancelled_here = True
                with state_lock:
                    for cm, started_service in live_entered:
                        if cm not in entered:
                            entered.append(cm)
                        urls.append(started_service["url"])
                        if started_service.get("records") is not None:
                            records_paths.append(started_service["records"])
                        if started_service.get("pid") is not None:
                            pids.append(started_service["pid"])
                        if callable(started_service.get("_force_stop")):
                            force_stops.append(started_service["_force_stop"])
                    for err in task_errors:
                        if not isinstance(err, ServiceError):
                            failure = _prefer_error(failure, err)
            for _, future in submitted:
                if future.cancelled():
                    continue
                try:
                    error = future.exception()
                except BaseException as err:
                    error = err
                if error is not None and not isinstance(error, ServiceError):
                    failure = _prefer_error(failure, error)
            if cancelled_here and isinstance(failure, Exception):  # an interrupt/fatal keeps it set
                cancel.EVENT.clear()
            if failure is not None:
                raise failure
        def _force_stop_all() -> None:
            for trigger in force_stops:
                trigger()

        yield {**first, "urls": urls, "replicas": len(urls), "mps": bool(shared),
               "records_paths": records_paths, "pids": pids,
               **({"_force_stop": _force_stop_all} if force_stops else {}),
               "footprint_mib": max(after[0] - before[0], 0) if before and after else None}
    except BaseException as err:
        body_error = err
        raise
    finally:
        prev_sigint = None
        sigint_deferred = False
        if threading.current_thread() is threading.main_thread():
            def _defer_sigint(_signum: int, _frame: Any) -> None:
                nonlocal sigint_deferred
                sigint_deferred = True

            try:
                prev_sigint = signal.signal(signal.SIGINT, _defer_sigint)
            except (ValueError, OSError):
                prev_sigint = None
        exc_info = (type(body_error), body_error, body_error.__traceback__) if body_error is not None else (None, None, None)
        teardown_fatal: BaseException | None = body_error if isinstance(body_error, GpuStateError) else None
        teardown_base: BaseException | None = body_error if (body_error is not None and not isinstance(body_error, Exception)) else None
        teardown_cancel: BaseException | None = body_error if isinstance(body_error, cancel.Cancelled) else None
        teardown_other: BaseException | None = None
        try:
            for cm in pending_enter:
                if cm not in entered and _cm_is_active(cm):
                    entered.append(cm)
            for cm in reversed(entered):
                while True:
                    try:
                        cm.__exit__(*exc_info)
                        break
                    except BaseException as exit_err:  # noqa: BLE001 - stop every replica and preserve fatal priority
                        if isinstance(exit_err, GpuStateError):
                            teardown_fatal = teardown_fatal or exit_err
                        elif not isinstance(exit_err, Exception):
                            teardown_base = teardown_base or exit_err
                        elif isinstance(exit_err, cancel.Cancelled):
                            teardown_cancel = teardown_cancel or exit_err
                        elif teardown_other is None and exit_err is not body_error:
                            teardown_other = exit_err
                        if not _cm_is_active(cm):
                            break
        finally:
            if prev_sigint is not None:
                try:
                    signal.signal(signal.SIGINT, prev_sigint)
                except (ValueError, OSError):
                    pass
        if sigint_deferred and teardown_base is None:
            teardown_base = KeyboardInterrupt()
        if teardown_fatal is not None and teardown_fatal is not body_error:
            raise teardown_fatal
        if teardown_fatal is None and teardown_base is not None and teardown_base is not body_error:
            raise teardown_base
        if teardown_fatal is None and teardown_base is None and teardown_cancel is not None and teardown_cancel is not body_error:
            raise teardown_cancel
        if teardown_fatal is None and teardown_base is None and teardown_cancel is None and body_error is None and teardown_other is not None:
            raise teardown_other


def _response_socket(conn: Any, resp: Any) -> Any:
    """Return the active socket for an HTTPResponse even after ``Connection: close`` detaches ``conn.sock``."""
    raw = getattr(getattr(resp, "fp", None), "raw", None)
    sock = getattr(raw, "_sock", None)
    if sock is not None:
        return sock
    return getattr(conn, "sock", None)


def _close_socket(sock: Any) -> None:
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def _read_503_diagnostic_body(conn: Any, resp: Any, *, body_deadline: float, sock_holder: list[Any]) -> bytes:
    """Read an optional HTTP 503 diagnostic body under a strict wall-clock deadline without invoking
    ``http.client``'s chunked reader loop and without ever letting body read errors discard status 503."""
    chunks: list[bytes] = []
    total = 0
    active_sock = _response_socket(conn, resp)
    if active_sock is not None and active_sock not in sock_holder:
        sock_holder.append(active_sock)
    rem = body_deadline - time.monotonic()
    if rem <= 0:
        return b""
    timer: threading.Timer | None = None
    if active_sock is not None:
        timer = threading.Timer(max(0.005, rem), _close_socket, args=(active_sock,))
        timer.daemon = True
        timer.start()
    try:
        fp = getattr(resp, "fp", None)
        while total < 4096:
            if cancel.EVENT.is_set():
                break
            rem = body_deadline - time.monotonic()
            if rem <= 0:
                break
            if active_sock is not None:
                try:
                    active_sock.settimeout(rem)
                except OSError:
                    break
            if fp is not None and hasattr(fp, "read1"):
                try:
                    chunk = fp.read1(min(4096 - total, 4096))
                except (TimeoutError, socket.timeout, OSError, ValueError):
                    break
            elif active_sock is not None:
                try:
                    ready, _, _ = select.select([active_sock], [], [], min(0.01, rem))
                except (OSError, ValueError):
                    break
                if not ready:
                    continue
                rem = body_deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    active_sock.settimeout(rem)
                    chunk = active_sock.recv(min(4096 - total, 4096))
                except (TimeoutError, socket.timeout, OSError):
                    break
            else:
                break
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    except Exception:  # noqa: BLE001 - diagnostic read failure never overwrites latched 503
        pass
    finally:
        if timer is not None:
            timer.cancel()
    raw = b"".join(chunks)
    # Best-effort strip of HTTP chunk framing if the server sent Transfer-Encoding: chunked.
    if getattr(resp, "chunked", False) and b"{" in raw:
        start = raw.find(b"{")
        end = raw.rfind(b"}")
        if end >= start:
            return raw[start:end + 1]
    return raw


def _probe_health_ready(url: str, timeout_s: float) -> tuple[int, bytes]:
    """Fetch ``GET /health/ready`` under a strict wall-clock deadline; HTTP 503 latches immutably on
    response headers and bounds optional diagnostic body reads to 50 ms on the raw response socket."""
    import http.client
    import urllib.parse

    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    path = f"{base_path}/health/ready"
    deadline = time.monotonic() + max(0.01, float(timeout_s))
    conn_holder: list[http.client.HTTPConnection] = []
    sock_holder: list[Any] = []
    latched: dict[str, Any] = {"status": None, "body": b""}

    def fetch() -> tuple[int, bytes]:
        cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError(f"health check timed out after {timeout_s:g}s")
        conn = cls(host, port, timeout=left)
        conn_holder.append(conn)
        try:
            conn.request("GET", path, headers={"Connection": "close"})
            if conn.sock is not None:
                sock_holder.append(conn.sock)
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"health check timed out after {timeout_s:g}s")
            if conn.sock is not None:
                conn.sock.settimeout(left)
            resp = conn.getresponse()
            status = resp.status
            latched["status"] = status
            resp_sock = _response_socket(conn, resp)
            if resp_sock is not None and resp_sock not in sock_holder:
                sock_holder.append(resp_sock)
            if status == 503:
                body_deadline = min(deadline, time.monotonic() + 0.05)
                body = _read_503_diagnostic_body(conn, resp, body_deadline=body_deadline, sock_holder=sock_holder)
                latched["body"] = body
                _close_socket(resp_sock)
                return 503, body
            small_buf = bytearray()
            stream_first: bytes | None = None
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"health check timed out after {timeout_s:g}s")
                active_sock = _response_socket(conn, resp)
                if active_sock is not None:
                    active_sock.settimeout(rem)
                chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                if not chunk:
                    if getattr(resp, "length", None) and resp.length > 0:
                        raise http.client.IncompleteRead(bytes(small_buf[:256]), resp.length)
                    break
                if len(small_buf) + len(chunk) <= 65536:
                    small_buf.extend(chunk)
                else:
                    stream_first = chunk
                    break
            if stream_first is not None:
                from . import aiperf_runner

                def _health_chunks() -> Iterator[tuple[bytes | None, bool]]:
                    if small_buf:
                        yield bytes(small_buf), False
                    yield stream_first, False
                    while True:
                        rem_s = deadline - time.monotonic()
                        if rem_s <= 0:
                            yield None, True
                            return
                        s_now = _response_socket(conn, resp)
                        if s_now is not None:
                            s_now.settimeout(rem_s)
                        nxt = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                        if not nxt:
                            if getattr(resp, "length", None) and resp.length > 0:
                                raise http.client.IncompleteRead(bytes(small_buf[:256]), resp.length)
                            break
                        yield nxt, False

                extracted, overflowed, timed_out = aiperf_runner._stream_extract_object_from_chunks(
                    _health_chunks(),
                    frozenset({"status", "operation", "in_flight", "oldest_in_flight_s", "reason"}),
                    deadline=deadline,
                )
                if timed_out:
                    raise TimeoutError(f"health check timed out after {timeout_s:g}s")
                if extracted is None or overflowed:
                    raise ValueError(
                        f"unverifiable oversized health response (overflowed={sorted(overflowed)})"
                    )
                return status, json.dumps(extracted).encode("utf-8")
            return status, bytes(small_buf)
        finally:
            try:
                conn.close()
            except OSError:
                pass

    try:
        return cancel.wait_for(fetch, timeout_s=max(0.01, deadline - time.monotonic()))
    except cancel.Cancelled:
        raise
    except Exception:
        if latched["status"] == 503:
            cancel.check()
            return 503, latched["body"]
        raise
    finally:
        for sock in sock_holder:
            _close_socket(sock)
        for conn in conn_holder:
            _close_socket(getattr(conn, "sock", None))
            try:
                conn.close()
            except OSError:
                pass


def _stopped_serving(url: str) -> str | None:
    """Why a running server answers ``/health/ready`` unavailable (its backend stopped serving), or None."""
    try:
        status, raw = _probe_health_ready(url, timeout_s=5.0)
    except Exception as error:  # noqa: BLE001 - no longer answering at all
        return f"{type(error).__name__}: {error}"
    if status != 503:
        return None
    try:
        return str(json.loads(raw.decode("utf-8", errors="replace") or "{}").get("reason") or "unavailable")
    except ValueError:
        return "unavailable"


def _wait_ready(process: subprocess.Popen, url: str, out: Path, timeout_s: float = 1800) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        cancel.check()
        if process.poll() is not None:
            raise ServiceError(f"server exited {process.returncode}: {_read_regular_text_tail(out / 'server.log', 600)}")
        try:
            urllib.request.urlopen(f"{url}/health/ready", timeout=2)
            return json.loads(urllib.request.urlopen(f"{url}/v1/serving/info", timeout=5).read())
        except OSError:
            time.sleep(2)
    raise ServiceError("server did not become ready")


STOP_S, CANCELLED_STOP_S, FORCE_STOP_S, PORT_FREE_WAIT_S = 120, 10, 5, 5
SERVER_INSTANCE_ENV = "TRTMC_SERVER_INSTANCE"


def _boot_jiffies() -> int | None:
    """Monotonic kernel boot clock in ticks matching ``/proc/<pid>/stat`` field 22 (with small safety slack)."""
    try:
        uptime_s = float(Path("/proc/uptime").read_text().split()[0])
        clk = os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None
    return max(0, int(uptime_s * clk) - 20)


def _pid_starttime_checked(pid: int) -> tuple[str | None, bool]:
    """Return ``(starttime_or_None, verified)`` for ``pid``.
    ``verified`` is True when the PID was read or positively absent (ENOENT/ESRCH/zombie),
    and False when a non-absence ``OSError`` (such as EIO/EMFILE/EACCES) prevented inspection."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            raw = handle.read()
        fields = raw.rsplit(b") ", 1)[1].split()
    except OSError as err:
        if err.errno in (errno.ENOENT, errno.ESRCH):
            return None, True
        return None, False
    except IndexError:
        return None, False
    if not fields or fields[0] == b"Z" or len(fields) <= 19:
        return None, True
    return fields[19].decode("ascii", errors="ignore"), True


def _pid_starttime(pid: int) -> str | None:
    """Start-time token of a live, non-zombie process, or None."""
    start, _ = _pid_starttime_checked(pid)
    return start


def _descendants_fast_checked(roots: Sequence[int], *,
                              known_starts: Mapping[int, str] | None = None) -> tuple[dict[int, str], bool]:
    """Walk ``/proc/<pid>/task/*/children`` and return ``(found, verified)``.
    ``verified`` is False if any non-ENOENT/ESRCH ``OSError`` (such as ``EIO`` or ``EMFILE``)
    prevented reading task children or child stat files."""
    me = os.getpid()
    found: dict[int, str] = {}
    queue: list[int] = []
    verified = True
    for pid in roots:
        if pid <= 0 or pid == me or pid in found:
            continue
        start, ok = _pid_starttime_checked(pid)
        if not ok:
            verified = False
            continue
        if start is None:
            continue
        if known_starts and pid in known_starts and known_starts[pid] != start:
            continue
        found[pid] = start
        queue.append(pid)
    while queue:
        parent = queue.pop()
        try:
            task_entries = os.scandir(f"/proc/{parent}/task")
        except OSError as err:
            if err.errno not in (errno.ENOENT, errno.ESRCH):
                verified = False
            continue
        try:
            with task_entries:
                for task in task_entries:
                    try:
                        with open(f"{task.path}/children", "rb") as handle:
                            child_bytes = handle.read()
                    except OSError as err:
                        if err.errno not in (errno.ENOENT, errno.ESRCH):
                            verified = False
                        continue
                    for tok in child_bytes.split():
                        try:
                            child = int(tok)
                        except ValueError:
                            continue
                        if child == me or child in found:
                            continue
                        start, ok = _pid_starttime_checked(child)
                        if not ok:
                            verified = False
                            continue
                        if start is None:
                            continue
                        if known_starts and child in known_starts and known_starts[child] != start:
                            continue
                        found[child] = start
                        queue.append(child)
        except OSError as err:
            if err.errno not in (errno.ENOENT, errno.ESRCH):
                verified = False
    return found, verified


def _descendants_fast(roots: Sequence[int], *, known_starts: Mapping[int, str] | None = None) -> dict[int, str]:
    found, _ = _descendants_fast_checked(roots, known_starts=known_starts)
    return found


def _has_env_marker(pid: int, token: bytes) -> bool:
    try:
        with open(f"/proc/{pid}/environ", "rb") as handle:
            return token in handle.read().split(b"\0")
    except OSError:
        return False


def _read_env_marker(pid: int) -> str | None:
    prefix = f"{SERVER_INSTANCE_ENV}=".encode()
    try:
        with open(f"/proc/{pid}/environ", "rb") as handle:
            for entry in handle.read().split(b"\0"):
                if entry.startswith(prefix):
                    value = entry[len(prefix):].decode("utf-8", errors="ignore")
                    return value or None
    except OSError:
        pass
    return None


def _process_tree_checked(group: int, *, marker: str | None = None, root_start: str | None = None,
                          known_starts: Mapping[int, str] | None = None,
                          min_start: int | None = None,
                          reaper_pid: int | None = None,
                          process: Any = None) -> tuple[dict[int, str], bool, str | None]:
    """Snapshot ``{pid: starttime}`` for the process group, recursive descendants (including orphans
    reparented to ``reaper_pid``), and detached marker-carrying workers.

    Returns ``(tree, verified, error)``. Never lets ``OSError`` (for example ``EMFILE`` on
    ``os.scandir('/proc')``) escape unhandled: falls back to the subreaper helper's clean FD table when
    available, and sets ``verified=False`` whenever cleanup cannot be positively confirmed."""
    entries: dict[int, tuple[int, int, str]] = {}
    scan_error: str | None = None
    unreadable_stats: dict[int, tuple[str, int | None]] = {}
    me = os.getpid()
    me_str = str(me)
    my_uid = os.getuid()
    try:
        with os.scandir("/proc") as proc_entries:
            for entry in proc_entries:
                name = entry.name
                if not name.isdigit() or name == me_str:
                    continue
                pid_val = int(name)
                try:
                    with open(f"/proc/{name}/stat", "rb") as handle:
                        fields = handle.read().rsplit(b") ", 1)[1].split()
                    if not fields or fields[0] == b"Z" or len(fields) <= 19:
                        continue
                    entries[pid_val] = (int(fields[1]), int(fields[2]), fields[19].decode("ascii", errors="ignore"))
                except OSError as err:
                    if err.errno not in (errno.ENOENT, errno.ESRCH):
                        entry_uid: int | None = None
                        try:
                            entry_uid = entry.stat().st_uid
                        except OSError:
                            entry_uid = None
                        unreadable_stats[pid_val] = (f"{type(err).__name__}: {err}", entry_uid)
                    continue
                except (IndexError, ValueError):
                    continue
    except OSError as error:
        scan_error = f"{type(error).__name__}: {error}"
        sub_fn = getattr(process, "subreaper_descendants", None)
        if callable(sub_fn):
            sub_desc = sub_fn()
            if sub_desc is not None:
                filtered = {
                    pid: start for pid, start in sub_desc.items()
                    if not (known_starts and pid in known_starts and known_starts[pid] != start)
                }
                return filtered, False, scan_error
        fallback: dict[int, str] = {}
        if known_starts:
            fallback = {pid: start for pid, start in known_starts.items() if _pid_starttime(pid) == start}
        return fallback, False, scan_error

    found: set[int] = set()
    root_alive = root_start is not None and group in entries and entries[group][2] == root_start
    if root_alive:
        found.add(group)
        for pid, (_, pgrp, start) in entries.items():
            if pid == me or pid == reaper_pid:
                continue
            if pgrp == group:
                if known_starts and pid in known_starts and known_starts[pid] != start:
                    continue
                found.add(pid)
    if known_starts:
        for pid, expected in known_starts.items():
            if pid != me and pid != reaper_pid and pid in entries and entries[pid][2] == expected:
                found.add(pid)
    if reaper_pid is not None and reaper_pid in entries:
        found.add(reaper_pid)
    if marker:
        effective_min = min_start
        if effective_min is None and root_start is not None and root_start.isdigit():
            effective_min = max(0, int(root_start) - 2)
        token = f"{SERVER_INSTANCE_ENV}={marker}".encode()
        for pid, (_, _, start) in entries.items():
            if pid == me or pid == reaper_pid or pid in found:
                continue
            if known_starts and pid in known_starts and known_starts[pid] != start:
                continue
            if effective_min is not None and start.isdigit() and int(start) < effective_min:
                continue
            if _has_env_marker(pid, token):
                found.add(pid)
    while True:
        children = {
            pid for pid, (parent, _, start) in entries.items()
            if pid != me and pid != reaper_pid and parent in found
            and not (known_starts and pid in known_starts and known_starts[pid] != start)
        }
        if children <= found:
            break
        found.update(children)
    if reaper_pid is not None:
        found.discard(reaper_pid)
    result = {pid: entries[pid][2] for pid in found if pid in entries}
    # Always verify subreaper liveness and merge its authoritative descendant view when supervised.
    sub_desc: dict[int, str] | None = None
    subreaper_authoritative = False
    sub_fn = getattr(process, "subreaper_descendants", None)
    if callable(sub_fn) and reaper_pid is not None and not getattr(process, "_closed", False):
        sub_desc = sub_fn()
        if sub_desc is None:
            return result, False, "subreaper exited or stopped responding; descendant ownership proof lost"
        subreaper_authoritative = True
        for pid, start in sub_desc.items():
            if pid != me and pid != reaper_pid and not (known_starts and pid in known_starts and known_starts[pid] != start):
                result.setdefault(pid, start)
    if unreadable_stats:
        owned_pids: set[int] = {group}
        if reaper_pid is not None:
            owned_pids.add(reaper_pid)
        if known_starts:
            owned_pids.update(known_starts.keys())
        if sub_desc:
            owned_pids.update(sub_desc.keys())
        owned_pids.update(result.keys())
        # Distinguish unrelated host process visibility restrictions (different UID or outside authoritative
        # subreaper's confirmed descendant set) from genuine failures to verify owned processes.
        child_exited = process is not None and hasattr(process, "poll") and process.poll() is not None
        for pid_val, (err_msg, entry_uid) in unreadable_stats.items():
            if pid_val in owned_pids:
                return result, False, err_msg
            if entry_uid is not None and entry_uid != my_uid:
                continue
            if subreaper_authoritative and child_exited and not sub_desc:
                continue
            return result, False, err_msg
    return result, True, None


def _process_tree(group: int, *, marker: str | None = None, root_start: str | None = None,
                  known_starts: Mapping[int, str] | None = None,
                  min_start: int | None = None,
                  reaper_pid: int | None = None,
                  process: Any = None) -> dict[int, str]:
    tree, _, _ = _process_tree_checked(group, marker=marker, root_start=root_start,
                                       known_starts=known_starts, min_start=min_start,
                                       reaper_pid=reaper_pid, process=process)
    return tree


def _merge_tree(tracked: dict[int, str], fresh: Mapping[int, str]) -> None:
    """Add newly discovered descendants without ever overwriting an existing PID's starttime (PID reuse guard)."""
    for pid, start in fresh.items():
        if pid not in tracked:
            tracked[pid] = start


def _signal_tree(group: int, tree: Mapping[int, str], sig: int, *, root_start: str | None = None,
                 process: subprocess.Popen | None = None) -> tuple[bool, bool]:
    """Send ``sig`` to the verified process group and tracked PIDs.
    Returns ``(attempted, any_succeeded)`` so callers can bound retries when every target returns EPERM."""
    attempted = False
    succeeded = False
    unreaped_root = process is not None and process.pid == group and process.poll() is None
    if (root_start is not None and _pid_starttime(group) == root_start) or unreaped_root:
        attempted = True
        try:
            os.killpg(group, sig)
            succeeded = True
        except (ProcessLookupError, PermissionError, OSError):
            pass
    for pid, start in tree.items():
        pid_start = _pid_starttime(pid)
        if pid_start is not None:
            if pid_start != start:
                continue
        elif not (unreaped_root and process is not None and pid == process.pid):
            continue
        attempted = True
        try:
            os.kill(pid, sig)
            succeeded = True
        except (ProcessLookupError, PermissionError, OSError):
            pass
    if unreaped_root and process is not None:
        attempted = True
        try:
            os.kill(process.pid, sig)
            succeeded = True
        except (ProcessLookupError, PermissionError, OSError):
            pass
    return attempted, succeeded


def _wait_tree_exit(tree: Mapping[int, str], timeout_s: float) -> list[int]:
    deadline = time.monotonic() + timeout_s
    while True:
        living = [pid for pid, start in tree.items() if _pid_starttime(pid) == start]
        if not living or time.monotonic() >= deadline:
            return living
        time.sleep(min(0.05, max(0.005, deadline - time.monotonic())))


def _bounded_wait(process: subprocess.Popen, timeout_s: float) -> bool:
    try:
        process.wait(timeout=max(0.0, float(timeout_s)))
        return True
    except subprocess.TimeoutExpired:
        return False


def _stop(process: subprocess.Popen, *, force: bool = False, port: int | None = None,
          marker: str | None = None, root_start: str | None = None,
          min_start: int | None = None) -> None:
    reaper_pid = getattr(process, "reaper_pid", None)
    deferred_interrupt: BaseException | None = None
    in_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigint = None
    sigint_deferred = False
    if in_main_thread:
        try:
            prev_sigint = signal.getsignal(signal.SIGINT)

            def _defer_sigint(_signum: int, _frame: Any) -> None:
                nonlocal sigint_deferred
                sigint_deferred = True

            signal.signal(signal.SIGINT, _defer_sigint)
        except (ValueError, OSError):
            prev_sigint = None

    def _run_cleanup(*, force_kill: bool) -> None:
        nonlocal root_start, marker
        if root_start is None:
            root_start = getattr(process, "root_start", None)
        if root_start is None:
            if marker is not None:
                token = f"{SERVER_INSTANCE_ENV}={marker}".encode()
                if _has_env_marker(process.pid, token):
                    root_start = _pid_starttime(process.pid)
            if root_start is None and process.poll() is None:
                # An unreaped child PID cannot be reused by the kernel until wait() completes.
                root_start = _pid_starttime(process.pid)
        if marker is None and root_start is not None and _pid_starttime(process.pid) == root_start:
            marker = _read_env_marker(process.pid)
        tree, scan_ok, scan_err = _process_tree_checked(
            process.pid, marker=marker, root_start=root_start, min_start=min_start,
            reaper_pid=reaper_pid, process=process,
        )
        if root_start is not None and process.pid not in tree and _pid_starttime(process.pid) == root_start:
            tree[process.pid] = root_start

        def _scan() -> tuple[dict[int, str], bool, str | None]:
            nonlocal scan_ok, scan_err
            fresh, ok, err = _process_tree_checked(
                process.pid, marker=marker, root_start=root_start, known_starts=tree,
                min_start=min_start, reaper_pid=reaper_pid, process=process,
            )
            _merge_tree(tree, fresh)
            scan_ok = ok
            scan_err = err
            return fresh, ok, err

        def _living_pids(fresh_scan: Mapping[int, str] | None = None) -> dict[int, str]:
            nonlocal scan_ok, scan_err
            living: dict[int, str] = {}
            for pid, start in tree.items():
                pst, pok = _pid_starttime_checked(pid)
                if not pok:
                    scan_ok = False
                    scan_err = scan_err or f"/proc/{pid}/stat unreadable"
                    living[pid] = start
                elif pst == start:
                    living[pid] = start
            if fresh_scan:
                for pid, start in fresh_scan.items():
                    if pid in tree and tree[pid] == start:
                        living.setdefault(pid, start)
            return living

        def _signal_with_fallback(targets: Mapping[int, str], sig: int) -> tuple[bool, bool]:
            attempted, succeeded = _signal_tree(process.pid, targets, sig, root_start=root_start, process=process)
            if scan_err is not None and os.kill is _REAL_OS_KILL and os.killpg is _REAL_OS_KILLPG:
                sub_kill = getattr(process, "subreaper_kill", None)
                if callable(sub_kill) and sub_kill(sig) is not None:
                    attempted = True
                    succeeded = True
            return attempted, succeeded

        if force_kill:
            attempted, succeeded = _signal_with_fallback(tree, signal.SIGTERM)
            wait_cap = FORCE_STOP_S if (succeeded or not attempted) else min(FORCE_STOP_S, 0.1)
            deadline = time.monotonic() + wait_cap
            while time.monotonic() < deadline:
                fresh, ok, _ = _scan()
                if process.poll() is not None and ok and not _living_pids(fresh):
                    break
                time.sleep(min(0.05, max(0.005, deadline - time.monotonic())))
            for _ in range(3):
                fresh, ok, _ = _scan()
                living = _living_pids(fresh)
                if process.poll() is not None and ok and not living:
                    break
                attempted, succeeded = _signal_with_fallback(living, signal.SIGKILL)
                round_wait = FORCE_STOP_S if (succeeded or not attempted) else min(FORCE_STOP_S, 0.05)
                _bounded_wait(process, round_wait)
                _wait_tree_exit(living, round_wait)
                if attempted and not succeeded:
                    break
        else:
            escalate = False
            try:
                can_signal_root = (root_start is not None and _pid_starttime(process.pid) == root_start) or (
                    process.poll() is None
                )
                if can_signal_root:
                    try:
                        os.killpg(process.pid, signal.SIGINT)
                    except PermissionError:
                        escalate = True
                        try:
                            os.kill(process.pid, signal.SIGINT)
                        except (ProcessLookupError, PermissionError, OSError):
                            pass
                if not escalate:
                    process.wait(CANCELLED_STOP_S if cancel.EVENT.is_set() else STOP_S)
                else:
                    _bounded_wait(process, min(FORCE_STOP_S, 0.1))
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                escalate = True
            if escalate and process.poll() is None:
                _scan()
                attempted, succeeded = _signal_with_fallback(tree, signal.SIGKILL)
                _bounded_wait(process, FORCE_STOP_S if (succeeded or not attempted) else min(FORCE_STOP_S, 0.05))
            # Reap any orphaned or newly spawned detached descendants (e.g. setsid() Inductor compile workers).
            for _ in range(3):
                fresh, ok, _ = _scan()
                survivors = _living_pids(fresh)
                if not survivors and process.poll() is not None and ok:
                    break
                attempted, succeeded = _signal_with_fallback(survivors, signal.SIGTERM)
                term_wait = FORCE_STOP_S if (succeeded or not attempted) else min(FORCE_STOP_S, 0.05)
                _bounded_wait(process, term_wait)
                if _wait_tree_exit(survivors, term_wait) or process.poll() is None:
                    fresh2, _, _ = _scan()
                    still = _living_pids(fresh2)
                    k_attempted, k_succeeded = _signal_with_fallback(still, signal.SIGKILL)
                    kill_wait = FORCE_STOP_S if (k_succeeded or not k_attempted) else min(FORCE_STOP_S, 0.05)
                    _bounded_wait(process, kill_wait)
                    _wait_tree_exit(still, kill_wait)
                    if k_attempted and not k_succeeded:
                        break
        fresh, ok, err = _scan()
        remaining = sorted(_living_pids(fresh).keys())
        if process.poll() is None and process.pid not in remaining:
            remaining.append(process.pid)
        if remaining:
            raise GpuStateError(
                f"failed to stop server process(es) {sorted(remaining)} (pid {process.pid}); refusing to continue on unclean GPU"
            )
        if not ok:
            raise GpuStateError(
                f"cannot verify server process cleanup (pid {process.pid}, /proc scan failed: {err}); refusing to continue on unclean GPU"
            )
        if port is not None and not _port_free(port):
            deadline = time.monotonic() + PORT_FREE_WAIT_S
            while not _port_free(port) and time.monotonic() < deadline:
                fresh, _, _ = _scan()
                still = _living_pids(fresh)
                if still:
                    _signal_with_fallback(still, signal.SIGKILL)
                time.sleep(min(0.05, max(0.005, deadline - time.monotonic())))
            fresh, ok, err = _scan()
            remaining = sorted(_living_pids(fresh).keys())
            if process.poll() is None and process.pid not in remaining:
                remaining.append(process.pid)
            if remaining:
                raise GpuStateError(
                    f"failed to stop server process(es) {sorted(remaining)} (pid {process.pid}); refusing to continue on unclean GPU"
                )
            if not ok:
                raise GpuStateError(
                    f"cannot verify server process cleanup (pid {process.pid}, /proc scan failed: {err}); refusing to continue on unclean GPU"
                )
            if not _port_free(port):
                raise GpuStateError(f"port {port} remained in use after stopping server (pid {process.pid}); refusing to continue on unclean GPU")

    try:
        try:
            _run_cleanup(force_kill=force)
        except KeyboardInterrupt as exc:
            deferred_interrupt = exc
            # Complete forced SIGKILL cleanup and verification even if an interrupt hit mid-scan or mid-stop.
            _run_cleanup(force_kill=True)
    finally:
        try:
            close_reaper = getattr(process, "close_reaper", None)
            if callable(close_reaper):
                close_reaper(wait_s=0.5 if process.poll() is not None else 0.0)
        finally:
            if in_main_thread and prev_sigint is not None:
                try:
                    signal.signal(signal.SIGINT, prev_sigint)
                except (ValueError, OSError):
                    pass
    if deferred_interrupt is not None:
        raise deferred_interrupt
    if sigint_deferred:
        raise KeyboardInterrupt()


def _invoke_stop(process: subprocess.Popen, *, force: bool = False, port: int | None = None,
                 marker: str | None = None, root_start: str | None = None,
                 min_start: int | None = None) -> None:
    """Invoke ``_stop`` while staying compatible with test doubles that accept only ``(process,)``."""
    params = inspect.signature(_stop).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs = {key: value for key, value in (("force", force), ("port", port), ("marker", marker),
                                            ("root_start", root_start), ("min_start", min_start))
              if accepts_var_kw or key in params}
    _stop(process, **kwargs)


@contextmanager
def text_serving(environment: Environment, settings: Mapping[str, Any], out: Path, *,
                 extra_env: Mapping[str, str] | None = None) -> Iterator[dict[str, Any]]:
    """Launch Vivian's server and verify its health and registered API model."""
    repo = environment.path("repo")
    out.mkdir(parents=True, exist_ok=True)
    port = int(settings.get("port", 8000))
    if not _port_free(port):
        raise ServiceError(f"port {port} is in use")
    command = [str(environment["serve_python"]), "-m", "trtmc_server", str(settings["bundle"]),
               "--model-name", str(settings["model_name"]), "--worker-binary", str(settings["binary"]),
               "--port", str(port), "--replicas", str(settings.get("replicas", 1)),
               "--records", str(out / "records.jsonl"),
               "--startup-timeout", str(settings.get("startup_timeout", 120)),
               "--request-timeout", str(settings.get("request_timeout", 120))]
    if settings.get("runtime_root"):
        command += ["--runtime-root", str(settings["runtime_root"])]
    if settings.get("cuda_graphs"):
        command.append("--cuda-graphs")
    if settings.get("max_body_bytes") is not None:
        command += ["--max-body-bytes", str(settings["max_body_bytes"])]
    env = {**_serve_env(environment), **dict(extra_env or {})}
    env["PYTHONPATH"] = f"{repo}/apps/server/python:" + env["PYTHONPATH"]
    marker = uuid.uuid4().hex
    env[SERVER_INSTANCE_ENV] = marker
    _write_regular_text(out / "command.json", json.dumps(command, indent=2) + "\n")
    url = f"http://127.0.0.1:{port}"
    with _open_regular_file(out / "server.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, "w") as log:
        min_start = _boot_jiffies()
        process: Any = None
        root_start: str | None = None
        try:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                       cwd=repo, start_new_session=True)
            root_start = _pid_starttime(process.pid)
            info = _wait_text_ready(process, url, str(settings["model_name"]),
                                    float(settings.get("startup_timeout", 120)))
            _write_regular_text(out / "models.json", json.dumps(info, indent=2) + "\n")
            _write_regular_text(out / LOADED_LIBRARIES, json.dumps(loaded_libraries(process.pid,
                (*LIBRARY_NAMES, "libtrtmc")), indent=2) + "\n")
            yield {"url": url, "info": info, "records": out / "records.jsonl"}
        finally:
            if process is not None:
                _invoke_stop(process, port=port, marker=marker, root_start=root_start, min_start=min_start)


def _wait_text_ready(process: subprocess.Popen, url: str, model_name: str,
                     timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        cancel.check()
        if process.poll() is not None:
            raise ServiceError(f"text server exited {process.returncode} before readiness")
        try:
            with urllib.request.urlopen(f"{url}/health/ready", timeout=2) as response:
                health = json.load(response)
            if health.get("status") != "ready":
                raise ServiceError("text server returned an invalid readiness record")
            with urllib.request.urlopen(f"{url}/v1/models", timeout=2) as response:
                models = json.load(response)
            match = [item for item in models.get("data", []) if item.get("id") == model_name]
            if len(match) != 1:
                raise ServiceError(f"text server did not register model {model_name!r}")
            return match[0]
        except OSError:
            time.sleep(0.2)
    raise ServiceError("text server did not become ready")
