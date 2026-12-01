"""File queue between the sandboxed agent and the frozen harness (port of the paper's harness/worker.py protocol).

The agent writes `queue/<name>.request.json`:
    {"action": "round", "round": 3, "program": "rounds/round_03.py", "hypothesis": "..."}   (path relative to the workspace)
    {"action": "lock", "reason": "..."}
The server claims a request by renaming it to `<name>.claimed.json`, runs it on the ledger and writes
`<name>.done.json` = {"request", "result" | "error", "seconds"}. Requests are served one at a time in name order;
a `round` request must name an existing program inside `workspace/rounds/`, otherwise it is answered with an error
and no ledger round is used. The queue directory belongs to the agent, so the server never follows a symlink in it:
requests and programs are opened with O_NOFOLLOW and must be regular files, the program is copied by the server
into a private temporary directory before the ledger sees it, and result files are written through exclusive,
randomly named temporary files. `client_round` / `client_lock` are the agent side (behind `corewsp round` / `lock`).
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import stat
import tempfile
import time
from pathlib import Path, PurePosixPath

from corewsp.ledger import LedgerError

_REQ, _CLAIMED, _DONE = '.request.json', '.claimed.json', '.done.json'
_MAX_TEXT = 2000   # hypotheses and lock reasons are cut to this length, as in the paper's worker
_MAX_REQUEST_BYTES = 1 << 20
_MAX_PROGRAM_BYTES = 8 << 20
_NOFOLLOW = getattr(os, 'O_NOFOLLOW', 0)
_DIR_FLAGS = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | _NOFOLLOW


def _atomic_write(dirfd, name, text):
    """Write `text` to `name` in the directory `dirfd` through an exclusive, randomly named temporary file (never
    through a planted link)."""
    for _ in range(8):
        tmp = f'.{name}.{secrets.token_hex(8)}.tmp'
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, 0o644, dir_fd=dirfd)
        except FileExistsError:
            continue
        try:
            with os.fdopen(fd, 'w') as fh:
                fh.write(text)
            # rename(2): replaces `name` itself if it is a file or a link (never writes through it); raises if
            # `name` is a directory
            os.replace(tmp, name, src_dir_fd=dirfd, dst_dir_fd=dirfd)
        except BaseException:
            _remove(dirfd, tmp)
            raise
        return
    raise OSError(f'could not create a temporary file for {name}')


def _remove(dirfd, name):
    """Best-effort removal of whatever the agent put at `name` in `dirfd`, without following links; never raises."""
    try:
        if stat.S_ISDIR(os.stat(name, dir_fd=dirfd, follow_symlinks=False).st_mode):
            shutil.rmtree(name, dir_fd=dirfd, ignore_errors=True)
        else:
            os.unlink(name, dir_fd=dirfd)
    except OSError:
        pass


def _read_regular(path, limit, dir_fd):
    """Bytes of the regular file at `path` (not a link, FIFO, directory or device); LedgerError otherwise."""
    try:
        fd = os.open(path, os.O_RDONLY | _NOFOLLOW | getattr(os, 'O_NONBLOCK', 0), dir_fd=dir_fd)
    except OSError as e:
        raise LedgerError(f'not a readable regular file: {e.strerror}') from None
    with os.fdopen(fd, 'rb') as fh:
        if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            raise LedgerError('not a regular file')
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise LedgerError(f'file larger than {limit} bytes')
    return data


class QueueServer:
    def __init__(self, workspace, ledger):
        self.workspace = Path(workspace)
        self.queue = self.workspace / 'queue'
        self.ledger = ledger

    def poll_once(self):
        """Serve every pending request in name order; return the done records written. Never raises for anything an
        agent can put into queue/. If queue/ is not a real directory (e.g. replaced by a link) nothing is read or
        written and a single error record is returned."""
        try:
            qfd = os.open(self.queue, _DIR_FLAGS)   # O_NOFOLLOW: refuses a link; all further access is relative to it
        except OSError as e:
            return [{'error': f'queue/ is not a real directory, nothing served: {e.strerror}'}]
        try:
            names = sorted(n for n in os.listdir(qfd) if n.endswith(_REQ) and not n.startswith('.'))
            return [self._serve(qfd, n) for n in names]
        except OSError as e:
            return [{'error': f'queue/ unreadable: {e.strerror}'}]
        finally:
            os.close(qfd)

    def serve(self, should_stop, poll=1.0):
        """Poll until `should_stop()` is true."""
        while not should_stop():
            self.poll_once()
            time.sleep(poll)

    def _read_program(self, r):
        """Bytes of the program a round request names, read race-free from inside rounds/ (no link is followed
        at any component); LedgerError if it is missing, outside rounds/ or not a regular file."""
        bad = LedgerError('invalid request (program file missing or outside rounds/)')
        prog = r.get('program')
        if not isinstance(prog, str) or not prog:
            raise bad
        parts = PurePosixPath(prog).parts
        if PurePosixPath(prog).is_absolute() or len(parts) < 2 or parts[0] != 'rounds' or '..' in parts:
            raise bad
        parts = [p for p in parts[1:] if p != '.']
        if not parts:
            raise bad
        fds = []
        try:
            cur = os.open(self.workspace / 'rounds', _DIR_FLAGS)
            fds.append(cur)
            for part in parts[:-1]:
                cur = os.open(part, _DIR_FLAGS, dir_fd=cur)
                fds.append(cur)
            return _read_regular(parts[-1], _MAX_PROGRAM_BYTES, dir_fd=cur)
        except (OSError, LedgerError):
            raise bad from None
        finally:
            for fd in fds:
                os.close(fd)

    def _run(self, r):
        action = r.get('action')
        if action == 'round':
            code = self._read_program(r)
            try:
                number = int(r['round'])
            except (KeyError, TypeError, ValueError):
                raise LedgerError('invalid request ("round" must be an integer)') from None
            with tempfile.TemporaryDirectory(prefix='corewsp-round-') as tmp:   # private copy, outside the workspace
                private = Path(tmp) / f'round_{number:02d}.py'
                private.write_bytes(code)
                return self.ledger.submit(number, private, str(r.get('hypothesis', ''))[:_MAX_TEXT])
        if action == 'lock':
            return self.ledger.lock(str(r.get('reason', ''))[:_MAX_TEXT])
        raise LedgerError('invalid request (action must be "round" or "lock")')

    def _serve(self, qfd, reqname):
        """Answer one request; any failure becomes an error done-file, and whatever cannot be answered is removed, so
        a request is never retried forever and the exception never reaches the caller."""
        base = reqname[:-len(_REQ)]
        claimed, done = base + _CLAIMED, base + _DONE
        try:
            rec = self._answer(qfd, reqname, claimed)
        except Exception as e:  # noqa: BLE001  the server must outlive any single request
            rec = {'error': f'{type(e).__name__}: {e}'[-3000:], 'seconds': 0.0}
        for attempt in (1, 2):   # the second attempt after clearing whatever was planted at the done path
            try:
                try:
                    text = json.dumps(rec, indent=1)
                except Exception:  # noqa: BLE001  e.g. a request nested too deeply to echo back
                    rec = {'error': 'request cannot be echoed (not serialisable)', 'seconds': rec.get('seconds', 0.0)}
                    text = json.dumps(rec, indent=1)
                _atomic_write(qfd, done, text)
                break
            except Exception:  # noqa: BLE001
                if attempt == 1:
                    _remove(qfd, done)
        _remove(qfd, claimed)
        return rec

    def _answer(self, qfd, reqname, claimed):
        t0 = time.monotonic()
        try:
            try:
                os.rename(reqname, claimed, src_dir_fd=qfd, dst_dir_fd=qfd)   # the entry itself, never a link target
            except OSError:
                _remove(qfd, reqname)   # cannot be claimed (e.g. planted claim directory): drop it, do not retry
                raise
            r = json.loads(_read_regular(claimed, _MAX_REQUEST_BYTES, qfd))
        except Exception as e:  # noqa: BLE001  OSError, ValueError, RecursionError, LedgerError, ...
            return {'error': f'unreadable request: {type(e).__name__}: {e}'[-3000:],
                    'seconds': round(time.monotonic() - t0, 1)}
        rec = {'request': r}
        try:
            if not isinstance(r, dict):
                raise LedgerError('invalid request (not a JSON object)')
            rec['result'] = self._run(r)
        except Exception as e:  # noqa: BLE001
            rec['error'] = str(e) if isinstance(e, LedgerError) else f'{type(e).__name__}: {e}'[-3000:]
        rec['seconds'] = round(time.monotonic() - t0, 1)
        return rec


def recover_claims(queue_dir):
    """Turn requests claimed by a server that died before answering (`<name>.claimed.json`) back into requests, so a
    restarted server answers them. Only regular files are renamed; a claim next to a newer request of the same name,
    or one that is a link or directory, is removed. Returns the recovered names. Never follows a link."""
    recovered = []
    try:
        qfd = os.open(queue_dir, _DIR_FLAGS)
    except OSError:
        return recovered
    try:
        for name in sorted(os.listdir(qfd)):
            if not name.endswith(_CLAIMED) or name.startswith('.'):
                continue
            base = name[:-len(_CLAIMED)]
            try:
                regular = stat.S_ISREG(os.stat(name, dir_fd=qfd, follow_symlinks=False).st_mode)
                if regular and not _exists(qfd, base + _REQ):
                    os.rename(name, base + _REQ, src_dir_fd=qfd, dst_dir_fd=qfd)
                    recovered.append(base)
                    continue
            except OSError:
                pass
            _remove(qfd, name)
    finally:
        os.close(qfd)
    return recovered


def _exists(dirfd, name):
    try:
        os.stat(name, dir_fd=dirfd, follow_symlinks=False)
        return True
    except FileNotFoundError:
        return False


def _pending_body(queue_dir, name):
    """The body of the pending request `name` (unclaimed or claimed), or None if none is pending."""
    for suffix in (_REQ, _CLAIMED):
        try:
            return json.loads((Path(queue_dir) / f'{name}{suffix}').read_text())
        except FileNotFoundError:
            continue
        except ValueError:
            return {}
    return None


def _request(queue_dir, name, body, timeout, poll, resume=False):
    """Write a request and wait for its done record. With `resume` (used by `corewsp round` / `lock`, which an agent
    re-runs after its shell gave up waiting), an identical pending request is waited for instead of refused, and an
    existing answer that holds a result (not an error) for an identical request is returned instead of being
    requested again (it could only fail: the round exists or the selection is locked). A round request carries the
    sha256 of its program, so an edited program is never matched to an earlier answer."""
    queue_dir = Path(queue_dir)
    done = queue_dir / f'{name}{_DONE}'
    pending = _pending_body(queue_dir, name)
    if pending is not None and not (resume and pending == body):
        raise RuntimeError(f'a request {name} is already pending in {queue_dir}')
    if pending is None:
        if resume and done.exists():
            try:
                rec = json.loads(done.read_text())
            except ValueError:
                rec = {}
            if isinstance(rec, dict) and rec.get('request') == body and 'result' in rec:
                return rec
        done.unlink(missing_ok=True)   # a result of an earlier, rejected attempt with the same name
        qfd = os.open(queue_dir, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            _atomic_write(qfd, f'{name}{_REQ}', json.dumps(body))
        finally:
            os.close(qfd)
    deadline = time.monotonic() + timeout
    while not done.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f'no result in {done} after {timeout} s')
        time.sleep(poll)
    return json.loads(done.read_text())


def _sha256(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def client_round(queue_dir, round, program, hypothesis, timeout=3600, poll=1.0, resume=False):
    """Request round `round` (program path relative to the workspace) and wait for its done record."""
    body = {'action': 'round', 'round': round, 'program': str(program), 'hypothesis': hypothesis,
            'sha256': _sha256(Path(queue_dir).parent / program)}   # informational for the server; keys `resume`
    return _request(queue_dir, f'r{round:02d}', body, timeout, poll, resume)


def client_lock(queue_dir, reason, timeout=3600, poll=1.0, resume=False):
    """Request the selection lock and wait for its done record."""
    return _request(queue_dir, 'lock', {'action': 'lock', 'reason': reason}, timeout, poll, resume)
