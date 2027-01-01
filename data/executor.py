"""Exécution du code en sous-processus avec limite de temps (BabyCoder.md §4.6).

Pas d'isolation OS : le code doit avoir passé le filtre de périmètre
(data.scope.check) avant d'arriver ici. Chaque worker est un processus Python
séparé et réutilisé ; en cas de dépassement du temps, il est tué et relancé.

Un job (dict) :
  program : str            -> exécute le programme, renvoie stdout
  code    : str            -> définit les fonctions, puis :
  entry   : str               nom de la fonction testée
  alias   : str | None        autre nom lié à la même fonction (p. ex. `candidate`)
  asserts : [str]             asserts d'origine à exécuter (vérification)
  calls   : [[args, kwargs]]  appels dont on veut le résultat (valeurs encodées)
"""
from __future__ import annotations

import copy
import io
import os
import pickle
import queue
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data import values

MAX_STDOUT = 2000
MAX_REPR = 1000


class _Limited(io.StringIO):
    def write(self, s):
        if self.tell() + len(s) > MAX_STDOUT:
            raise RuntimeError("stdout limit")
        return super().write(s)


def _short_err(e: BaseException) -> str:
    return f"{type(e).__name__}: {str(e)[:120]}"


def run_job(job: dict) -> dict:
    out = _Limited()
    real = sys.stdout
    sys.stdout = out
    try:
        if job.get("program") is not None:
            try:
                exec(compile(job["program"], "<program>", "exec"), {"__name__": "__main__"})
                return {"ok": True, "stdout": out.getvalue()}
            except BaseException as e:  # noqa: BLE001
                return {"ok": False, "error": _short_err(e)}
        ns: dict = {"__name__": "babycoder"}
        try:
            exec(compile(job["code"], "<solution>", "exec"), ns)
        except BaseException as e:  # noqa: BLE001
            return {"ok": False, "error": "definition: " + _short_err(e)}
        fn = ns.get(job["entry"])
        if not callable(fn):
            return {"ok": False, "error": f"entry point {job['entry']} not found"}
        if job.get("alias"):
            ns[job["alias"]] = fn
        asserts = []
        for src in job.get("asserts", []):
            try:
                exec(compile(src, "<assert>", "exec"), ns)
                asserts.append(True)
            except BaseException:  # noqa: BLE001
                asserts.append(False)
        results = []
        for args, kwargs in job.get("calls", []):
            try:
                a = copy.deepcopy(values.decode(args))
                k = copy.deepcopy(values.decode(kwargs or {}))
                r = fn(*a, **k)
                if len(repr(r)) > MAX_REPR:
                    raise ValueError("result too large")
                results.append({"ok": True, "value": values.encode(r)})
            except BaseException as e:  # noqa: BLE001
                results.append({"ok": False, "error": _short_err(e)})
        return {"ok": True, "asserts": asserts, "results": results}
    finally:
        sys.stdout = real


def _read_frame(stream):
    head = stream.read(4)
    if len(head) < 4:
        return None
    body = stream.read(int.from_bytes(head, "little"))
    return pickle.loads(body)


def _write_frame(stream, obj) -> None:
    body = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(len(body).to_bytes(4, "little") + body)
    stream.flush()


def worker_main() -> None:
    """Boucle du worker : jobs lus sur stdin, résultats écrits sur stdout (trames pickle)."""
    sys.setrecursionlimit(500)
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    while True:
        job = _read_frame(inp)
        if job is None:
            return
        try:
            res = run_job(job)
        except BaseException as e:  # noqa: BLE001
            res = {"ok": False, "error": "worker: " + _short_err(e)}
        try:
            _write_frame(out, res)
        except Exception:  # résultat non sérialisable
            _write_frame(out, {"ok": False, "error": "worker: unpicklable result"})


ROOT = Path(__file__).resolve().parent.parent


class _Slot:
    """Un worker : sous-processus léger `python -m data.executor --worker`."""

    def __init__(self, hashseed: int):
        self.hashseed = hashseed
        self.proc = None
        self.results: queue.Queue | None = None

    def start(self):
        env = {**os.environ, "PYTHONHASHSEED": str(self.hashseed), "PYTHONPATH": str(ROOT)}
        self.proc = subprocess.Popen([sys.executable, "-m", "data.executor", "--worker"], cwd=ROOT, env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.results = queue.Queue()
        threading.Thread(target=self._reader, args=(self.proc.stdout, self.results), daemon=True).start()

    @staticmethod
    def _reader(stream, q):
        try:
            while True:
                frame = _read_frame(stream)
                q.put(frame)
                if frame is None:
                    return
        except Exception:
            q.put(None)

    def kill(self):
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
        self.proc = None

    def run(self, job: dict, timeout: float) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        try:
            _write_frame(self.proc.stdin, job)
            res = self.results.get(timeout=timeout)
        except queue.Empty:
            self.kill()
            return {"ok": False, "error": "timeout"}
        except (BrokenPipeError, OSError) as e:
            self.kill()
            return {"ok": False, "error": "crash: " + _short_err(e)}
        if res is None:
            self.kill()
            return {"ok": False, "error": "crash: worker exited"}
        return res


class Pool:
    """Pool de workers. `map` conserve l'ordre des jobs."""

    def __init__(self, workers: int | None = None, hashseed: int = 0, timeout: float = 3.0):
        self.n = workers or max(1, (os.cpu_count() or 2) - 1)
        self.timeout = timeout
        self._slots = [_Slot(hashseed) for _ in range(self.n)]
        self._free = list(self._slots)
        self._lock = threading.Lock()
        self._sem = threading.Semaphore(self.n)

    def _run(self, job):
        with self._sem:
            with self._lock:
                slot = self._free.pop()
            try:
                return slot.run(job, self.timeout)
            finally:
                with self._lock:
                    self._free.append(slot)

    def map(self, jobs):
        with ThreadPoolExecutor(self.n) as ex:
            yield from ex.map(self._run, jobs, chunksize=1)

    def close(self):
        for s in self._slots:
            s.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__" and "--worker" in sys.argv:
    worker_main()
