"""Background jobs and child process groups for the measurement UI."""
import os
import signal
import subprocess
import threading

from . import rig as RG, session as S

JOBS_KEEP = 20
JOB_TIMEOUT_S = 7200


class BackgroundJobs:
    """Register jobs under App.lock. Workers run independently and callbacks
    acquire the lock to publish session changes. A running load blocks new
    runs and session switches until its callback has finished.
    """

    def _job_line(self, job, line):
        self._emit("job", {"id": job["id"], "line": line})

    def _job(self, kind, fn, on_done=None):
        with self.lock:
            jid = f"{kind}-{S.now_ms()}-{len(self.jobs)}"
            job = {"id": jid, "kind": kind, "status": "running", "started": S.now_ms(), "error": None}
            self.jobs.append(job)
            if len(self.jobs) > JOBS_KEEP:
                # A running load also reserves the session. Never evict that reservation.
                self.jobs.remove(next(j for j in self.jobs if j["kind"] != "load" or j["status"] != "running"))

        def runner():
            try:
                res = fn(lambda line: self._job_line(job, line))
                if on_done:
                    on_done(job, res, None)
                job["status"] = "done"
            except Exception as e:      # a job's failure is reported, never raised into the server
                job["error"] = str(e)[:500] or type(e).__name__
                if on_done:
                    try:
                        on_done(job, None, e)
                    except Exception as e2:
                        job["error"] += f"; {e2}"
                job["status"] = "failed"
            self.changed()
        threading.Thread(target=runner, daemon=True, name=jid).start()
        self.changed()
        return jid

    def _proc_job(self, kind, argv, cwd, on_done):
        """A job running a `python -m roomcal ...` child in its own process group; its output
        lines are job events, and a non-zero exit fails the job with its last error line."""
        def fn(on_line):
            p = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 env=RG.child_env(), start_new_session=True)
            with self.lock:
                self._job_procs.append(p)
            tail = []
            try:
                timer = threading.Timer(JOB_TIMEOUT_S, lambda: self._kill_proc(p))
                timer.daemon = True
                timer.start()
                for line in p.stdout:
                    line = line.rstrip()
                    tail = (tail + [line])[-30:]
                    on_line(line)
                p.wait(timeout=30)
                timer.cancel()
            finally:
                with self.lock:
                    if p in self._job_procs:
                        self._job_procs.remove(p)
            if p.returncode != 0:
                err = [ln for ln in tail if ln and not ln.startswith(" ")] or tail or [f"exit {p.returncode}"]
                raise RuntimeError(err[-1][:400])
            return tail
        return self._job(kind, fn, on_done)

    def _kill_proc(self, p):
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass

    def _kill_jobs(self):
        with self.lock:
            procs = list(self._job_procs)
        for p in procs:
            self._kill_proc(p)
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
