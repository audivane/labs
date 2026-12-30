"""Event streams for the measurement UI."""
import json
import queue
import secrets
import time

STATE_MIN_INTERVAL_S = 0.1          # at most 10 state events per second


class EventStreams:
    """App.lock protects subscriptions and snapshots. Countdown readiness also
    checks the subscribed connection's live socket before allowing playback.
    """

    def changed(self):
        with self.lock:
            self.rev += 1
        self._dirty.set()

    def subscribe(self, level=False, alive=None):
        """A page's event stream: its queue, first a hello naming its connection id (ready
        acks name it, and count only while the stream is open), then the state. alive: a
        check of the stream's socket right now (the HTTP layer's), else it counts as open
        until unsubscribed."""
        q = queue.Queue(maxsize=200)
        q.conn = secrets.token_hex(8)
        q.alive = alive
        with self.lock:
            self.subs.append((q, level))
            snap = self.snapshot()
        q.put_nowait(("hello", json.dumps({"conn": q.conn})))
        q.put_nowait(("state", json.dumps(snap)))
        self.changed()                   # the client count is in the server rules
        return q

    def unsubscribe(self, q):
        with self.lock:
            self.subs = [s for s in self.subs if s[0] is not q]

    def conn_live(self, conn):
        """True while the event stream `conn` is subscribed and its socket is open now."""
        with self.lock:
            q = next((q for q, _ in self.subs if conn is not None and getattr(q, "conn", None) == conn), None)
        if q is None:
            return False
        try:
            return q.alive is None or bool(q.alive())
        except Exception:                # a check that fails counts as closed
            return False

    def countdown_pending(self):
        """True while a countdown runs: event streams ping often so a closed one is noticed."""
        with self.lock:
            return bool(self.run and self.run["phase"] == "countdown")

    def clients(self):
        with self.lock:
            return len(self.subs)

    def _emit(self, event, data, level_only=False):
        with self.lock:
            subs = list(self.subs)
        data = json.dumps(data)
        for q, lv in subs:
            if level_only and not lv:
                continue
            try:
                q.put_nowait((event, data))
            except queue.Full:
                pass

    def _broadcaster(self):
        last = 0.0
        while not self._quit.is_set():
            if not self._dirty.wait(1.0):
                continue
            wait = STATE_MIN_INTERVAL_S - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            self._dirty.clear()
            if self._quit.is_set():
                break
            with self.lock:
                snap = self.snapshot()
            self._emit("state", snap)
            last = time.time()
