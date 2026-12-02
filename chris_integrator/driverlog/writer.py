"""A drive's files on disk (docs/DRIVER_LOG.md):

    <dir>/<YYYYmmdd-HHMMSS>/meta.json        the drive's facts, versions, configuration hashes (rewritten once
                                             a minute and at the end: `closed` false -> true)
                            schema.json      the table's columns (name, type, unit, source, meaning), enums, events
                            samples.csv.gz   the table: a header line, one row per sample
                            pos.csv.gz       the optional position group (`position: false` leaves it out)
                            events.jsonl     event markers, one JSON object per line

A `.csv.gz` file is a sequence of complete gzip members, one per flush (every `flush_s` seconds): `gzip`,
`zcat`, `pandas.read_csv` and `numpy.genfromtxt` read it as one file, and a host that loses power keeps every
row up to the last flush. A member torn by the power going off in the middle of a write is cut off the file the
next time the log starts (`repair`); the drive's meta.json then says `closed: "repaired"`.

Compressing and writing happen on a thread of the writer's own (`threaded`; a converter runs without it): the
per-row path appends a string to a list."""
import gzip
import json
import logging
import os
import queue
import shutil
import threading
import time
import zlib

log = logging.getLogger("chris_integrator.driverlog")
DEFAULTS = dict(dir=None, max_mb=8000, flush_s=10.0, meta_s=60.0, position=True, threaded=True, level=6)
CLOCK_STEP_S = 120.0


def valid_length(path):
    """Bytes of `path` that are complete gzip members (the whole file when it was closed properly)."""
    good = 0
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return 0
    pos = 0
    while pos < len(data):
        d = zlib.decompressobj(31)
        try:
            d.decompress(data[pos:])
        except zlib.error:
            break
        if not d.eof:
            break
        pos = len(data) - len(d.unused_data)
        good = pos
    return good


def repair(base, keep=None):
    """Drives under `base` that were not closed (the power went): cut a torn last member off their tables and mark
    their meta.json `closed: "repaired"`. Returns the names repaired. `keep`: a drive directory not to touch."""
    done = []
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return done
    for name in names:
        d = os.path.join(base, name)
        mp = os.path.join(d, "meta.json")
        if d == keep or not os.path.isfile(mp):
            continue
        try:
            with open(mp) as f:
                meta = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(meta, dict) or meta.get("closed") is not False:
            continue
        rows = None
        for fn in ("samples.csv.gz", "pos.csv.gz"):
            p = os.path.join(d, fn)
            if not os.path.exists(p):
                continue
            n = valid_length(p)
            try:
                if n < os.path.getsize(p):
                    with open(p, "r+b") as f:
                        f.truncate(n)
                if fn == "samples.csv.gz":
                    with gzip.open(p, "rb") as f:
                        rows = max(0, sum(1 for _ in f) - 1)
            except (OSError, EOFError, zlib.error) as e:
                log.warning("driver log: %s/%s not repaired: %s", name, fn, e)
        meta["closed"] = "repaired"
        if rows is not None:
            meta.setdefault("drive", {})["rows"] = rows
        try:
            _write_json(mp, meta)
            done.append(name)
        except OSError:
            pass
    return done


def _write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, separators=(",", ":"))
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(path + ".tmp", path)


def dir_bytes(d):
    total = 0
    for root, _, files in os.walk(d):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


class Writer:
    _STOP = object()

    def __init__(self, cfg, headers):
        """headers: {"samples": header line, "pos": header line}."""
        self.cfg = dict(DEFAULTS, **{k: v for k, v in (cfg or {}).items() if k in DEFAULTS})
        self.headers = headers
        self.dir = None
        self.failed = False
        self.written = {"rows": 0, "pos_rows": 0, "events": 0, "bytes": 0, "flushes": 0}
        self._buf = {"samples": [], "pos": [], "events": []}
        self._started = set()
        self._flush_t = None
        self._meta_t = None
        self._t0 = None                      # (clock s, wall s) at open
        self._q = self._thread = None

    # ---- life cycle ----------------------------------------------------------------------------------------
    def open(self, now, wall, meta, schema=None):
        """A new drive directory named after `wall` (s, Unix time); `now`: the caller's clock (s). `schema`: the
        table's description, written once as schema.json."""
        base = self.cfg["dir"]
        os.makedirs(base, exist_ok=True)
        for name in repair(base):
            log.info("driver log: drive %s was not closed; repaired", name)
        name = stem = time.strftime("%Y%m%d-%H%M%S", time.localtime(wall))
        n = 1
        while os.path.exists(os.path.join(base, name)):
            name = "%s-%d" % (stem, n)
            n += 1
        self.dir = os.path.join(base, name)
        os.makedirs(self.dir)
        self._t0 = (now, wall)
        self._flush_t = self._meta_t = now
        if self.cfg["threaded"]:
            self._q = queue.Queue(maxsize=256)
            self._thread = threading.Thread(target=self._run, args=(self._q,), name="driverlog", daemon=True)
            self._thread.start()
        if schema is not None:
            _write_json(os.path.join(self.dir, "schema.json"), schema)
        self.meta(meta)
        self.prune()
        log.info("driver log: writing %s (cap %s MB)", self.dir, self.cfg["max_mb"])

    def add(self, now, line, pos_line=None, events=()):
        """One row (and its position row and events). Flushes when `flush_s` have passed; True then (the caller
        may refresh the meta file)."""
        if self.failed or self.dir is None:
            return False
        b = self._buf
        b["samples"].append(line)
        self.written["rows"] += 1
        if pos_line is not None and self.cfg["position"]:
            b["pos"].append(pos_line)
            self.written["pos_rows"] += 1
        for e in events:
            b["events"].append(json.dumps(e, separators=(",", ":")))
            self.written["events"] += 1
        if now - self._flush_t >= self.cfg["flush_s"] or now < self._flush_t:
            self.flush(now)
            return True
        return False

    def flush(self, now=None):
        if now is not None:
            self._flush_t = now
        b = self._buf
        jobs = []
        for kind in ("samples", "pos"):
            if b[kind]:
                lines, b[kind] = b[kind], []
                if kind not in self._started:
                    self._started.add(kind)
                    lines.insert(0, self.headers[kind])
                jobs.append((kind + ".csv.gz", "\n".join(lines) + "\n", True))
        if b["events"]:
            lines, b["events"] = b["events"], []
            jobs.append(("events.jsonl", "\n".join(lines) + "\n", False))
        if jobs:
            self.written["flushes"] += 1
            self._do(("write", self.dir, jobs))

    def meta(self, meta):
        self._do(("meta", self.dir, meta))

    def due_meta(self, now):
        if now - self._meta_t >= self.cfg["meta_s"] or now < self._meta_t:
            self._meta_t = now
            self._n_meta = getattr(self, "_n_meta", 0) + 1
            if self._n_meta % 10 == 0:
                self._do(("prune", self.dir))
            return True
        return False

    def redate(self, now, wall):
        """The wall clock was stepped since the drive was opened on a stale one: name the directory after its true
        start. Returns the start (s, Unix time) as now known."""
        c0, w0 = self._t0
        start = wall - (now - c0)
        if abs(start - w0) < CLOCK_STEP_S or self.dir is None:
            return w0
        base = self.cfg["dir"]
        name = stem = time.strftime("%Y%m%d-%H%M%S", time.localtime(start))
        n = 1
        while os.path.exists(os.path.join(base, name)):
            name = "%s-%d" % (stem, n)
            n += 1
        new = os.path.join(base, name)
        self._do(("rename", self.dir, new))
        log.info("driver log: clock stepped by %.0f s, drive %s is now %s", start - w0, os.path.basename(self.dir), name)
        self.dir = new
        self._t0 = (c0, start)
        return start

    def close(self, meta=None, timeout=None):
        """Flush, write the final meta, stop the thread. False when the thread did not finish within `timeout`."""
        ok = True
        if self.dir is not None and not self.failed:
            self.flush()
            if meta is not None:
                self.meta(meta)
        if self._thread is not None:
            try:
                self._q.put(self._STOP, timeout=timeout)
            except queue.Full:
                ok = False
            self._thread.join(timeout)
            ok = ok and not self._thread.is_alive()
            self._thread = self._q = None
        return ok

    # ---- the work (the writer thread, or the caller without one) ---------------------------------------------
    def _do(self, job):
        if self._q is not None:
            try:
                self._q.put_nowait(job)
            except queue.Full:               # a disk that does not answer: the log stops, the stack goes on
                if not self.failed:
                    log.warning("driver log stopped: the writer is not keeping up")
                self.failed = True
        else:
            self._work(job)

    def _run(self, q):
        while True:
            job = q.get()
            if job is self._STOP:
                return
            self._work(job)

    def _work(self, job):
        if self.failed:
            return
        try:
            what, d = job[0], job[1]
            if what == "write":
                for fn, text, gz in job[2]:
                    data = text.encode()
                    if gz:
                        data = gzip.compress(data, compresslevel=self.cfg["level"], mtime=0)
                    with open(os.path.join(d, fn), "ab") as f:
                        f.write(data)
                        f.flush()
                        try:
                            os.fsync(f.fileno())
                        except OSError:
                            pass
                    self.written["bytes"] += len(data)
            elif what == "meta":
                _write_json(os.path.join(d, "meta.json"), job[2])
            elif what == "rename":
                os.rename(d, job[2])
            elif what == "prune":
                self.prune()
        except (OSError, ValueError) as e:
            if not self.failed:
                log.warning("driver log stopped (%s): %s", job[0], e)
            self.failed = True

    # ---- retention -----------------------------------------------------------------------------------------
    def prune(self):
        """Delete the oldest drives while the log exceeds `max_mb` (never the current one)."""
        base = self.cfg["dir"]
        try:
            drives = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
        except OSError:
            return []
        sizes = {d: dir_bytes(os.path.join(base, d)) for d in drives}
        limit = float(self.cfg["max_mb"]) * 1e6
        cur = os.path.basename(self.dir) if self.dir else None
        gone = []
        for d in drives:
            if sum(sizes.values()) <= limit:
                break
            if d == cur:
                continue
            shutil.rmtree(os.path.join(base, d), ignore_errors=True)
            log.info("driver log: removed the oldest drive %s (%.1f MB)", d, sizes[d] / 1e6)
            sizes[d] = 0
            gone.append(d)
        return gone

    def status(self):
        return dict(self.written, dir=self.dir, failed=self.failed)
