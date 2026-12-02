"""Reading a drive of the driver log back (docs/DRIVER_LOG.md). Nothing here is needed to read one:

    pandas.read_csv(DRIVE + "/samples.csv.gz")                              # a DataFrame, empty cells NaN
    numpy.genfromtxt(DRIVE + "/samples.csv.gz", delimiter=",", names=True)  # a structured array

This module is the same with the standard library, tolerant of a drive that was not closed, and with the enum
codes turned back into their labels on request.

    from chris_integrator.driverlog.load import load, drives
    d = load(DRIVE)                 # {"meta", "schema", "columns": {name: [values]}, "events": [...], "pos": ...}
    a = load(DRIVE, numpy=True)     # columns as float64 arrays (NaN = empty)
"""
import csv
import io
import json
import os
import zlib


def read_text(path):
    """The text of a `.csv.gz` (or plain) file: every complete gzip member, a torn last one left out."""
    with open(path, "rb") as f:
        data = f.read()
    if not path.endswith(".gz"):
        return data.decode()
    out = []
    pos = 0
    while pos < len(data):
        d = zlib.decompressobj(31)
        try:
            chunk = d.decompress(data[pos:])
        except zlib.error:
            break
        if not d.eof:
            break
        out.append(chunk)
        pos = len(data) - len(d.unused_data)
    return b"".join(out).decode()


def read_table(path, numpy=False):
    """{column: [float or None, ...]} of a table file (or float64 arrays with NaN when `numpy`)."""
    rows = csv.reader(io.StringIO(read_text(path)))
    try:
        names = next(rows)
    except StopIteration:
        return {}
    cols = {n: [] for n in names}
    lists = [cols[n] for n in names]
    for row in rows:
        if len(row) != len(names):
            continue
        for lst, v in zip(lists, row):
            lst.append(float(v) if v else None)
    if numpy:
        import numpy as np
        return {n: np.array([np.nan if v is None else v for v in c], dtype=float) for n, c in cols.items()}
    return cols


def load(drive, numpy=False, labels=False):
    """One drive directory. `labels`: enum columns as their labels (lists only, not with `numpy`)."""
    with open(os.path.join(drive, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(drive, "schema.json")) as f:
        schema = json.load(f)
    cols = read_table(os.path.join(drive, "samples.csv.gz"), numpy)
    if labels and not numpy:
        enums = schema["enums"]
        for c in schema["columns"]:
            if c["type"].startswith("e:") and c["name"] in cols:
                table = enums[c["type"][2:]]
                cols[c["name"]] = [None if v is None else table[int(v)] for v in cols[c["name"]]]
    events = []
    ep = os.path.join(drive, "events.jsonl")
    if os.path.exists(ep):
        with open(ep) as f:
            for ln in f:
                try:
                    events.append(json.loads(ln))
                except ValueError:
                    pass
    pp = os.path.join(drive, "pos.csv.gz")
    pos = read_table(pp, numpy) if os.path.exists(pp) else None
    return {"meta": meta, "schema": schema, "columns": cols, "events": events, "pos": pos}


def drives(base):
    """The drive directories under `base`, oldest first."""
    try:
        return [os.path.join(base, d) for d in sorted(os.listdir(base))
                if os.path.isfile(os.path.join(base, d, "meta.json"))]
    except OSError:
        return []
