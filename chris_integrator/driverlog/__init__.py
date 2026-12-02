"""The driver log: how the car's driver drives, one compact table per drive (docs/DRIVER_LOG.md).

    schema.py    the columns (name, type, unit, source, meaning), the enum code tables, the format version
    sampler.py   one row from the newest message of every topic: no I/O, no clock of its own
    writer.py    a drive's files (`samples.csv.gz`, `pos.csv.gz`, `events.jsonl`, `meta.json`), retention, repair
    load.py      reading a drive back (standard library; numpy only where asked for)

The plug-in that runs it inside the stack is `chris_integrator/plugins/driverlog.py`; the converter of recorder
sessions is `tools/driverlog_convert.py`."""
from .schema import COLUMNS, ENUMS, FORMAT, POS_COLUMNS, VERSION, describe    # noqa: F401
