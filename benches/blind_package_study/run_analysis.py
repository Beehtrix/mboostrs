"""Bounded Python workbench for one blind analysis arm."""
import fcntl
import json
import os
import runpy
import sys
import time
from pathlib import Path


class PackageBoundary:
    def find_spec(self, fullname, _path=None, _target=None):
        if fullname.split('.')[0] in blocked:
            raise ModuleNotFoundError(f"{fullname} is unavailable in this arm", name=fullname)


workspace = Path(__file__).resolve().parent
blocked = {"mboostrs", "onceover", "onceover_kumo"} if workspace.name == "stock" else {"onceover_kumo"}
script = Path(sys.argv[1]).resolve()
if script.parent != workspace or script.suffix != ".py" or script.name == Path(__file__).name:
    raise SystemExit("give one Python script inside the assigned workspace")
with (workspace / "calls.jsonl").open("a+") as log:
    fcntl.flock(log, fcntl.LOCK_EX)
    log.seek(0)
    records = list(log)
    if len(records) >= 8:
        raise SystemExit("analysis budget exhausted")
    start = time.perf_counter()
    os.chdir(workspace)
    sys.path.insert(0, str(workspace))
    sys.meta_path.insert(0, PackageBoundary())
    sys.argv = sys.argv[1:]
    status = "ok"
    try:
        runpy.run_path(str(script), run_name="__main__")
    except BaseException:
        status = "error"
        raise
    finally:
        log.write(json.dumps(dict(script=script.name, status=status, seconds=time.perf_counter()-start,
                                  loaded=[p for p in ("mboostrs", "onceover") if p in sys.modules])) + "\n")
