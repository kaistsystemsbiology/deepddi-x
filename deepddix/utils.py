from __future__ import annotations
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path




def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.writing')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def new_directory(path):
    path = Path(path).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def code_hashes():
    files = {p.name:sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    files['prepare_data.py'] = sha256(Path(__file__).resolve().parent.parent / 'prepare_data.py')
    return files


def environment():
    import importlib.metadata
    versions = {}
    for name in ['torch','rdkit','numpy','pandas','scikit-learn','scipy']:
        try:versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name] = None
    return {'python':sys.version, 'platform':platform.platform(), 'packages':versions,
            'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES')}


def verify_split(prepared, split):
    prepared, split = Path(prepared), Path(split)
    m = read_json(split/'manifest.json')
    for filename, expected in m['prepared_file_hashes'].items():
        if sha256(prepared/filename) != expected:
            raise ValueError('Prepared input changed since split: ' + filename)
    for filename, expected in m['indices_hashes'].items():
        if sha256(split/filename) != expected:
            raise ValueError('Split index changed: ' + filename)
    return m


def verify_features(prepared, split, features):
    split_manifest = verify_split(prepared, split)
    features = Path(features)
    m = read_json(features/'manifest.json')
    if m.get('schema_version')!='deepddix.features.v2':
        raise ValueError('v2 training requires newly prepared direction-aware v2 features; old caches cannot be resumed')
    if len(m.get('symmetric_type_mask',[]))!=len(m.get('label_ids',[])) or not m.get('label_ids'):
        raise ValueError('Feature manifest lacks the reviewed per-label symmetry definition')
    if m['split_manifest_sha256'] != sha256(Path(split)/'manifest.json'):
        raise ValueError('Feature cache belongs to a different split')
    if m['prepared_file_hashes'] != split_manifest['prepared_file_hashes']:
        raise ValueError('Feature source mismatch')
    for filename, expected in m['files'].items():
        if sha256(features/filename) != expected:
            raise ValueError('Feature cache changed: ' + filename)
    return m




def protocol_name(root, plan=None):

    root = Path(root)
    if plan is None:
        path = root / "experiment_plan.json"
        plan = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    elif isinstance(plan, (str, Path)):
        plan = json.loads(Path(plan).read_text(encoding="utf-8"))
    if not isinstance(plan, dict):
        raise ValueError("Experiment plan must be a JSON object")
    protocol = plan.get("data_protocol", {})
    if not isinstance(protocol, dict):
        raise ValueError("data_protocol must be a JSON object")
    name = protocol.get("split_subdir", "pair")
    if name != "pair":
        raise ValueError("The public main model requires the pair split")
    return name


def input_paths(root, plan=None):

    root = Path(root)
    name = protocol_name(root, plan)
    return root / "prepared", root / "splits" / name, root / "features" / name




class ResourceBlocked(RuntimeError):
    pass


def number(value):
    text = value.strip()
    if text in {"N/A", "[N/A]", "Not Supported", "[Not Supported]", ""}:
        return None
    return float(text)


def parse_snapshot(gpu_text, process_text):
    gpus, processes = [], []
    for row in csv.reader(io.StringIO(gpu_text)):
        if not row or not any(cell.strip() for cell in row):
            continue
        if len(row) != 7:
            raise ResourceBlocked("Unexpected nvidia-smi GPU columns: expected 7")
        index, uuid, name, total, used, util, mig = [cell.strip() for cell in row]
        if not re.fullmatch(r"GPU-[A-Za-z0-9-]+", uuid):
            raise ResourceBlocked("Unrecognized physical GPU UUID")
        gpus.append({"index": int(index), "uuid": uuid, "name": name,
                     "memory_total_mib": number(total), "memory_used_mib": number(used),
                     "utilization_percent": number(util), "mig_mode": mig})
    for row in csv.reader(io.StringIO(process_text)):
        if not row or not any(cell.strip() for cell in row):
            continue
        if len(row) == 1 and row[0].strip().lower() == "no running processes found":
            continue
        if len(row) != 4:
            raise ResourceBlocked("Unexpected nvidia-smi compute-process columns: expected 4")
        uuid, pid, name, used = [cell.strip() for cell in row]
        processes.append({"gpu_uuid": uuid, "pid": int(pid), "process_name": name,
                          "used_gpu_memory_mib": number(used)})
    uuids = {g["uuid"] for g in gpus}
    return {"gpus": gpus, "compute_processes": processes,
            "unmapped_compute_processes": [p for p in processes if p["gpu_uuid"] not in uuids],
            "raw_gpu_query": gpu_text, "raw_compute_query": process_text}


def query_snapshot(executable="nvidia-smi"):
    program = shutil.which(executable)
    if not program:
        raise ResourceBlocked("nvidia-smi is unavailable; no GPU job was started")
    def query(fields, kind):
        argv = [program, "--query-" + kind + "=" + fields, "--format=csv,noheader,nounits"]
        result = subprocess.run(argv, text=True, capture_output=True, timeout=15, check=False)
        if result.returncode:
            raise ResourceBlocked("Read-only nvidia-smi query failed: " + result.stderr.strip() + result.stdout.strip())
        return result.stdout
    gpu_text = query("index,uuid,name,memory.total,memory.used,utilization.gpu,mig.mode.current", "gpu")
    process_text = query("gpu_uuid,pid,process_name,used_gpu_memory", "compute-apps")
    return parse_snapshot(gpu_text, process_text)


def visible_uuids(gpus, cuda_visible_devices):

    if cuda_visible_devices is None:
        return {g["uuid"] for g in gpus}
    tokens = [t.strip() for t in cuda_visible_devices.split(",") if t.strip()]
    if not tokens or tokens == ["-1"]:
        return set()
    result = set()
    for token in tokens:
        matches = [g for g in gpus if str(g["index"]) == token or g["uuid"].startswith(token)]
        if len(matches) != 1:
            raise ResourceBlocked("Cannot safely resolve existing CUDA_VISIBLE_DEVICES token: " + token)
        result.add(matches[0]["uuid"])
    return result




def atomic_json(path, value):
    if not path:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing." + str(os.getpid()))
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class CooperativeGovernor:


    def __init__(self, uuid, status_path=None, stop_file=None, *, high=80., low=70.,
                 reserve_fraction=.20, reserve_mib=2048., interval=2.,
                 query=None, clock=None, sleep=None):
        if not 0 <= low < high <= 100:
            raise ValueError("Governor utilization limits must satisfy 0 <= low < high <= 100")
        if not .05 <= reserve_fraction <= .5 or reserve_mib < 1024 or interval <= 0:
            raise ValueError("Invalid governor reserve or sampling interval")
        self.uuid = uuid
        self.status_path = status_path
        self.stop_file = Path(stop_file) if stop_file else None
        self.high, self.low = float(high), float(low)
        self.reserve_fraction, self.reserve_mib = float(reserve_fraction), float(reserve_mib)
        self.interval = float(interval)
        self.query = query or query_snapshot
        self.clock = clock or time.monotonic
        self.sleep = sleep or time.sleep
        self.next_check = -math.inf
        self.cooling = False
        self.cumulative_wait = 0.

    def _stop(self, callback):
        if callback:
            callback()
        if self.stop_file and self.stop_file.exists():
            raise KeyboardInterrupt("Cooperative stop requested; the preceding durable checkpoint is resumable")

    def wait(self, stop_check=None):
        self._stop(stop_check)
        if self.clock() < self.next_check and not self.cooling:
            return 0.
        began = self.clock()
        waited = 0.
        while True:
            self._stop(stop_check)
            reason = None
            utilization = free = reserve = None
            try:
                snapshot = self.query()
                matches = [g for g in snapshot["gpus"] if g["uuid"] == self.uuid]
                if len(matches) != 1:
                    raise RuntimeError("The assigned GPU UUID is absent from nvidia-smi")
                gpu = matches[0]
                utilization = gpu["utilization_percent"]
                total, used = gpu["memory_total_mib"], gpu["memory_used_mib"]
                if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                       for v in (utilization, total, used)):
                    raise RuntimeError("Missing or nonfinite GPU resource measurements")
                if not 0 <= utilization <= 100 or not 0 <= used <= total or total <= 0:
                    raise RuntimeError("Invalid GPU resource measurements")
                free = total - used
                reserve = max(self.reserve_fraction * total, self.reserve_mib)
                limit = self.low if self.cooling else self.high
                if free < reserve:
                    reason = "free_memory_below_reserved_headroom"
                elif utilization > limit:
                    reason = "aggregate_utilization_above_resume_limit" if self.cooling else "aggregate_utilization_above_target"
            except Exception as exc:
                reason = "resource_query_failed: " + str(exc)
                utilization = free = reserve = None
            self.cooling = reason is not None
            record = {
                "schema_version": "deepddix.cooperative_gpu_governor.v1",
                "pid": os.getpid(), "gpu_uuid": self.uuid,
                "status": "cooling_down" if self.cooling else "working",
                "reason": reason, "utilization_percent": utilization,
                "free_memory_mib": free, "reserved_headroom_mib": reserve,
                "pause_above_percent": self.high, "resume_at_or_below_percent": self.low,
                "current_wait_seconds": max(0., self.clock() - began),
                "cumulative_wait_seconds": self.cumulative_wait,
                "updated_at_unix": time.time(),
                "global_or_instantaneous_hard_limit": False,
            }
            atomic_json(self.status_path, record)
            if not self.cooling:
                self.next_check = self.clock() + self.interval
                return waited
            interval_start = self.clock()

            while self.clock() - interval_start < self.interval:
                self._stop(stop_check)
                remaining = self.interval - (self.clock() - interval_start)
                if remaining > 0:
                    before = self.clock()
                    self.sleep(min(.25, remaining))
                    delta = max(0., self.clock() - before)
                    self.cumulative_wait += delta
                    waited += delta


_INSTANCE = None
_INSTANCE_PID = None


def cooperative_wait(device, stop_check=None):

    global _INSTANCE, _INSTANCE_PID
    if stop_check:
        stop_check()
    if getattr(device, "type", str(device).split(":")[0]) != "cuda":
        return 0.
    uuid = os.environ.get("DEEPDDIX_GPU_UUID")
    if not uuid:
        return 0.
    if _INSTANCE is None or _INSTANCE_PID != os.getpid():
        _INSTANCE = CooperativeGovernor(
            uuid, os.environ.get("DEEPDDIX_GOVERNOR_STATUS"), os.environ.get("DEEPDDIX_STOP_FILE"),
            high=float(os.environ.get("DEEPDDIX_UTIL_HIGH", "80")),
            low=float(os.environ.get("DEEPDDIX_UTIL_LOW", "70")),
        )
        _INSTANCE_PID = os.getpid()
    return _INSTANCE.wait(stop_check)
