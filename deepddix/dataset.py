from __future__ import annotations
import contextlib
import copy
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import signal
import sqlite3
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd
from prepare_data import normalize_semantics
from .utils import read_json, save_json, sha256, utc_now




class PreparationInterrupted(InterruptedError):
    pass


@contextmanager
def cooperative_signals():

    handlers = {}

    def stop(signum, frame):
        raise PreparationInterrupted("Preparation interrupted by " + signal.Signals(signum).name)

    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            handlers[signum] = signal.signal(signum, stop)
        yield
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


class PreparationProgress:


    def __init__(self, path, *, interval_seconds=5.0, minimum_eta_seconds=5.0,
                 clock=time.monotonic, emit=print):
        self.path = Path(path)
        self.interval = float(interval_seconds)
        self.minimum_eta_seconds = float(minimum_eta_seconds)
        self.clock = clock
        self.emit = emit
        self.began = clock()
        self.phase_began = self.began
        self.last_write = float("-inf")
        self.state = {
            "schema_version": "deepddix.preparation.progress.v1",
            "status": "running", "started_at_utc": self.utc(),
            "stage": "initializing", "stage_label": "Initializing preparation",
            "completed_units": 0, "total_units": None, "unit": "operations",
            "counters": {}, "progress_scope": "Current preparation phase only",
            "completed_phases": [], "overall_fraction": None,
            "overall_eta_seconds": None,
            "input_read_scope": "Buffered input byte position; not completed semantic processing",
            "restart_policy": "Incomplete data preparation restarts this stage; completed training checkpoints are separate",
        }

    @staticmethod
    def utc():
        return datetime.now(timezone.utc).isoformat()

    def phase(self, stage, label, *, unit, total=None, scope=None):
        if self.state["stage"] != "initializing":
            self.update(force=True)
            self.state["completed_phases"].append({
                key: self.state.get(key) for key in
                ("stage", "stage_label", "completed_units", "total_units", "unit", "phase_elapsed_seconds")
            })
        self.phase_began = self.clock()
        self.state.update(stage=stage, stage_label=label, completed_units=0,
                          total_units=total, unit=unit, counters={},
                          progress_scope=scope or "Current phase only; counts include all processed records, including exclusions")
        for key in ("input_bytes_read", "input_bytes_total", "input_read_fraction", "current_file"):
            self.state.pop(key, None)
        self.update(force=True)

    def update(self, completed=None, *, counters=None, force=False, **details):
        if completed is not None:
            self.state["completed_units"] = completed
        if counters is not None:
            self.state["counters"] = dict(counters)
        self.state.update(details)
        observed = self.clock()
        if not force and observed - self.last_write < self.interval:
            return
        elapsed = max(0.0, observed - self.phase_began)
        completed = self.state["completed_units"]
        total = self.state["total_units"]
        measured_total = total is not None and total > 0 and 0 <= completed <= total
        rate = completed / elapsed if completed > 0 and elapsed > 0 else None
        eta = None
        if measured_total and completed == total:
            eta = 0.0
        elif measured_total and rate and elapsed >= self.minimum_eta_seconds:
            eta = (total - completed) / rate
        byte_total = self.state.get("input_bytes_total")
        if byte_total:
            self.state["input_read_fraction"] = min(1.0, max(0.0, self.state.get("input_bytes_read", 0) / byte_total))
        self.state.update(updated_at_utc=self.utc(), elapsed_seconds=max(0.0, observed - self.began),
                          phase_elapsed_seconds=elapsed,
                          progress_fraction=completed / total if measured_total else None,
                          throughput_per_second=rate, phase_eta_seconds=eta)
        temporary = self.path.with_name(self.path.name + ".writing." + str(os.getpid()))
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(self.state, stream, ensure_ascii=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
        os.replace(temporary, self.path)
        self.last_write = observed
        denominator = str(total) if total is not None else "unknown"
        suffix = " ETA=" + str(round(eta, 1)) + "s" if eta is not None else " ETA=awaiting_measurement"
        self.emit("PREPARATION status=" + self.state["status"] + " phase=" + self.state["stage"]
                  + " count=" + str(completed) + "/" + denominator + " " + self.state["unit"]
                  + " elapsed=" + str(round(self.state["elapsed_seconds"], 1)) + "s" + suffix,
                  flush=True)

    def finish(self, status, error=None):
        self.state["status"] = status
        if error is not None:
            self.state["error"] = {"type": type(error).__name__, "message": str(error)}
        self.update(force=True)




SYMMETRIC_TYPE_IDS = ()
DIRECTIONAL_TYPE_IDS = ()
symmetric_type_ids = SYMMETRIC_TYPE_IDS


def semantics_path():
    raise ValueError("An explicit locally generated ontology is required")


def _rules():
    raise ValueError("Use explicit dynamic semantic rules")


def load_semantics(ontology_path=None):
    if ontology_path is None:
        raise ValueError("An explicit locally generated ontology is required")
    from prepare_data import normalize_semantics
    return normalize_semantics(ontology_path)


def canonical_event_key(label_id, drug1_id, drug2_id, *, rules=None):





    label = int(label_id)
    try:
        rule = (_rules() if rules is None else rules)["labels"][str(label)]
    except KeyError as exc:
        raise ValueError("Unknown annotation ID") from exc
    a, b = str(drug1_id), str(drug2_id)
    if not a or not b or a == b:
        raise ValueError("Semantic events require two distinct resolved molecule IDs")
    pair = tuple(sorted((a, b)))
    if rule["symmetric"]:
        role = ("symmetric",)
    else:
        ids = {1: a, 2: b}
        role = ("directed", ids[rule["source_role"]], ids[rule["target_role"]])
    return pair, rule["relation_type"], role


def event_key_text(label_id, drug1_id, drug2_id, *, rules=None):
    return json.dumps(canonical_event_key(label_id, drug1_id, drug2_id, rules=rules), ensure_ascii=False, separators=(",", ":"))


def render_sentence(label_id, drug1_name, drug2_name, *, rules=None):
    sentence = (_rules() if rules is None else rules)["labels"][str(int(label_id))]["sentence"]
    return sentence.replace("#Drug1", str(drug1_name)).replace("#Drug2", str(drug2_name))


def summarize_annotations(annotations, source_record_count=None, *, rules=None):





    rules = _rules() if rules is None else rules
    symmetric_ids = set(rules['symmetric_type_ids'])
    ordered = set(); events = set(); pairs = set(); ordered_pairs = set()
    observed = set(); sym_ordered = set(); sym_events = set(); n = 0
    for a, b, label in annotations:
        label = int(label); a, b = str(a), str(b); n += 1
        key = canonical_event_key(label, a, b, rules=rules)
        ordered.add((a, b, label)); events.add(key); pairs.add(tuple(sorted((a, b))))
        ordered_pairs.add((a, b)); observed.add(label)
        if label in symmetric_ids:
            sym_ordered.add((a, b, label)); sym_events.add(key)
    return {"ontology_annotation_id_count": len(rules['labels']),
            "source_record_count": source_record_count,
            "supplied_positive_annotation_records": n,
            "observed_annotation_id_count": len(observed), "observed_annotation_ids": sorted(observed),
            "unique_unordered_type_pairs": len(pairs), "unique_ordered_type_pairs": len(ordered_pairs),
            "unique_ordered_positive_annotations": len(ordered),
            "exact_duplicate_annotation_records_removed": n - len(ordered),
            "unique_semantic_events": len(events), "unique_symmetric_semantic_events": len(sym_events),
            "unique_directed_semantic_events": len(events) - len(sym_events),
            "symmetric_AB_BA_ordered_duplicates_removed": len(sym_ordered) - len(sym_events),
            "scope": "Conservative full-statement annotation events; not independent mechanisms or verified clinical occurrences."}


def semantic_audit(prepared, output):
    from types import SimpleNamespace
    args = SimpleNamespace(prepared=Path(prepared), output=Path(output))
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite semantic audit")
    rules = load_semantics(args.prepared / "label_ontology.tsv")
    def annotations():
        with gzip.open(args.prepared / "pairs.csv.gz", "rt", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if int(row["type_mask"]):
                    for label in row["type_ids"].split(";"):
                        if label:
                            yield row["drug_a"], row["drug_b"], int(label)
    result = summarize_annotations(annotations(), rules=rules)
    result.update(prepared_pairs_sha256=sha256(args.prepared / "pairs.csv.gz"),
                  ontology_sha256=rules["ontology_sha256"], semantics_sha256=sha256(args.prepared / 'type_semantics.json'),
                  raw_XML_source_record_count_not_inferred_from_prepared_rows=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))




DEFAULT_XML = "data/drugbank/full_database_5113.xml"
DEFAULT_DDINTER = "data/ddinter"
DEFAULT_COLUMNS = {
    "a_id": "DDInterID_A", "a_name": "Drug_A",
    "b_id": "DDInterID_B", "b_name": "Drug_B", "level": "Level",
    "a_dbid": None, "b_dbid": None,
}
LEVELS = {"minor": 0, "moderate": 1, "major": 2}
DB_ID = re.compile(r"DB\d{5,}")


def sha256_file(path, progress=None, byte_offset=0):
    h = hashlib.sha256()
    count = 0
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
            count += len(block)
            if progress is not None:
                progress.update(byte_offset + count, current_file=Path(path).name)
    return h.hexdigest()


def norm(value):

    return " ".join(unicodedata.normalize("NFKC", value or "").casefold().split())


def local(tag):
    return tag.rsplit("}", 1)[-1]


def child_text(element, name):
    for child in element:
        if local(child.tag) == name:
            return "".join(child.itertext()).strip()
    return ""


def primary_id(element):
    ids = [x for x in element if local(x.tag) == "drugbank-id"]
    primary = [x for x in ids if x.attrib.get("primary", "").lower() == "true"]

    if len(primary) != 1:
        raise ValueError("A drug record lacks one explicit primary DrugBank ID")
    value = "".join(primary[0].itertext()).strip()
    if not DB_ID.fullmatch(value):
        raise ValueError("Noncanonical primary DrugBank ID: " + value)
    return value


def iter_xml_drugs(path, metadata=None, progress=None):

    root = None
    depth = 0
    byte_total = Path(path).stat().st_size
    with Path(path).open("rb") as stream:
        for event_index, (event, element) in enumerate(ET.iterparse(stream, events=("start", "end")), 1):
            if progress is not None and event_index % 256 == 0:
                progress.update(input_bytes_read=stream.tell(), input_bytes_total=byte_total)
            if event == "start":
                depth += 1
                if root is None:
                    root = element
                    if local(root.tag) != "drugbank":
                        raise ValueError("Expected a legacy DrugBank XML root named drugbank")
                    if metadata is not None:
                        metadata.update({"root_tag": root.tag, "root_attributes": dict(root.attrib)})
                continue
            if depth == 2 and local(element.tag) == "drug":
                yield element
                element.clear()
                root.clear()
                if progress is not None:
                    progress.update(input_bytes_read=stream.tell(), input_bytes_total=byte_total)
            depth -= 1
        if progress is not None:
            progress.update(input_bytes_read=stream.tell(), input_bytes_total=byte_total, force=True)


@dataclass
class Drug:
    drugbank_id: str
    name: str
    names: set[str]
    canonical_smiles: str | None
    structure_key: str | None
    mol_id: str | None


def canonicalize_smiles(smiles, Chem):
    from rdkit import rdBase

    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("RDKit cannot parse a nonempty molecular graph")

    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def load_ontology(path):

    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not {"type", "sentence"}.issubset(reader.fieldnames or []):
            raise ValueError("Ontology must be the original tab-separated type/sentence file")
        templates = {}
        for row in reader:
            label = int(row["type"])
            sentence = norm(row["sentence"])
            if label in templates or "#drug1" not in sentence or "#drug2" not in sentence:
                raise ValueError("Duplicate label ID or missing role placeholders in ontology")
            templates[label] = sentence
    sidecar = Path(path).with_name('type_semantics.json')
    dynamic = sidecar.is_file() and json.loads(sidecar.read_text()).get('schema_version') == 'deepddix.dynamic_type_rebuild.v1'
    expected = set(range(len(templates))) if dynamic else set(range(1, 114))
    if set(templates) != expected:
        raise ValueError('Ontology IDs do not match their declared legacy or rebuilt index schema')
    index = defaultdict(set)
    for label, sentence in templates.items():
        index[sentence].add(label)
    return templates, dict(index)


def match_description(description, names_a, names_b, template_index):





    text = norm(description)
    if not text or "#drug1" in text or "#drug2" in text:
        return [], "empty_or_literal_placeholder_description"
    roles = defaultdict(set)


    for role, names in ((1, names_a), (2, names_b)):
        for value in names:
            name = norm(value)
            if name and name in text:
                roles[name].add(role)
    if not roles:
        return [], "drug_names_not_found"
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(
        re.escape(x) for x in sorted(roles, key=lambda x: (-len(x), x))
    ) + r")(?!\w)")
    found = set()
    ambiguous_name = False

    def substitute(match):
        nonlocal ambiguous_name
        candidates = roles[match.group(0)]
        if len(candidates) != 1:
            ambiguous_name = True
            return match.group(0)
        role = next(iter(candidates))
        found.add(role)
        return "#drug" + str(role)

    replaced = pattern.sub(substitute, text)
    if ambiguous_name:
        return [], "ambiguous_name_roles"
    if found != {1, 2}:
        return [], "both_drug_names_not_found"
    reverse = replaced.replace("#drug1", "#temporary_role").replace(
        "#drug2", "#drug1").replace("#temporary_role", "#drug2")
    candidates = sorted({(1, x) for x in template_index.get(replaced, ())} |
                        {(-1, x) for x in template_index.get(reverse, ())})
    if not candidates:
        return [], "unmatched_full_template"
    if len(candidates) != 1:
        return candidates, "ambiguous_template_or_orientation"
    return candidates, "matched"


class Review:

    def __init__(self, path):
        path.mkdir(mode=0o700)
        self.path = path
        self.handles = {}
        self.counts = Counter()

    def add(self, category, payload):
        if category not in self.handles:
            target = self.path / (category + ".jsonl")
            self.handles[category] = target.open("x", encoding="utf-8")
            target.chmod(0o600)
        self.handles[category].write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.counts[category] += 1

    def close(self):
        for handle in self.handles.values():
            handle.close()


def read_drugs(xml_path, Chem, review, counts, progress=None):
    drugs = {}
    metadata = {}
    for element in iter_xml_drugs(xml_path, metadata, progress):
        dbid = primary_id(element)
        if dbid in drugs:
            raise ValueError("Duplicate primary drug record: " + dbid)
        counts["drugbank_drug_records"] += 1
        name = child_text(element, "name")
        names = {norm(name)} if norm(name) else set()
        smiles_values = set()
        for container in element:
            if local(container.tag) == "synonyms":
                names.update(norm("".join(x.itertext())) for x in container
                             if local(x.tag) == "synonym" and norm("".join(x.itertext())))
            if local(container.tag) == "calculated-properties":
                for prop in container:
                    if local(prop.tag) == "property" and norm(child_text(prop, "kind")) == "smiles":
                        value = child_text(prop, "value")
                        if value:
                            smiles_values.add(value)
        canonical = set()
        invalid = []
        for value in sorted(smiles_values):
            try:
                canonical.add(canonicalize_smiles(value, Chem))
            except (ValueError, RuntimeError) as exc:
                invalid.append(str(exc))
        if not smiles_values:
            reason = "missing_smiles"
        elif invalid:
            reason = "invalid_smiles"
        elif len(canonical) != 1:
            reason = "conflicting_smiles"
        else:
            reason = None
        if reason:
            counts["drugbank_" + reason] += 1
            review.add("structure_review", {"drugbank_id": dbid, "name": name,
                       "reason": reason, "smiles_values": sorted(smiles_values), "errors": invalid})
            canonical_smiles = key = mol_id = None
        else:
            canonical_smiles = next(iter(canonical))
            key = hashlib.sha256(canonical_smiles.encode()).hexdigest()
            mol_id = "M" + key[:24]
        drugs[dbid] = Drug(dbid, name, names, canonical_smiles, key, mol_id)
        if progress is not None:
            progress.update(counts["drugbank_drug_records"], counters=counts)
    if not drugs:
        raise ValueError("No top-level DrugBank drug records were parsed")
    molecules = {}
    name_index = defaultdict(set)
    for drug in drugs.values():
        for name in drug.names:
            name_index[name].add(drug.drugbank_id)
        if drug.mol_id:
            item = molecules.setdefault(drug.mol_id, {"canonical_smiles": drug.canonical_smiles,
                     "structure_key": drug.structure_key, "drugbank_ids": set()})
            if item["structure_key"] != drug.structure_key:
                raise ValueError("Truncated molecule-ID hash collision")
            item["drugbank_ids"].add(drug.drugbank_id)
    counts["drugbank_structured_drugs"] = sum(d.mol_id is not None for d in drugs.values())
    counts["canonical_molecules"] = len(molecules)
    counts["same_structure_alias_drug_records_merged"] = counts["drugbank_structured_drugs"] - len(molecules)
    return drugs, molecules, dict(name_index), metadata


def pair_group(a, b):
    return "|".join(sorted((a, b)))


def row_id(a, b):
    return "R" + hashlib.sha256((a + "|" + b).encode()).hexdigest()[:24]


def read_crosswalk(path):
    if path is None:
        return {}
    path = Path(path)
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    mapping = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if not {"ddinter_id", "drugbank_id"}.issubset(reader.fieldnames or []):
            raise ValueError("Crosswalk requires ddinter_id and drugbank_id columns")
        for number, row in enumerate(reader, 2):
            source_id, dbid = row["ddinter_id"].strip(), row["drugbank_id"].strip()
            if not source_id or not DB_ID.fullmatch(dbid):
                raise ValueError(f"Malformed explicit crosswalk row {number}")
            mapping[source_id].add(dbid)
    return dict(mapping)


def resolve_endpoint(endpoint, drugs, name_index, crosswalk):
    source_id, source_name, explicit_id = endpoint
    named_dbids = name_index.get(norm(source_name), set())
    explicit_ids = set(crosswalk.get(source_id, ()))
    method = "manual_crosswalk" if explicit_ids else None
    for value in (explicit_id, source_id if DB_ID.fullmatch(source_id) else ""):
        if value:
            if not DB_ID.fullmatch(value):
                return None, "invalid_explicit_drugbank_id", []
            explicit_ids.add(value)
            method = method or "explicit_drugbank_id"
    if not explicit_ids and DB_ID.fullmatch(source_name):
        explicit_ids.add(source_name)
        method = "explicit_drugbank_id_in_name_field"
    candidates = explicit_ids or set(named_dbids)
    if not candidates:
        return None, "unmatched_name", []
    if any(x not in drugs for x in candidates):
        return None, "explicit_id_not_in_xml", sorted(candidates)
    candidate_mols = {drugs[x].mol_id for x in candidates}
    if None in candidate_mols:
        return None, "candidate_missing_structure", sorted(candidates)
    if len(candidate_mols) != 1:
        return None, "ambiguous_identity", sorted(candidates)
    mol_id = next(iter(candidate_mols))
    if explicit_ids and named_dbids:
        named_mols = {drugs[x].mol_id for x in named_dbids}
        if mol_id not in named_mols:
            return None, "explicit_id_name_conflict", sorted(candidates | set(named_dbids))
    return mol_id, method or "exact_normalized_name", sorted(candidates)


def gzip_text_writer(path):
    binary = Path(path).open("xb")
    zipped = gzip.GzipFile(filename="", mode="wb", fileobj=binary, mtime=0)

    return io.TextIOWrapper(zipped, encoding="utf-8", newline=""), binary


def _prepare(xml_path, ddinter_files, output, ontology_path, crosswalk_path,
             columns, csv_delimiter, claimed_version, Chem, rdkit_version, progress,
             type_bundle=None):
    templates, template_index = load_ontology(ontology_path)
    semantic_rules = load_semantics(ontology_path)
    symmetric_ids = set(semantic_rules['symmetric_type_ids'])
    review = Review(output / "review_local")
    counts = Counter()
    inputs = [("drugbank_xml", xml_path)] + [("ddinter_csv", path) for path in ddinter_files]
    inputs.append(("type_ontology", ontology_path))
    if type_bundle is not None:
        from prepare_data import source_inputs
        inputs.extend(source_inputs(type_bundle))
    if crosswalk_path:
        inputs.append(("manual_crosswalk", crosswalk_path))
    progress.phase("hashing_inputs", "Hashing input files", unit="bytes",
                   total=sum(path.stat().st_size for _, path in inputs),
                   scope="Bytes hashed across the selected input files; current phase only")
    source_files = []
    byte_offset = 0
    for file_index, (role, path) in enumerate(inputs, 1):
        size = path.stat().st_size
        source_files.append({"role": role, "path": str(path.resolve()),
                             "sha256": sha256_file(path, progress, byte_offset), "bytes": size})
        byte_offset += size
        progress.update(byte_offset, counters={"files_completed": file_index, "files_total": len(inputs)})
    if type_bundle is not None:
        xml_hash = next(record['sha256'] for record in source_files if record['role'] == 'drugbank_xml')
        if xml_hash != type_bundle['xml_sha256']:
            raise ValueError('Structure XML SHA256 differs from the authoritative raw type rebuild')
    connection = sqlite3.connect(str(output / "_build.sqlite"))
    connection.executescript("""
      CREATE TABLE type_labels(a TEXT,b TEXT,label INTEGER,g TEXT,PRIMARY KEY(a,b,label));
      CREATE TABLE source_type_annotations(a TEXT,b TEXT,label INTEGER,g TEXT,symmetric INTEGER,PRIMARY KEY(a,b,label));
      CREATE TABLE semantic_events(k TEXT PRIMARY KEY,g TEXT,symmetric INTEGER);
      CREATE TABLE type_quarantine(g TEXT,reason TEXT,PRIMARY KEY(g,reason));
      CREATE TABLE dd_records(k TEXT PRIMARY KEY,ep_a TEXT,ep_b TEXT,level TEXT,source TEXT,line INTEGER);
      CREATE TABLE severity_levels(g TEXT,a TEXT,b TEXT,level INTEGER,n INTEGER,PRIMARY KEY(g,level));
      CREATE TABLE pairs(a TEXT,b TEXT,types TEXT DEFAULT '',type_mask INTEGER DEFAULT 0,
                         severity INTEGER DEFAULT -1,severity_mask INTEGER DEFAULT 0,g TEXT,
                         type_directional_mask INTEGER DEFAULT 0,type_symmetric_mask INTEGER DEFAULT 0,PRIMARY KEY(a,b));
    """)
    trace, trace_binary = gzip_text_writer(output / "accepted_source_records.jsonl.gz")
    try:
        progress.phase("xml_structures", "Parsing XML drugs and molecular structures", unit="drug_records",
                       scope="Completed drug records; total is unknown on the first XML pass. Buffered bytes read are separate.")
        drugs, molecules, name_index, xml_metadata = read_drugs(xml_path, Chem, review, counts, progress)
        with (output / "molecules.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["mol_id", "canonical_smiles", "structure_key", "drugbank_ids"])
            for mol_id, item in sorted(molecules.items()):
                writer.writerow([mol_id, item["canonical_smiles"], item["structure_key"],
                                 ";".join(sorted(item["drugbank_ids"]))])
        if type_bundle is not None:
            from prepare_data import import_events
            import_events(type_bundle, drugs, connection, counts, review, trace, progress)
        else:

            progress.phase("xml_interactions", "Matching XML interactions and directional roles", unit="drug_records",
                           total=counts["drugbank_drug_records"],
                           scope="Completed XML drug records out of the measured first-pass total; per-drug work can vary")
            for drug_index, element in enumerate(iter_xml_drugs(xml_path, progress=progress), 1):
                progress.update(drug_index - 1, counters={"drug_records_seen": drug_index,
                                "xml_interaction_entries": counts["xml_interaction_entries"]})
                owner = primary_id(element)
                drug_a = drugs[owner]
                entry_index = 0
                for container in element:
                    if local(container.tag) == "structured-drug-interaction":
                        counts["structured_records_not_used"] += 1
                    if local(container.tag) in {"structured-drug-interactions", "structured-interactions"}:
                        counts["structured_records_not_used"] += len(container)
                    if local(container.tag) != "drug-interactions":
                        continue
                    for entry in container:
                        if local(entry.tag) != "drug-interaction":
                            continue
                        entry_index += 1
                        counts["xml_interaction_entries"] += 1
                        progress.update(drug_index - 1, counters={"drug_records_seen": drug_index,
                                        "xml_interaction_entries": counts["xml_interaction_entries"]})
                        partner = child_text(entry, "drugbank-id")
                        description = child_text(entry, "description")
                        detail = {"owner_id": owner, "partner_id": partner, "entry_index": entry_index,
                                  "description": description}
                        drug_b = drugs.get(partner)
                        if drug_b is None or drug_a.mol_id is None or drug_b.mol_id is None:
                            counts["xml_missing_identity_or_structure"] += 1
                            review.add("type_excluded", {**detail, "reason": "missing_identity_or_structure"})
                            continue
                        a, b = drug_a.mol_id, drug_b.mol_id
                        if a == b:
                            counts["xml_self_pairs_after_alias_merge"] += 1
                            review.add("type_excluded", {**detail, "reason": "same_canonical_structure"})
                            continue
                        partner_names = set(drug_b.names)
                        listed_name = norm(child_text(entry, "name"))
                        if listed_name:
                            partner_names.add(listed_name)
                        matches, reason = match_description(description, drug_a.names, partner_names, template_index)
                        if reason != "matched":
                            counts["xml_" + reason] += 1
                            connection.execute("INSERT OR IGNORE INTO type_quarantine VALUES (?,?)", (pair_group(a, b), reason))
                            review.add("type_unmatched_or_ambiguous", {**detail, "reason": reason, "candidate_matches": matches})
                            continue
                        orientation, label = matches[0]
                        if orientation == -1:
                            a, b = b, a
                            counts["xml_matched_reverse_role"] += 1
                        else:
                            counts["xml_matched_forward_role"] += 1
                        counts["xml_template_matched_entries"] += 1
                        template_a, template_b = a, b
                        is_symmetric = int(label in symmetric_ids)
                        connection.execute("INSERT OR IGNORE INTO source_type_annotations VALUES (?,?,?,?,?)",
                                           (a, b, label, pair_group(a, b), is_symmetric))
                        event_text = event_key_text(label, a, b)
                        connection.execute("INSERT OR IGNORE INTO semantic_events VALUES (?,?,?)",
                                           (event_text, pair_group(a, b), is_symmetric))
                        if is_symmetric:
                            a, b = sorted((a, b))
                        connection.execute("INSERT OR IGNORE INTO type_labels VALUES (?,?,?,?)", (a, b, label, pair_group(a, b)))
                        trace.write(json.dumps({"source": "drugbank_xml", "owner_id": owner, "partner_id": partner,
                                    "entry_index": entry_index, "description_sha256": hashlib.sha256(description.encode()).hexdigest(),
                                    "source_row_id": row_id(a, b), "drug_a": a, "drug_b": b, "type_id": label,
                                    "template_drug1": template_a, "template_drug2": template_b,
                                    "semantic_event_key": canonical_event_key(label, template_a, template_b),
                                    "semantic_event_id": hashlib.sha256(event_text.encode()).hexdigest(),
                                    "symmetric": bool(is_symmetric),
                                    "status": "exact_template_candidate; final mask may be quarantined by another description"}) + "\n")
                if drug_index % 100 == 0:
                    connection.commit()
                progress.update(drug_index, counters=counts)
            connection.commit()
        progress.phase("type_aggregation", "Aggregating type annotations and exclusions", unit="annotations")
        counts["ontology_annotation_id_count"] = len(templates)
        counts["observed_type_ids_before_quarantine"] = connection.execute("SELECT COUNT(DISTINCT label) FROM type_labels").fetchone()[0]
        counts["source_unique_ordered_type_annotations"] = connection.execute("SELECT COUNT(*) FROM source_type_annotations").fetchone()[0]
        counts["source_unique_ordered_type_pairs"] = connection.execute("SELECT COUNT(*) FROM (SELECT a,b FROM source_type_annotations GROUP BY a,b)").fetchone()[0]
        counts["source_unique_unordered_type_pairs"] = connection.execute("SELECT COUNT(DISTINCT g) FROM source_type_annotations").fetchone()[0]
        counts["exact_duplicate_source_type_annotations_removed"] = counts["xml_template_matched_entries"] - counts["source_unique_ordered_type_annotations"]
        counts["unique_semantic_events_before_quarantine"] = connection.execute("SELECT COUNT(*) FROM semantic_events").fetchone()[0]
        counts["symmetric_AB_BA_ordered_duplicates_removed"] = connection.execute("SELECT COUNT(*) FROM source_type_annotations WHERE symmetric=1").fetchone()[0] - connection.execute("SELECT COUNT(*) FROM semantic_events WHERE symmetric=1").fetchone()[0]
        counts["unique_type_annotations_before_quarantine"] = connection.execute("SELECT COUNT(*) FROM type_labels").fetchone()[0]
        counts["type_quarantined_unordered_pairs"] = connection.execute("SELECT COUNT(DISTINCT g) FROM type_quarantine").fetchone()[0]
        counts["type_annotations_removed_by_pair_quarantine"] = connection.execute(
            "SELECT COUNT(*) FROM type_labels WHERE g IN (SELECT g FROM type_quarantine)").fetchone()[0]
        connection.execute("DELETE FROM type_labels WHERE g IN (SELECT g FROM type_quarantine)")
        counts["unique_semantic_events_after_quarantine"] = connection.execute("SELECT COUNT(*) FROM semantic_events WHERE g NOT IN (SELECT g FROM type_quarantine)").fetchone()[0]
        counts["unique_directed_semantic_events_after_quarantine"] = connection.execute("SELECT COUNT(*) FROM semantic_events WHERE symmetric=0 AND g NOT IN (SELECT g FROM type_quarantine)").fetchone()[0]
        counts["unique_symmetric_semantic_events_after_quarantine"] = connection.execute("SELECT COUNT(*) FROM semantic_events WHERE symmetric=1 AND g NOT IN (SELECT g FROM type_quarantine)").fetchone()[0]
        counts["observed_type_ids_after_quarantine"] = connection.execute("SELECT COUNT(DISTINCT label) FROM type_labels").fetchone()[0]

        previous = None
        labels = []
        for annotation_index, (a, b, label, group) in enumerate(connection.execute("SELECT a,b,label,g FROM type_labels ORDER BY a,b,label"), 1):
            progress.update(annotation_index, counters=counts)
            if previous and previous[:2] != (a, b):
                connection.execute("INSERT INTO pairs(a,b,types,type_mask,g,type_directional_mask) VALUES (?,?,?,1,?,?)",
                                   (previous[0], previous[1], ";".join(map(str, labels)), previous[2], int(any(x not in symmetric_ids for x in labels))))
                labels = []
            previous = (a, b, group)
            labels.append(label)
        if previous:
            connection.execute("INSERT INTO pairs(a,b,types,type_mask,g,type_directional_mask) VALUES (?,?,?,1,?,?)",
                               (previous[0], previous[1], ";".join(map(str, labels)), previous[2], int(any(x not in symmetric_ids for x in labels))))



        for (group,) in connection.execute("SELECT DISTINCT g FROM type_labels"):
            a, b = group.split("|")
            connection.execute("INSERT INTO pairs(a,b,type_mask,g,type_symmetric_mask) VALUES (?,?,1,?,1) "
                               "ON CONFLICT(a,b) DO UPDATE SET type_mask=1,type_symmetric_mask=1", (a, b, group))
        crosswalk = read_crosswalk(crosswalk_path)
        endpoints = {}


        progress.phase("ddinter_read", "Reading DDInter CSV records", unit="csv_records",
                       scope="CSV records encountered, including excluded and duplicate records; total row count is not pre-scanned")
        for file_index, source in enumerate(ddinter_files, 1):
            progress.update(counters={"files_completed": file_index - 1, "files_total": len(ddinter_files)},
                            current_file=source.name, force=True)
            with source.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f, delimiter=csv_delimiter)
                required = {x for x in columns.values() if x}
                if not required.issubset(reader.fieldnames or []):
                    raise ValueError(f"DDInter columns missing in {source.name}: {sorted(required - set(reader.fieldnames or []))}")
                for line, record in enumerate(reader, 2):
                    counts["ddinter_raw_records"] += 1
                    progress.update(counts["ddinter_raw_records"],
                                    counters={"files_completed": file_index - 1, "files_total": len(ddinter_files),
                                              "ddinter_raw_records": counts["ddinter_raw_records"]})
                    if None in record or any(record.get(name) is None for name in required):
                        raise ValueError(f"Malformed CSV row {source.name}:{line}")
                    def endpoint(side):
                        return (record[columns[side + "_id"]].strip(), record[columns[side + "_name"]].strip(),
                                record[columns[side + "_dbid"]].strip() if columns[side + "_dbid"] else "")
                    ep_a, ep_b = endpoint("a"), endpoint("b")
                    if not ep_a[0] or not ep_b[0]:
                        counts["ddinter_missing_source_id"] += 1
                        review.add("ddinter_excluded", {"file": source.name, "line": line, "reason": "missing_source_id", "row": record})
                        continue
                    keys = []
                    for ep in (ep_a, ep_b):
                        key = json.dumps((ep[0], norm(ep[1]), ep[2]), ensure_ascii=False)
                        endpoints.setdefault(key, ep)
                        keys.append(key)
                    level = norm(record[columns["level"]])
                    record_key = hashlib.sha256(json.dumps([sorted(keys), level], ensure_ascii=False).encode()).hexdigest()
                    cur = connection.execute("INSERT OR IGNORE INTO dd_records VALUES (?,?,?,?,?,?)",
                                             (record_key, keys[0], keys[1], level, source.name, line))
                    if cur.rowcount == 0:
                        counts["ddinter_duplicate_records"] += 1
            connection.commit()
            progress.update(counts["ddinter_raw_records"], counters={"files_completed": file_index,
                            "files_total": len(ddinter_files), "ddinter_raw_records": counts["ddinter_raw_records"]}, force=True)
        resolved = {}
        by_source_id = defaultdict(set)
        progress.phase("ddinter_identity", "Resolving DDInter drug identities", unit="endpoints", total=len(endpoints))
        for endpoint_index, (key, ep) in enumerate(endpoints.items(), 1):
            mol_id, method, candidate_ids = resolve_endpoint(ep, drugs, name_index, crosswalk)
            resolved[key] = [mol_id, method, candidate_ids]
            if mol_id:
                by_source_id[ep[0]].add(mol_id)
            progress.update(endpoint_index)
        inconsistent_ids = {key for key, values in by_source_id.items() if len(values) > 1}
        counts["ddinter_inconsistent_source_ids"] = len(inconsistent_ids)
        with (output / "ddinter_identity_audit.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["source_id", "source_name", "explicit_dbid", "mol_id", "status", "candidate_drugbank_ids"])
            for key, ep in sorted(endpoints.items()):
                if ep[0] in inconsistent_ids:
                    resolved[key][0] = None
                    resolved[key][1] = "inconsistent_source_id"
                mol_id, method, candidate_ids = resolved[key]
                counts["ddinter_identity_" + method] += 1
                writer.writerow([*ep, mol_id or "", method, ";".join(candidate_ids)])
        progress.phase("ddinter_severity", "Processing mapped DDInter severity records", unit="records",
                       total=connection.execute("SELECT COUNT(*) FROM dd_records").fetchone()[0])
        for key, ep_a, ep_b, level, source, line in connection.execute("SELECT * FROM dd_records ORDER BY k"):
            counts["ddinter_unique_records"] += 1
            progress.update(counts["ddinter_unique_records"], counters=counts)
            if level not in LEVELS:
                reason = "unknown_level" if level == "unknown" else "unrecognized_level"
                counts["ddinter_" + reason] += 1
                review.add("ddinter_excluded", {"file": source, "line": line, "record_key": key, "reason": reason, "level": level})
                continue
            a, ma, ca = resolved[ep_a]
            b, mb, cb = resolved[ep_b]
            if a is None or b is None:
                counts["ddinter_unresolved_identity_records"] += 1
                review.add("ddinter_excluded", {"file": source, "line": line, "record_key": key,
                           "reason": "unresolved_identity", "endpoint_a": endpoints[ep_a], "endpoint_b": endpoints[ep_b],
                           "status_a": ma, "status_b": mb})
                continue
            if a == b:
                counts["ddinter_self_pairs_after_alias_merge"] += 1
                review.add("ddinter_excluded", {"file": source, "line": line, "record_key": key, "reason": "same_canonical_structure"})
                continue
            a, b = sorted((a, b))
            group = pair_group(a, b)
            connection.execute("INSERT INTO severity_levels VALUES (?,?,?,?,1) ON CONFLICT(g,level) DO UPDATE SET n=n+1",
                               (group, a, b, LEVELS[level]))
            trace.write(json.dumps({"source": "ddinter_csv", "file": source, "line": line, "record_key": key,
                        "source_id_a": endpoints[ep_a][0], "source_id_b": endpoints[ep_b][0],
                        "source_row_id": row_id(a, b), "drug_a": a, "drug_b": b, "severity": LEVELS[level],
                        "status": "mapped_candidate; final severity mask requires no cross-source/alias level conflict"}) + "\n")
        connection.commit()
        progress.phase("severity_aggregation", "Resolving severity agreement and conflicts", unit="pair_groups")
        severity_groups_seen = 0
        for group, a, b, n_levels, level, source_count in connection.execute(
                "SELECT g,MIN(a),MIN(b),COUNT(*),MIN(level),SUM(n) FROM severity_levels GROUP BY g ORDER BY g"):
            severity_groups_seen += 1
            progress.update(severity_groups_seen, counters=counts)
            if n_levels != 1:
                counts["severity_conflicting_unordered_pairs"] += 1
                counts["severity_records_excluded_by_conflict"] += source_count
                levels = [x[0] for x in connection.execute("SELECT level FROM severity_levels WHERE g=? ORDER BY level", (group,))]
                review.add("severity_conflicts", {"pair_group": group, "levels": levels, "record_count": source_count})
                continue
            counts["severity_labeled_unordered_pairs"] += 1
            counts["severity_duplicate_mapped_records_collapsed"] += source_count - 1
            connection.execute("INSERT INTO pairs(a,b,severity,severity_mask,g) VALUES (?,?,?,1,?) "
                               "ON CONFLICT(a,b) DO UPDATE SET severity=excluded.severity,severity_mask=1", (a, b, level, group))
        connection.commit()
        counts["output_rows"] = connection.execute("SELECT COUNT(*) FROM pairs").fetchone()[0]
        if not counts["output_rows"]:
            raise ValueError("No labeled pairs remain after conservative preparation; inspect review_local and FAILED.json")
        if connection.execute("SELECT COUNT(*) FROM pairs WHERE a=b OR (type_mask=0 AND severity_mask=0)").fetchone()[0]:
            raise AssertionError("Internal invariant: invalid self-pair or entirely masked row")
        if connection.execute("SELECT COUNT(*) FROM pairs WHERE severity_mask=1 AND a>=b").fetchone()[0]:
            raise AssertionError("Severity must occur once on the canonical ordered row")
        if connection.execute("SELECT COUNT(*) FROM pairs WHERE type_symmetric_mask=1 AND a>=b").fetchone()[0]:
            raise AssertionError("Symmetric type supervision must occur only on canonical rows")
        if connection.execute("SELECT COUNT(*) FROM pairs WHERE type_mask != MAX(type_directional_mask,type_symmetric_mask)").fetchone()[0]:
            raise AssertionError("Type task mask must equal the union of semantic masks")
        type_support = Counter({label: 0 for label in templates})
        cardinalities = Counter()
        severity_support = Counter({0: 0, 1: 0, 2: 0})
        progress.phase("export_pairs", "Writing prepared pair rows", unit="pair_rows", total=counts["output_rows"])
        output_file, output_binary = gzip_text_writer(output / "pairs.csv.gz")
        try:
            writer = csv.writer(output_file)
            writer.writerow(["row_id", "source_row_id", "drug_a", "drug_b", "type_ids", "type_mask", "severity", "severity_mask", "pair_group", "type_directional_mask", "type_symmetric_mask"])
            for position, (a, b, types, type_mask, severity, severity_mask, group, directional_mask, symmetric_mask) in enumerate(
                    connection.execute("SELECT * FROM pairs ORDER BY a,b")):
                writer.writerow([position, row_id(a, b), a, b, types, type_mask, severity, severity_mask, group, directional_mask, symmetric_mask])
                counts["type_labeled_rows"] += type_mask
                counts["type_directional_supervised_rows"] += directional_mask
                counts["type_symmetric_supervised_rows"] += symmetric_mask
                counts["type_symmetric_zero_positive_rows"] += int(symmetric_mask == 1 and not any(int(x) in symmetric_ids for x in types.split(";") if x))
                counts["joint_labeled_rows"] += int(type_mask == 1 and severity_mask == 1)
                if type_mask:
                    labels = [int(x) for x in types.split(";") if x]
                    cardinalities[len(labels)] += 1
                    type_support.update(labels)
                if severity_mask:
                    severity_support[severity] += 1
                progress.update(position + 1, counters=counts)
        finally:
            output_file.close()
            output_binary.close()
        counts["output_unordered_pair_groups"] = connection.execute("SELECT COUNT(DISTINCT g) FROM pairs").fetchone()[0]
        counts["type_labeled_unordered_pairs"] = connection.execute("SELECT COUNT(DISTINCT g) FROM pairs WHERE type_mask=1").fetchone()[0]
        counts["mixed_task_unordered_pairs"] = connection.execute(
            "SELECT COUNT(*) FROM (SELECT g FROM pairs GROUP BY g HAVING MAX(type_mask)=1 AND MAX(severity_mask)=1)").fetchone()[0]
        shutil.copyfile(ontology_path, output / "label_ontology.tsv")
        semantic_source = ontology_path.with_name('type_semantics.json') if type_bundle is not None else semantics_path()
        shutil.copyfile(semantic_source, output / "type_semantics.json")
        if type_bundle is not None:
            shutil.copyfile(type_bundle['review_path'], output / 'type_review_decisions.json')
            shutil.copyfile(type_bundle['directory'] / 'output_manifest.json', output / 'type_rebuild_output_manifest.json')
            shutil.copyfile(type_bundle['directory'] / 'report.json', output / 'type_rebuild_report.json')
        trace.close()
        trace_binary.close()
        review.close()
        summary = {"counts": dict(counts), "type_positive_support": dict(sorted(type_support.items())),
                   "type_cardinality_histogram": dict(sorted(cardinalities.items())),
                   "severity_support": dict(sorted(severity_support.items())), "review_file_counts": dict(review.counts),
                   "type_pair_policy": "Any unmatched/ambiguous XML description quarantines that entire unordered pair from type supervision; valid severity may remain.",
                   "unknown_policy": "Unknown rows are excluded; a separate known row for the same pair may survive if all known levels agree.",
                   "level_conflict_policy": "All severity supervision for an unordered exact-structure pair is removed when known levels disagree.",
                   "semantic_supervision_policy": f"{len(symmetric_ids)} symmetric IDs observed once on canonical rows; {len(templates)-len(symmetric_ids)} directional IDs observed only on actually annotated directions. Per-label loss masks are required downstream; type_mask is their union.",
                   "semantic_count_scope": "Full-statement annotation events, not a count of independent biological mechanisms. Compound templates are not split and partial overlaps are not merged.",
                   "no_negative_interactions_created": True}
        (output / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        output_hashes = {}
        output_names = ["molecules.csv", "pairs.csv.gz", "label_ontology.tsv", "type_semantics.json", "audit_summary.json",
                        "ddinter_identity_audit.csv", "accepted_source_records.jsonl.gz"]
        if type_bundle is not None:
            output_names.extend(['type_review_decisions.json', 'type_rebuild_output_manifest.json', 'type_rebuild_report.json'])
        progress.phase("finalize_outputs", "Hashing outputs and writing provenance", unit="files", total=len(output_names) + 1)
        for file_index, name in enumerate(output_names, 1):
            output_hashes[name] = {"sha256": sha256_file(output / name), "bytes": (output / name).stat().st_size}
            progress.update(file_index, current_file=name)
        provenance = {
            "status": "prepared_offline", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_files": source_files, "outputs": output_hashes, "counts": dict(counts),
            "drugbank": {"claimed_release": claimed_version, "release_independently_verified": False, **xml_metadata,
                         "note": "XML schema version is not independently authenticated data release/freeze date."},
            "ddinter": {"source": "user-supplied official-format CSV files", "file_count": len(ddinter_files),
                        "release_independently_verified": False, "columns": columns, "delimiter": csv_delimiter},
            "ontology": {"label_ids": sorted(templates), "label_index_base": min(templates),
                         "source_sha256": sha256_file(ontology_path),
                         "copied_bytes_unchanged": sha256_file(ontology_path) == output_hashes["label_ontology.tsv"]["sha256"]},
            "semantics": {"schema_version": semantic_rules["schema_version"], "rules_sha256": output_hashes["type_semantics.json"]["sha256"],
                          "symmetric_type_ids": sorted(symmetric_ids), "directional_type_ids": semantic_rules["directional_type_ids"],
                          "generic_type_ids": semantic_rules.get('generic_type_ids', []),
                          "source_ontology_ids_preserved": True, "cross_id_full_statement_merges": []},
            "software": {"module_sha256": sha256_file(__file__), "rdkit": rdkit_version},
            "identity_policy": "RDKit canonical isomeric SMILES; exact equality merges aliases. No salt stripping, neutralization, tautomer standardization, stereo removal or fuzzy name mapping.",
            "type_policy": "Verified full-statement role events; multi-hot retained; symmetric labels canonicalized once with separate observation mask, directional labels keep actual roles; group quarantine for unresolved/ambiguous descriptions; no generic-label fallback.",
            "row_index_policy": "row_id is zero-based physical CSV row position for split/features; source_row_id is a stable hash of ordered molecule IDs for provenance.",
            "severity_policy": "Minor=0 Moderate=1 Major=2; Unknown/unrecognized rows excluded; conflicting canonical pairs excluded; one canonical row receives severity_mask=1.",
            "negative_semantics": "Type zeros describe unrecorded ontology labels under an explicitly declared annotation-recovery assumption, not verified clinical negatives. Missing task labels have mask=0.",
            "permissions": {"data_downloaded_by_this_module": False, "license_or_account_contract_verified": False,
                            "note": "User must have lawful access and applicable permission for each source. This metadata is not a new license grant."},
            "provenance_scope": {"upstream_absence_of_shared_material_guaranteed": False},
            "review_policy": "review_local may contain source descriptions and is for authorized server-local review only. Do not include it in public code/data/model releases.",
            "warnings": ["Structure equality prevents exact alias leakage, not scaffold similarity leakage.",
                         "A/B order in output follows template roles, not automatically the outer XML record order.",
                         "Unknown or absent entries never create negative interaction examples.",
                         "Any change to sources, ontology or RDKit version requires a new output directory."]}
        if type_bundle is not None:
            provenance['type_rebuild'] = {
                'schema_version': 'deepddix.dynamic_type_rebuild.v1',
                'directory': str(type_bundle['directory']),
                'output_manifest_sha256': type_bundle['manifest_sha256'],
                'events_sha256': type_bundle['manifest']['files']['events.tsv.gz']['sha256'],
                'raw_xml_sha256': type_bundle['xml_sha256'],
                'raw_dynamic_type_count': type_bundle['report']['dynamic_type_count'],
                'raw_accepted_source_records': type_bundle['report']['accepted_source_records'],
                'raw_unique_events': type_bundle['report']['unique_events'],
                'raw_unresolved_source_records': type_bundle['report']['unresolved_source_records'],
                'review_decisions_sha256': type_bundle['review_sha256'],
                'upstream_training_ready': type_bundle['report'].get('training_ready'),
                'review_scope': 'Source-statement inventory and role integration, not clinical truth certification',
                'trace_record_unit': 'One accepted raw event with source_count, then canonical-structure deduplication and quarantine',
                'all_declared_type_ids_retained_even_if_no_structure_eligible_support': True}
        if not counts["type_labeled_rows"]:
            provenance["warnings"].append("No type-supervised rows survived; a joint type model cannot be trained from this prepared output.")
        (output / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        progress.update(len(output_names) + 1, counters=counts, force=True)
        return provenance
    finally:
        review.close()
        if not trace.closed:
            trace.close()
        if not trace_binary.closed:
            trace_binary.close()
        connection.close()


def prepare_data(xml_path=DEFAULT_XML, ddinter_dir=DEFAULT_DDINTER, output_dir="prepared",
                 ontology_path=None, manual_crosswalk=None, columns=None,
                 claimed_version="5.1.13", expected_ddinter_files=8, csv_delimiter=",",
                 type_rebuild_dir=None, type_review_decisions=None):





    type_bundle = None
    if type_rebuild_dir is not None:
        from prepare_data import load_rebuild
        type_bundle = load_rebuild(type_rebuild_dir, type_review_decisions)
        expected_ontology = type_bundle['directory'] / 'label_ontology.tsv'
        if ontology_path is not None and Path(ontology_path).resolve() != expected_ontology:
            raise ValueError('Rebuilt type input requires its exact authoritative ontology file')
        ontology_path = expected_ontology
    elif type_review_decisions is not None:
        raise ValueError('--type-review-decisions requires --type-rebuild-dir')
    if ontology_path is None:
        raise ValueError("A reviewed local rebuild is required")
    xml_path, ddinter_dir, output, ontology_path = map(Path, (xml_path, ddinter_dir, output_dir, ontology_path))
    crosswalk_path = Path(manual_crosswalk) if manual_crosswalk else None
    if output.exists():
        raise FileExistsError("Refusing to overwrite existing prepared directory: " + str(output))
    for path in [xml_path, ontology_path] + ([crosswalk_path] if crosswalk_path else []):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not ddinter_dir.is_dir():
        raise FileNotFoundError(ddinter_dir)
    ddinter_files = sorted(p for p in ddinter_dir.iterdir() if p.is_file() and p.suffix.lower() == ".csv")
    if not ddinter_files or (expected_ddinter_files is not None and len(ddinter_files) != expected_ddinter_files):
        raise ValueError(f"Expected {expected_ddinter_files} DDInter CSV files; found {len(ddinter_files)}")
    selected_columns = {**DEFAULT_COLUMNS, **(columns or {})}
    if set(selected_columns) != set(DEFAULT_COLUMNS):
        raise ValueError("Unknown DDInter column-map keys")
    if any(not selected_columns[key] for key in ("a_id", "a_name", "b_id", "b_name", "level")):
        raise ValueError("Required DDInter columns cannot be disabled")
    if len(csv_delimiter) != 1:
        raise ValueError("CSV delimiter must be one character")
    try:
        import rdkit
        from rdkit import Chem
    except ImportError as exc:
        raise RuntimeError("RDKit is required for conservative molecular identity preparation; activate the supplied environment.") from exc
    load_ontology(ontology_path)
    load_semantics(ontology_path)
    output.mkdir(parents=True, mode=0o700)
    progress = PreparationProgress(output / "progress.json")
    try:
        result = _prepare(xml_path, ddinter_files, output, ontology_path, crosswalk_path,
                          selected_columns, csv_delimiter, claimed_version, Chem, rdkit.__version__, progress,
                          type_bundle=type_bundle)
    except BaseException as exc:
        status = "stopped" if isinstance(exc, (PreparationInterrupted, KeyboardInterrupt)) else "failed"
        (output / "FAILED.json").write_text(json.dumps({"status": status, "error_type": type(exc).__name__,
                     "message": str(exc), "output_is_not_training_ready": True}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        progress.finish(status, exc)
        raise
    else:
        (output / "_build.sqlite").unlink()
        progress.finish("completed")
        return result




SEVERITY_NAMES = ("Minor", "Moderate", "Major")
SOURCE_FILES = ("molecules.csv", "pairs.csv.gz", "label_ontology.tsv")
PAIR_COLUMNS = (
    "row_id", "drug_a", "drug_b", "type_ids", "type_mask",
    "severity", "severity_mask", "pair_group",
)
MOLECULE_COLUMNS = ("mol_id", "canonical_smiles", "structure_key", "drugbank_ids")


class SplitValidationError(ValueError):
    pass


def _split_sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_table(path: Path, required: Sequence[str], **kwargs) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, dtype=str, na_filter=False, **kwargs)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise SplitValidationError(f"Cannot read {path.name}: {exc}") from exc
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise SplitValidationError(f"{path.name} lacks required columns: {missing}")

    return frame


def _integer_column(frame: pd.DataFrame, name: str) -> np.ndarray:
    values = frame[name]

    valid = values.str.fullmatch(r"-?\d+").to_numpy(dtype=bool)
    if not valid.all():
        positions = np.flatnonzero(~valid)[:5].tolist()
        raise SplitValidationError(f"{name} must be integer text; bad row positions {positions}.")
    try:
        return values.to_numpy().astype(np.int64)
    except (ValueError, OverflowError) as exc:
        raise SplitValidationError(f"{name} contains an integer outside int64.") from exc


def _require_nonempty(frame: pd.DataFrame, columns: Sequence[str], file_name: str) -> None:
    for column in columns:
        blank = frame[column].str.strip().eq("").to_numpy()
        if blank.any():
            raise SplitValidationError(
                f"{file_name}.{column} is empty at row positions "
                f"{np.flatnonzero(blank)[:5].tolist()}."
            )


@dataclass
class PreparedData:
    molecules: pd.DataFrame
    pairs: pd.DataFrame
    source_hashes: dict[str, str]
    ontology_ids: list[int]
    a: np.ndarray
    b: np.ndarray
    group_codes: np.ndarray
    group_keys: np.ndarray
    group_first: np.ndarray
    group_a: np.ndarray
    group_b: np.ndarray
    group_severity: np.ndarray
    type_mask: np.ndarray
    severity_mask: np.ndarray
    severity: np.ndarray
    type_pattern_codes: np.ndarray
    type_patterns: list[tuple[int, ...]]


def load_prepared(prepared: Path) -> PreparedData:
    prepared = Path(prepared)
    if not prepared.is_dir():
        raise NotADirectoryError(f"Prepared directory does not exist: {prepared}")
    source_hashes = {}
    for filename in SOURCE_FILES:
        source = prepared / filename
        if not source.is_file():
            raise FileNotFoundError(f"Required prepared file does not exist: {source}")
        source_hashes[filename] = _split_sha256_file(source)
    if (prepared/'type_semantics.json').is_file():
        source_hashes['type_semantics.json']=_split_sha256_file(prepared/'type_semantics.json')

    molecules = _read_table(prepared / "molecules.csv", MOLECULE_COLUMNS)
    pairs = _read_table(prepared / "pairs.csv.gz", PAIR_COLUMNS)
    ontology = _read_table(prepared / "label_ontology.tsv", ("type", "sentence"), sep="\t")
    if molecules.empty or pairs.empty or ontology.empty:
        raise SplitValidationError("Molecules, pairs, and ontology must all contain at least one row.")
    _require_nonempty(molecules, ("mol_id", "canonical_smiles", "structure_key"), "molecules.csv")
    _require_nonempty(pairs, ("drug_a", "drug_b", "pair_group"), "pairs.csv.gz")
    _require_nonempty(ontology, ("type", "sentence"), "label_ontology.tsv")
    for column in ("mol_id", "structure_key", "canonical_smiles"):
        duplicate = molecules[column].duplicated(keep=False).to_numpy()
        if duplicate.any():
            examples = molecules.loc[duplicate, ["mol_id", column]].head(5).to_dict("records")
            raise SplitValidationError(
                f"molecules.csv has duplicate {column}; merge structural aliases before splitting: {examples}"
            )

    ontology_values = _integer_column(ontology, "type")
    if (ontology_values < 0).any() or len(np.unique(ontology_values)) != len(ontology_values):
        raise SplitValidationError("Ontology type IDs must be distinct nonnegative integers.")
    ontology_ids = sorted(int(value) for value in ontology_values)
    allowed_type_ids = set(ontology_ids)

    n_rows = len(pairs)
    row_ids = _integer_column(pairs, "row_id")
    bad_row_ids = row_ids != np.arange(n_rows, dtype=np.int64)
    if bad_row_ids.any():
        raise SplitValidationError(
            "row_id must equal each physical CSV row position, continuously 0..N-1; "
            f"bad positions {np.flatnonzero(bad_row_ids)[:5].tolist()}."
        )
    type_mask = _integer_column(pairs, "type_mask")
    severity_mask = _integer_column(pairs, "severity_mask")
    severity = _integer_column(pairs, "severity")
    for name, mask in (("type_mask", type_mask), ("severity_mask", severity_mask)):
        if not np.isin(mask, [0, 1]).all():
            raise SplitValidationError(f"{name} must contain only 0 and 1.")
    if ((type_mask == 0) & (severity_mask == 0)).any():
        raise SplitValidationError("Every prepared row must have at least one observed task; both masks are 0.")
    invalid_severity = ((severity_mask == 0) & (severity != -1)) | (
        (severity_mask == 1) & ~np.isin(severity, [0, 1, 2])
    )
    if invalid_severity.any():
        raise SplitValidationError("Severity must be -1 iff masked, otherwise one of 0/1/2.")
    if ((type_mask == 0) & pairs["type_ids"].ne("").to_numpy()).any():
        raise SplitValidationError("A type_mask=0 row must have empty type_ids; do not hide labels behind a mask.")

    type_pattern_codes, type_pattern_values = pd.factorize(pairs["type_ids"], sort=False)
    type_patterns = []
    for text in type_pattern_values:
        if text == "":
            parsed: tuple[int, ...] = ()
        else:
            tokens = str(text).split(";")
            if any(not token or not token.isascii() or not token.isdigit() for token in tokens):
                raise SplitValidationError(f"Invalid semicolon-separated type_ids value: {text!r}")
            parsed = tuple(int(token) for token in tokens)
            if len(set(parsed)) != len(parsed):
                raise SplitValidationError(f"Duplicate type IDs within one target: {text!r}")
            unknown = set(parsed) - allowed_type_ids
            if unknown:
                raise SplitValidationError(f"type_ids contains IDs absent from ontology: {sorted(unknown)}")
        type_patterns.append(parsed)

    index = pd.Index(molecules["mol_id"])
    a = index.get_indexer(pairs["drug_a"])
    b = index.get_indexer(pairs["drug_b"])
    unknown = (a < 0) | (b < 0)
    if unknown.any():
        bad = pairs.loc[unknown, ["row_id", "drug_a", "drug_b"]].head(5).to_dict("records")
        raise SplitValidationError(f"Pair endpoints must be canonical mol_id values in molecules.csv: {bad}")
    if (a == b).any():
        raise SplitValidationError("Self-pairs remain after alias merging; remove and audit them before splitting.")
    if pairs.duplicated(['drug_a','drug_b']).any():
        raise SplitValidationError('Duplicate ordered structure pair; merge annotations before splitting')
    semantic_columns={'type_directional_mask','type_symmetric_mask'}
    if semantic_columns.issubset(pairs.columns):
        metadata=load_semantics(prepared/'label_ontology.tsv')
        symmetric_ids=set(metadata['symmetric_type_ids'])
        directional=_integer_column(pairs,'type_directional_mask')
        symmetric=_integer_column(pairs,'type_symmetric_mask')
        if not np.isin(directional,[0,1]).all() or not np.isin(symmetric,[0,1]).all():
            raise SplitValidationError('Directional/symmetric masks must be binary')
        if not np.array_equal((directional|symmetric),type_mask):
            raise SplitValidationError('Type task mask must equal the union of directional/symmetric masks')
        canonical=pairs['drug_a'].to_numpy()<pairs['drug_b'].to_numpy()
        if np.any((symmetric==1)&~canonical):raise SplitValidationError('Symmetric labels are supervised only in canonical order')
        for i,pattern in enumerate(type_patterns):
            selected=type_pattern_codes==i
            if set(pattern)&symmetric_ids and np.any(selected&(symmetric==0)):
                raise SplitValidationError('Symmetric positive label outside its observation mask')
            if set(pattern)-symmetric_ids and np.any(selected&(directional==0)):
                raise SplitValidationError('Directional positive label outside its observation mask')
        supervised_groups=set(pairs.loc[type_mask==1,'pair_group'])
        symmetric_groups=pairs.loc[symmetric==1,'pair_group']
        if symmetric_ids:
            if symmetric_groups.duplicated().any() or set(symmetric_groups)!=supervised_groups:
                raise SplitValidationError('Each type-observed unordered pair needs exactly one symmetric supervision row')
        elif len(symmetric_groups):
            raise SplitValidationError('An all-directional ontology cannot have symmetric observation rows')

    group_codes, group_keys = pd.factorize(pairs["pair_group"], sort=False)
    first_mask = ~pd.Series(group_codes).duplicated().to_numpy()
    group_first = np.flatnonzero(first_mask).astype(np.int64)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    group_a, group_b = lo[group_first], hi[group_first]
    inconsistent = (lo != group_a[group_codes]) | (hi != group_b[group_codes])
    if inconsistent.any():
        examples = pairs.loc[inconsistent, ["row_id", "pair_group", "drug_a", "drug_b"]].head(5).to_dict("records")
        raise SplitValidationError(f"One pair_group refers to different unordered molecule pairs: {examples}")
    group_pairs = pd.DataFrame({"a": group_a, "b": group_b})
    if group_pairs.duplicated().any():
        raise SplitValidationError(
            "One unordered molecule pair has multiple pair_group values; all directions/tasks must share a group."
        )
    group_severity = np.full(len(group_keys), -1, dtype=np.int8)
    observed = severity_mask == 1
    np.maximum.at(group_severity, group_codes[observed], severity[observed].astype(np.int8))
    if (severity[observed] != group_severity[group_codes[observed]]).any():
        raise SplitValidationError("An unordered pair_group has conflicting observed severity labels.")


    for filename, expected in source_hashes.items():
        if _split_sha256_file(prepared / filename) != expected:
            raise SplitValidationError(f"Prepared input changed while it was being read: {filename}")
    return PreparedData(
        molecules, pairs, source_hashes, ontology_ids, a, b,
        group_codes, np.asarray(group_keys), group_first, group_a, group_b,
        group_severity, type_mask.astype(np.int8), severity_mask.astype(np.int8),
        severity.astype(np.int8), type_pattern_codes, type_patterns,
    )


def _statistics(data: PreparedData, rows: np.ndarray) -> dict:
    n = len(rows)
    groups = np.unique(data.group_codes[rows])
    type_rows = rows[data.type_mask[rows] == 1]
    severity_rows = rows[data.severity_mask[rows] == 1]
    patterns = np.bincount(data.type_pattern_codes[type_rows], minlength=len(data.type_patterns))
    support = {str(label): 0 for label in data.ontology_ids}
    empty_sets = 0
    for pattern_id in np.flatnonzero(patterns):
        count = int(patterns[pattern_id])
        target = data.type_patterns[int(pattern_id)]
        if not target:
            empty_sets += count
        for label in target:
            support[str(label)] += count
    severity_counts = np.bincount(data.severity[severity_rows], minlength=3)
    severity_groups = np.unique(data.group_codes[severity_rows])
    severity_group_counts = np.bincount(data.group_severity[severity_groups], minlength=3)
    return {
        "n_rows": n,
        "n_pair_groups": int(len(groups)),
        "n_molecules": int(len(np.unique(np.concatenate((data.a[rows], data.b[rows]))))),
        "both_tasks_observed_rows": int(np.sum((data.type_mask[rows] == 1) & (data.severity_mask[rows] == 1))),
        "type_only_rows": int(np.sum((data.type_mask[rows] == 1) & (data.severity_mask[rows] == 0))),
        "severity_only_rows": int(np.sum((data.type_mask[rows] == 0) & (data.severity_mask[rows] == 1))),
        "type": {
            "observed_rows": int(len(type_rows)), "missing_rows": int(n - len(type_rows)),
            "observed_empty_type_set_rows": empty_sets,
            "positive_support_by_type_id": support,
            "type_ids_without_positive_support": [int(label) for label, count in support.items() if count == 0],
            "support_unit": "observed CSV rows; multilabel supports are not mutually exclusive",
        },
        "severity": {
            "observed_rows": int(len(severity_rows)), "missing_rows": int(n - len(severity_rows)),
            "class_counts_by_code": {str(i): int(severity_counts[i]) for i in range(3)},
            "observed_pair_groups": int(len(severity_groups)),
            "pair_group_class_counts_by_code": {str(i): int(severity_group_counts[i]) for i in range(3)},
            "class_codes_without_support": [i for i in range(3) if severity_counts[i] == 0],
        },
    }


def _gzip_csv(frame: pd.DataFrame, path: Path) -> None:

    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
            frame.to_csv(compressed, index=False, lineterminator="\n")




SCHEMA = "deepddix.support_qualified_pair_protocol.v1"
PARTITIONS = ("train", "valid", "calibration", "test")
REQUIRED_SOURCE_FILES = ("molecules.csv", "pairs.csv.gz", "label_ontology.tsv", "type_semantics.json")


class ProtocolError(ValueError):
    pass


class Progress:
    def __init__(self, output):
        self.output = Path(output)
        self.started = time.monotonic()
        self.phase_started = self.started
        self.phase = "starting"
        self.last = 0.0

    def write(self, phase, completed=None, total=None, status="running", **extra):
        now = time.monotonic()
        if phase != self.phase:
            self.phase_started = now
            self.phase = phase
        elapsed = now - self.phase_started
        rate = float(completed / elapsed) if completed and elapsed > 0 else None
        eta = ((total - completed) / rate) if rate and total is not None else None
        save_json(self.output / "protocol_progress.json", {
            "schema_version": SCHEMA, "status": status, "phase": phase,
            "updated_at_utc": utc_now(), "elapsed_seconds": now - self.started,
            "phase_elapsed_seconds": elapsed, "completed": completed, "total": total,
            "units_per_second": rate, "current_phase_eta_seconds": eta,
            "full_project_eta_seconds": None, **extra,
        })
        self.last = now

    def tick(self, completed, total, **extra):
        if time.monotonic() - self.last >= 5 or completed == total:
            self.write(self.phase, completed, total, **extra)


def quotas(n, weights=(70, 10, 10, 10), minimum=0):

    n = int(n)
    w = np.asarray(weights, dtype=np.float64)
    if len(w) != 4 or (w <= 0).any() or not np.isfinite(w).all():
        raise ProtocolError("Four strictly positive partition weights are required")
    if n < 4 * minimum:
        raise ProtocolError("The support cannot satisfy the four-partition minimum")
    target = n * w / w.sum()
    result = np.maximum(np.floor(target).astype(np.int64), minimum)
    while int(result.sum()) > n:
        eligible = np.flatnonzero(result > minimum)
        index = min(eligible.tolist(), key=lambda j: (target[j] - result[j], j))
        result[index] -= 1
    while int(result.sum()) < n:
        index = max(range(4), key=lambda j: (target[j] - result[j], -j))
        result[index] += 1
    return result


def _contingency(row_counts, column_counts):

    rows = np.asarray(row_counts, np.int64)
    columns = np.asarray(column_counts, np.int64)
    if rows.sum() != columns.sum():
        raise ProtocolError("Contingency margins do not have the same total")
    if not int(rows.sum()):
        return np.zeros((len(rows), len(columns)), np.int64)
    target = np.outer(rows.astype(float), columns.astype(float)) / int(rows.sum())
    table = np.floor(target).astype(np.int64)
    row_left = rows - table.sum(1)
    column_left = columns - table.sum(0)
    while int(row_left.sum()):
        cells = [(i, j) for i in np.flatnonzero(row_left)
                 for j in np.flatnonzero(column_left)]
        i, j = max(cells, key=lambda ij: (target[ij] - table[ij], -ij[0], -ij[1]))
        table[i, j] += 1
        row_left[i] -= 1
        column_left[j] -= 1
    return table


def _rank_group(key, seed):
    return hashlib.blake2b((str(seed) + "\0" + str(key)).encode("utf-8"),
                           digest_size=8, person=b"DDIXsupportv1").digest()


def _type_group_membership(data):

    memberships = [[] for _ in range(len(data.group_keys))]
    unique_rows = data.pairs.loc[data.pairs.type_ids.ne(""), ["pair_group", "type_ids"]]
    group_index = {str(key): i for i, key in enumerate(data.group_keys)}
    patterns = {text: tuple(int(v) for v in str(text).split(";") if v)
                for text in unique_rows.type_ids.unique()}
    for group, text in unique_rows.itertuples(index=False, name=None):
        memberships[group_index[str(group)]].extend(patterns[text])
    return [tuple(sorted(set(values))) for values in memberships]


def _multilabel_allocations(bucket_keys, sizes, label_ids, weights, time_limit=120.0):






    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    bcount = len(bucket_keys)
    n_integer = bcount * 4
    support = {label: sum(int(sizes[b]) for b, (labels, _) in enumerate(bucket_keys)
                          if label in labels) for label in label_ids}
    severity_levels = sorted({severity for _, severity in bucket_keys if severity >= 0})
    soft = []
    for label in label_ids:
        members = [b for b, (labels, _) in enumerate(bucket_keys) if label in labels]
        for part, target in enumerate(quotas(support[label], weights, minimum=1)):
            soft.append((members, part, float(target), 1.0 / math.sqrt(support[label])))
    for severity in severity_levels:
        members = [b for b, (_, value) in enumerate(bucket_keys) if value == severity]
        count = sum(int(sizes[b]) for b in members)
        for part, target in enumerate(quotas(count, weights, minimum=1 if count >= 4 else 0)):
            soft.append((members, part, float(target), 0.2 / math.sqrt(max(count, 1))))
    for part, target in enumerate(quotas(int(np.sum(sizes)), weights)):
        soft.append((list(range(bcount)), part, float(target), 0.1 / math.sqrt(int(np.sum(sizes)))))
    nv = n_integer + 2 * len(soft)
    objective = np.zeros(nv)
    lower = np.zeros(nv)
    upper = np.full(nv, np.inf)
    upper[:n_integer] = np.repeat(sizes, 4)
    integrality = np.zeros(nv, np.int8)
    integrality[:n_integer] = 1
    ai, aj, av, cl, cu = [], [], [], [], []

    def constraint(indices, values, lo, hi):
        row = len(cl)
        ai.extend([row] * len(indices)); aj.extend(indices); av.extend(values)
        cl.append(lo); cu.append(hi)

    for b, size in enumerate(sizes):
        constraint([4 * b + p for p in range(4)], [1.] * 4, float(size), float(size))
    for label in label_ids:
        members = [b for b, (labels, _) in enumerate(bucket_keys) if label in labels]
        for part in range(4):
            constraint([4 * b + part for b in members], [1.] * len(members), 1., np.inf)
    for i, (members, part, target, cost) in enumerate(soft):
        dpos, dneg = n_integer + 2 * i, n_integer + 2 * i + 1
        objective[dpos] = cost; objective[dneg] = cost
        constraint([4 * b + part for b in members] + [dpos, dneg],
                   [1.] * len(members) + [-1., 1.], target, target)
    matrix = coo_matrix((av, (ai, aj)), shape=(len(cl), nv)).tocsc()
    result = milp(objective, integrality=integrality, bounds=Bounds(lower, upper),
                  constraints=LinearConstraint(matrix, np.asarray(cl), np.asarray(cu)),
                  options={"time_limit": float(time_limit), "mip_rel_gap": 0.005})
    if result.x is None:
        raise ProtocolError("No feasible group allocation was found within the fixed multilabel solver budget; "
                            "inspect the support constraints rather than changing the seed or splitting groups: "
                            + str(result.message))
    raw = result.x[:n_integer].reshape(bcount, 4)
    allocation = np.rint(raw).astype(np.int64)
    if np.max(np.abs(raw - allocation), initial=0) > 1e-4:
        raise ProtocolError("Multilabel allocation returned a nonintegral incumbent")
    if (allocation < 0).any() or not np.array_equal(allocation.sum(1), sizes):
        raise ProtocolError("Multilabel allocation violates bucket accounting")
    for label in label_ids:
        selected = [i for i, (labels, _) in enumerate(bucket_keys) if label in labels]
        if (allocation[selected].sum(0) < 1).any():
            raise ProtocolError("Multilabel allocation violates class coverage")
    return allocation, {"method": "integer allocation of complete label-pattern/severity buckets",
                        "solver": "scipy.optimize.milp", "solver_status": int(result.status),
                        "solver_message": str(result.message),
                        "fixed_time_budget_seconds": float(time_limit),
                        "optimality_claimed": result.status == 0,
                        "feasible_incumbent_independently_validated": True}


def stratify_groups(group_keys, memberships, severity, label_ids, weights=(70, 10, 10, 10), seed=17):

    buckets = defaultdict(list)
    for i, labels in enumerate(memberships):
        buckets[(tuple(labels), int(severity[i]))].append(i)
    keys = sorted(buckets)
    sizes = np.asarray([len(buckets[key]) for key in keys], np.int64)
    if all(len(labels) <= 1 for labels, _ in keys):
        allocation = np.zeros((len(keys), 4), np.int64)
        for labels in sorted({labels for labels, _ in keys}):
            selected = [i for i, (value, _) in enumerate(keys) if value == labels]
            counts = sizes[selected]
            total = int(counts.sum())
            if labels:
                allocation[selected] = _contingency(counts, quotas(total, weights, minimum=1))
            else:

                for i in selected:
                    allocation[i] = quotas(int(sizes[i]), weights,
                                           minimum=1 if keys[i][1] >= 0 and sizes[i] >= 4 else 0)
        audit = {"method": "exact type margins with proportional severity contingency rounding",
                 "multilabel_solver_required": False}
    else:
        allocation, audit = _multilabel_allocations(keys, sizes, label_ids, weights)
        audit["multilabel_solver_required"] = True
    assigned = np.full(len(group_keys), -1, np.int8)
    for b, key in enumerate(keys):
        ordered = sorted(buckets[key], key=lambda i: (_rank_group(group_keys[i], seed), str(group_keys[i])))
        cursor = 0
        for part, n in enumerate(allocation[b]):
            stop = cursor + int(n)
            assigned[np.asarray(ordered[cursor:stop], np.int64)] = part
            cursor = stop
    if (assigned < 0).any():
        raise ProtocolError("One or more pair groups were left unassigned")
    support_by_label = {}
    for label in label_ids:
        selected = np.fromiter((label in labels for labels in memberships), bool)
        counts = np.bincount(assigned[selected], minlength=4)
        if (counts == 0).any():
            raise ProtocolError("Retained type lacks positive support in a partition: " + str(label))
        support_by_label[str(label)] = dict(zip(PARTITIONS, counts.tolist()))
    audit.update({"bucket_count": len(keys), "positive_pair_support_by_type": support_by_label,
                  "partition_pair_group_counts": dict(zip(PARTITIONS, np.bincount(assigned, minlength=4).tolist())),
                  "group_integrity_is_hard_constraint": True,
                  "type_positive_coverage_is_hard_constraint": True,
                  "severity_proportions_are_soft_targets": True,
                  "seed_search_performed": False, "test_scores_used": False})
    return assigned, audit


def _source_snapshot(source):
    result = {}
    for name in REQUIRED_SOURCE_FILES:
        path = source / name
        if not path.is_file():
            raise FileNotFoundError("Missing reviewed prepared input: " + str(path))
        result[name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    for name in ("provenance.json", "type_review_decisions.json", "audit_summary.json",
                 "type_rebuild_report.json", "type_rebuild_output_manifest.json"):
        path = source / name
        if path.is_file():
            result[name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    provenance = source / "provenance.json"
    if provenance.is_file():
        previous = read_json(provenance).get("outputs", {})
        for name in REQUIRED_SOURCE_FILES:
            expected = previous.get(name)
            if expected and expected.get("sha256") != result[name]["sha256"]:
                raise ProtocolError("Source prepared bytes do not match source provenance: " + name)
    return result


def _prepare_subset(source, target, config, progress):
    from rdkit import Chem, rdBase

    source_rules = normalize_semantics(source / "label_ontology.tsv")
    ontology = pd.read_csv(source / "label_ontology.tsv", sep="\t", dtype=str, keep_default_na=False)
    molecules = pd.read_csv(source / "molecules.csv", dtype=str, keep_default_na=False)
    pairs = pd.read_csv(source / "pairs.csv.gz", dtype=str, keep_default_na=False)
    needed_molecules = {"mol_id", "canonical_smiles", "structure_key", "drugbank_ids"}
    needed_pairs = {"row_id", "drug_a", "drug_b", "pair_group", "type_ids", "type_mask", "severity", "severity_mask",
                    "type_directional_mask", "type_symmetric_mask"}
    if not needed_molecules.issubset(molecules.columns) or not needed_pairs.issubset(pairs.columns):
        raise ProtocolError("Prepared input lacks required molecular identity or semantic mask fields")
    if molecules.mol_id.duplicated().any():
        raise ProtocolError("Duplicate molecule identifiers in prepared source")
    for name in ("type_mask", "severity_mask", "type_directional_mask", "type_symmetric_mask"):
        if not pairs[name].isin(["0", "1"]).all():
            raise ProtocolError("Nonbinary prepared observation mask: " + name)
    if ((pairs.type_mask == "0") & pairs.type_ids.ne("")).any():
        raise ProtocolError("A masked type row contains a positive annotation")
    mask_union = pairs.type_directional_mask.eq("1") | pairs.type_symmetric_mask.eq("1")
    if not np.array_equal(mask_union.to_numpy(), pairs.type_mask.eq("1").to_numpy()):
        raise ProtocolError("Source type mask is inconsistent with its semantic observation masks")
    if (pairs.type_mask.eq("0") & pairs.severity_mask.eq("0")).any():
        raise ProtocolError("Source contains a row with neither task observed")
    if ((pairs.severity_mask.eq("0") & pairs.severity.ne("-1")) |
            (pairs.severity_mask.eq("1") & ~pairs.severity.isin(["0", "1", "2"])) ).any():
        raise ProtocolError("Source severity labels disagree with their observation mask")
    canonical = pairs.drug_a < pairs.drug_b
    if (pairs.type_symmetric_mask.eq("1") & ~canonical).any():
        raise ProtocolError("Source symmetric supervision occurs outside canonical pair order")
    if (pairs.severity_mask.eq("1") & ~canonical).any():
        raise ProtocolError("Source severity supervision occurs outside canonical pair order")
    if pairs.loc[pairs.severity_mask.eq("1"), "pair_group"].duplicated().any():
        raise ProtocolError("Severity must be observed once per unordered pair group")
    source_pair_rows = len(pairs)
    progress.write("validating_molecular_structures", 0, len(molecules))
    valid = []
    rejected = []
    for i, row in enumerate(molecules.itertuples(index=False), 1):
        text = str(row.canonical_smiles).strip()
        mol = Chem.MolFromSmiles(text) if text else None
        ok = bool(mol is not None and mol.GetNumAtoms() > 0 and row.mol_id and row.structure_key)
        if ok and hashlib.sha256(text.encode()).hexdigest() != row.structure_key:
            raise ProtocolError("Prepared structure key does not match its SMILES bytes: " + row.mol_id)
        valid.append(ok)
        if not ok:
            rejected.append({"mol_id": row.mol_id, "reason": "missing_or_invalid_smiles_or_identity"})
        progress.tick(i, len(molecules))
    valid_ids = set(molecules.loc[valid, "mol_id"])
    endpoint_ok = pairs.drug_a.isin(valid_ids) & pairs.drug_b.isin(valid_ids)
    self_pair = pairs.drug_a.eq(pairs.drug_b)
    structural_exclusion = ~endpoint_ok | self_pair
    excluded_structure_rows = int(structural_exclusion.sum())
    excluded_structure_groups = int(pairs.loc[structural_exclusion, "pair_group"].nunique())
    structure_exclusions = pairs.loc[structural_exclusion, ["row_id", "drug_a", "drug_b", "pair_group"]].copy()
    structure_exclusions["reason"] = np.where(self_pair[structural_exclusion], "self_pair", "missing_or_invalid_endpoint_structure")
    pairs = pairs.loc[~structural_exclusion].copy()
    if pairs.empty:
        raise ProtocolError("No pairs with two valid molecular structures remain")
    expected_groups = np.where(pairs.drug_a.to_numpy() < pairs.drug_b.to_numpy(),
                               pairs.drug_a + "|" + pairs.drug_b, pairs.drug_b + "|" + pairs.drug_a)
    if not np.array_equal(pairs.pair_group.to_numpy(), expected_groups):
        raise ProtocolError("pair_group must be the canonical unordered molecular-ID key")
    if pairs.duplicated(["drug_a", "drug_b"]).any():
        raise ProtocolError("Duplicate ordered pair in reviewed preparation; repair upstream annotation aggregation")
    progress.write("counting_independent_type_support", 0, len(pairs))
    allowed = set(int(k) for k in source_rules["labels"])
    pattern_values = {}
    for value in pairs.type_ids.unique():
        tokens = str(value).split(";") if value else []
        if any(not t.isascii() or not t.isdigit() for t in tokens):
            raise ProtocolError("Invalid type ID list in prepared pairs")
        parsed = tuple(int(t) for t in tokens)
        if len(parsed) != len(set(parsed)) or set(parsed) - allowed:
            raise ProtocolError("Duplicate or unknown type identifier in prepared pairs")
        pattern_values[value] = parsed
    positive = pairs.loc[pairs.type_ids.ne(""), ["pair_group", "type_ids"]].copy()
    positive["type_id"] = positive.type_ids.map(lambda value: list(pattern_values[value]))
    incidence = positive[["pair_group", "type_id"]].explode("type_id").drop_duplicates()
    incidence["type_id"] = incidence.type_id.astype(int)
    support = incidence.groupby("type_id", sort=True).size().to_dict()
    retained_old = [int(v) for v in ontology.type if support.get(int(v), 0) >= config["min_pairs"]]
    if not retained_old:
        raise ProtocolError("No type meets the requested independent-pair support threshold")
    old_to_new = {value: i for i, value in enumerate(retained_old)}
    retained_group_set = set(incidence.loc[incidence.type_id.isin(retained_old), "pair_group"])
    source_type_group_set = set(pairs.loc[pairs.type_mask.eq("1"), "pair_group"])
    removed_type_groups = source_type_group_set - retained_group_set

    def grouped_label_text(frame, mapping=None):
        values = frame.copy()
        if mapping is None:
            values["label_text"] = values.type_id.astype(str)
        else:
            values["label_text"] = values.type_id.map(mapping).astype(str)
        repeated = values.pair_group.duplicated(keep=False)
        simple = values.loc[~repeated, ["pair_group", "label_text"]].set_index("pair_group").label_text
        if repeated.any():
            multiple = values.loc[repeated].sort_values(["pair_group", "type_id"]).groupby("pair_group", sort=False).label_text.agg(";".join)
            simple = pd.concat([simple, multiple])
        return simple
    scope = pd.DataFrame({"pair_group": sorted(source_type_group_set)})
    scope["original_positive_type_ids"] = scope.pair_group.map(grouped_label_text(incidence)).fillna("")
    scope["retained_model_type_ids"] = scope.pair_group.map(grouped_label_text(
        incidence.loc[incidence.type_id.isin(retained_old)], old_to_new)).fillna("")
    scope["excluded_positive_original_type_ids"] = scope.pair_group.map(grouped_label_text(
        incidence.loc[~incidence.type_id.isin(retained_old)])).fillna("")
    scope["source_type_observed"] = 1
    scope["source_positive_type_count"] = scope.original_positive_type_ids.map(lambda value: len(value.split(";")) if value else 0)
    scope["main_scope_positive_type_count"] = scope.retained_model_type_ids.map(lambda value: len(value.split(";")) if value else 0)
    scope["has_known_type_outside_main_scope"] = scope.excluded_positive_original_type_ids.ne("").astype(np.int8)
    scope["only_known_types_outside_main_scope"] = (scope.original_positive_type_ids.ne("") & scope.retained_model_type_ids.eq("")).astype(np.int8)
    original_event_counts = pairs[["pair_group"]].copy()
    original_event_counts["original_role_event_count"] = pairs.type_ids.map({text: len(values) for text, values in pattern_values.items()})
    original_event_counts["retained_role_event_count"] = pairs.type_ids.map({text: sum(v in old_to_new for v in values) for text, values in pattern_values.items()})
    original_event_counts = original_event_counts.groupby("pair_group", sort=False).sum()
    scope = scope.join(original_event_counts, on="pair_group")
    eligible_group = pairs.pair_group.isin(retained_group_set)
    mapped_patterns = {text: ";".join(str(old_to_new[v]) for v in values if v in old_to_new)
                       for text, values in pattern_values.items()}
    pairs["type_ids"] = pairs.type_ids.map(mapped_patterns)
    symmetric_old = set(source_rules["symmetric_type_ids"])
    has_symmetric = any(v in symmetric_old for v in retained_old)
    has_directional = any(v not in symmetric_old for v in retained_old)
    pairs["type_directional_mask"] = (pairs.type_directional_mask.eq("1") & eligible_group & has_directional).astype(np.int8)
    pairs["type_symmetric_mask"] = (pairs.type_symmetric_mask.eq("1") & eligible_group & has_symmetric).astype(np.int8)
    pairs["type_mask"] = (pairs.type_directional_mask | pairs.type_symmetric_mask).astype(np.int8)
    remaining = pairs.type_mask.eq(1) | pairs.severity_mask.eq("1")
    excluded_type_rows = pairs.loc[~remaining, ["row_id", "drug_a", "drug_b", "pair_group"]].copy()
    excluded_type_rows["reason"] = "no_retained_type_or_observed_severity"
    pairs = pairs.loc[remaining].copy()
    pairs["source_prepared_row_id"] = pairs.row_id
    pairs = pairs.sort_values(["drug_a", "drug_b"], kind="stable").reset_index(drop=True)
    pairs["row_id"] = np.arange(len(pairs))
    new_ontology = ontology.loc[ontology.type.astype(int).isin(retained_old)].copy()
    new_ontology["original_type_id"] = new_ontology.type.astype(int)
    new_ontology["type"] = new_ontology.original_type_id.map(old_to_new)
    target.mkdir(parents=True, exist_ok=False)
    catalog = target / "catalog"
    catalog.mkdir()
    shutil.copy2(source / "label_ontology.tsv", catalog / "full_source_label_ontology.tsv")
    shutil.copy2(source / "type_semantics.json", catalog / "full_source_type_semantics.json")
    for name in ("provenance.json", "type_review_decisions.json", "audit_summary.json",
                 "type_rebuild_report.json", "type_rebuild_output_manifest.json"):
        if (source / name).is_file():
            shutil.copy2(source / name, catalog / ("source_" + name))
    if all(valid):
        shutil.copy2(source / "molecules.csv", target / "molecules.csv")
    else:
        molecules.loc[valid].to_csv(target / "molecules.csv", index=False, lineterminator="\n")
    _gzip_csv(pairs, target / "pairs.csv.gz")
    new_ontology.to_csv(target / "label_ontology.tsv", sep="\t", index=False, lineterminator="\n")
    semantics = copy.deepcopy(read_json(source / "type_semantics.json"))
    semantics["types"] = []
    for original in retained_old:
        rule = copy.deepcopy(source_rules["labels"][str(original)])
        rule["type"] = old_to_new[original]
        rule["original_type_id"] = original
        for runtime_key in ("relation_type", "generic_adverse_effect"):
            rule.pop(runtime_key, None)
        semantics["types"].append(rule)
    semantics["ontology_sha256"] = sha256(target / "label_ontology.tsv")
    semantics["support_qualification"] = {
        "schema_version": SCHEMA, "min_independent_pair_groups": config["min_pairs"],
        "source_ontology_sha256": config["source_snapshot"]["label_ontology.tsv"]["sha256"],
        "source_statements_and_semantic_roles_unchanged": True,
        "numeric_labels_remapped_after_fixed_support_filter": True,
    }
    save_json(target / "type_semantics.json", semantics)
    eligibility = []
    for row in ontology.itertuples(index=False):
        label = int(row.type)
        count = int(support.get(label, 0))
        eligibility.append({"original_type_id": label, "model_type_id": old_to_new.get(label, ""),
                            "template_sha256": row.template_sha256, "independent_pair_support": count,
                            "eligible": int(label in old_to_new),
                            "reason": "retained" if label in old_to_new else ("no_valid_structure_pair" if count == 0 else "below_minimum_pair_support")})
    pd.DataFrame(eligibility).to_csv(catalog / "type_eligibility.tsv", sep="\t", index=False)
    _gzip_csv(scope, catalog / "type_scope_by_pair.csv.gz")
    pd.DataFrame(rejected, columns=["mol_id", "reason"]).to_csv(catalog / "excluded_molecules.tsv", sep="\t", index=False)
    _gzip_csv(structure_exclusions, catalog / "structure_excluded_rows.csv.gz")
    _gzip_csv(excluded_type_rows, catalog / "support_excluded_rows.csv.gz")
    summary = {
        "schema_version": SCHEMA, "status": "completed_support_qualification", "min_pairs": config["min_pairs"],
        "type_support_unit": "distinct unordered exact-structure pair groups with a positive annotation",
        "source_catalog_type_count": len(ontology), "structure_supported_catalog_type_count": len(support),
        "model_type_count": len(retained_old), "source_pair_rows": source_pair_rows,
        "valid_structure_pair_rows_before_support_filter": source_pair_rows - excluded_structure_rows,
        "structure_excluded_rows": excluded_structure_rows, "structure_excluded_pair_groups": excluded_structure_groups,
        "support_excluded_rows": len(excluded_type_rows), "type_supervision_removed_pair_groups": len(removed_type_groups),
        "retained_rows": len(pairs), "retained_pair_groups": int(pairs.pair_group.nunique()),
        "retained_type_pair_groups": len(retained_group_set),
        "retained_severity_pair_groups": int(pairs.loc[pairs.severity_mask.eq("1"), "pair_group"].nunique()),
        "retained_overlap_pair_groups": len(retained_group_set & set(pairs.loc[pairs.severity_mask.eq("1"), "pair_group"])),
        "both_endpoints_have_valid_smiles": True,
        "rdkit_version_used_for_structure_validation": rdBase.rdkitVersion,
        "symmetry_and_direction_roles_inherited_without_changes": True,
        "rare_only_groups_not_converted_to_type_negative_examples": True,
        "valid_severity_preserved_when_type_is_excluded": True,
        "molecules_bytes_reused_unchanged": all(valid),
        "label_mapping_file": "catalog/type_eligibility.tsv",
        "source_type_scope_file": "catalog/type_scope_by_pair.csv.gz",
        "known_type_outside_main_scope_pair_groups": int(scope.only_known_types_outside_main_scope.sum()),
        "source_prepared_modified": False,
        "source_provenance_hash_record_present": (source / "provenance.json").is_file(),
    }
    save_json(target / "audit_summary.json", summary)
    progress.write("validating_filtered_preparation", len(pairs), len(pairs))
    load_prepared(target)
    files = {str(p.relative_to(target)): {"sha256": sha256(p), "bytes": p.stat().st_size}
             for p in sorted(target.rglob("*")) if p.is_file()}
    save_json(target / "provenance.json", {"schema_version": SCHEMA, "status": "prepared_offline",
             "created_at_utc": utc_now(), "source_snapshot": config["source_snapshot"],
             "source_prepared_path_for_provenance_only": str(source), "outputs": files,
             "selection_rule": "global independent positive pair support before partitioning",
             "new_outcome_values_or_template_text_created": False,
             "group_subset_mask_policy": "Remove type supervision from every group without a retained positive; preserve valid severity. Within retained groups, inherit observed directional and symmetric slots for the retained type families.",
             "counts": summary})
    return summary


def _write_split(prepared, destination, config, progress):
    progress.write("loading_filtered_preparation")
    data = load_prepared(prepared)
    progress.write("stratifying_pair_groups", 0, len(data.group_keys))
    memberships = _type_group_membership(data)
    group_split, allocation_audit = stratify_groups(data.group_keys, memberships, data.group_severity,
                                                   data.ontology_ids, config["weights"], config["seed"])
    row_split = group_split[data.group_codes]
    indices = {name: np.flatnonzero(row_split == i).astype(np.int64) for i, name in enumerate(PARTITIONS)}
    seen = np.zeros(len(data.molecules), bool)
    seen[data.a[indices["train"]]] = True; seen[data.b[indices["train"]]] = True
    test = indices["test"]
    seen_count = seen[data.a[test]].astype(np.int8) + seen[data.b[test]].astype(np.int8)
    for suffix, count in (("c1", 2), ("c2", 1), ("c3", 0)):
        indices["test_" + suffix] = test[seen_count == count]
    indices["excluded"] = np.empty(0, np.int64)
    destination.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, rows in indices.items():
        np.save(destination / (name + ".npy"), rows, allow_pickle=False)
        hashes[name + ".npy"] = sha256(destination / (name + ".npy"))
    membership = pd.DataFrame({"pair_group": data.group_keys,
                               "partition": [PARTITIONS[i] for i in group_split],
                               "type_ids": [";".join(map(str, labels)) for labels in memberships],
                               "severity": data.group_severity})
    membership = membership.sort_values("pair_group", kind="stable")
    _gzip_csv(membership, destination / "group_membership.csv.gz")
    per_type = []
    for label in data.ontology_ids:
        counts = allocation_audit["positive_pair_support_by_type"][str(label)]
        per_type.append({"type_id": label, "total_positive_pairs": sum(counts.values()), **counts})
    pd.DataFrame(per_type).to_csv(destination / "per_type_pair_support.tsv", sep="\t", index=False)
    statistics = {"source": _statistics(data, np.arange(len(data.pairs), dtype=np.int64))}
    statistics.update({name: _statistics(data, rows) for name, rows in indices.items()})
    for i, name in enumerate(PARTITIONS):
        statistics[name]["type"]["positive_pair_group_support_by_type_id"] = {
            str(label): allocation_audit["positive_pair_support_by_type"][str(label)][name] for label in data.ontology_ids}
        statistics[name]["type"]["all_retained_types_have_positive_support"] = True
    manifest = {
        "schema_version": "deepddix.split.v1", "scheme": "pair", "protocol": SCHEMA,
        "seed": config["seed"], "n_rows": len(data.pairs), "prepared_file_hashes": data.source_hashes,
        "indices_hashes": hashes,
        "auxiliary_file_hashes": {name: sha256(destination / name) for name in ("group_membership.csv.gz", "per_type_pair_support.tsv")},
        "index_dtype": "int64", "index_unit": "zero_based_physical_CSV_row_position_equal_to_row_id",
        "ratios": {"pair_group_weights": dict(zip(PARTITIONS, config["weights"])),
                   "interpretation": "grouped label stratification with hard positive coverage and proportional integer targets"},
        "ontology": {"type_ids": data.ontology_ids, "n_types": len(data.ontology_ids),
                     "severity_class_names_by_code": {"0": "Minor", "1": "Moderate", "2": "Major"}},
        "split_statistics": statistics, "allocation_audit": allocation_audit,
        "test_strata": {"definition": "endpoint presence in any-task train rows", "C1": "both seen", "C2": "one seen", "C3": "neither seen"},
        "validation_checks": {"every_model_type_positive_in_every_primary_partition": True,
                              "all_directions_and_tasks_of_a_group_share_partition": True,
                              "both_endpoints_have_valid_smiles": True,
                              "all_rows_accounted_for_once_in_primary_partitions": int(sum(len(indices[n]) for n in PARTITIONS)) == len(data.pairs),
                              "test_strata_partition_test": sum(len(indices[n]) for n in ("test_c1", "test_c2", "test_c3")) == len(test)},
        "selection_information": "Source labels determine eligibility and stratification before any training; no model predictions or test scores are used.",
    }
    save_json(destination / "manifest.json", manifest)
    progress.write("stratifying_pair_groups", len(data.group_keys), len(data.group_keys))
    return manifest


def _verify_complete(output, config):
    saved = read_json(output / "protocol_config.json")
    if saved != config:
        raise ProtocolError("Existing protocol output belongs to different frozen inputs or settings")
    prepared = output / "prepared"
    provenance = read_json(prepared / "provenance.json")
    for name, record in provenance["outputs"].items():
        if sha256(prepared / name) != record["sha256"]:
            raise ProtocolError("Completed prepared output changed: " + name)
    from .utils import verify_split
    split = output / "splits" / "pair"
    manifest = verify_split(prepared, split)
    for name, expected in manifest.get("auxiliary_file_hashes", {}).items():
        if sha256(split / name) != expected:
            raise ProtocolError("Completed split audit changed: " + name)
    return read_json(output / "protocol_summary.json")


def prepare_support_protocol(source_prepared, output, min_pairs=10, seed=17, weights=(70, 10, 10, 10)):

    source = Path(source_prepared).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ProtocolError("Protocol output must be separate from the source prepared directory")
    if not isinstance(min_pairs, int) or min_pairs < 4:
        raise ProtocolError("min_pairs must be an integer at least four")
    quotas(min_pairs, weights, minimum=1)
    config = {"schema_version": SCHEMA, "min_pairs": min_pairs, "seed": int(seed),
              "weights": [int(x) for x in weights], "source_snapshot": _source_snapshot(source),
              "source_path_is_not_scientific_identity": True,
              "implementation_hashes": {"prepare_data.py": sha256(Path(__file__).resolve().parent.parent / "prepare_data.py"), **{name: sha256(Path(__file__).with_name(name))
                                        for name in ("dataset.py",)}}}
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "protocol_config.json"
    if config_path.exists():
        if read_json(config_path) != config:
            raise ProtocolError("Output already belongs to a different protocol; use a new directory")
    else:
        allowed_wrapper_files = {".preparation.lock", "preparation_progress.json"}
        if any(p.name not in allowed_wrapper_files for p in output.iterdir()):
            raise ProtocolError("Refusing to write into an unrecognized nonempty output directory")
        save_json(config_path, config)

    import fcntl
    lock = (output / "protocol.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise ProtocolError("Another process is preparing this protocol output")
    progress = Progress(output)
    try:
        if (output / "protocol_summary.json").is_file():
            result = _verify_complete(output, config)
            progress.write("verified_existing_protocol", status="complete")
            return result
        prepared = output / "prepared"
        temporary = output / "prepared.partial"
        if not prepared.is_dir():
            if temporary.exists():
                shutil.rmtree(temporary)
            progress.write("reading_reviewed_prepared_inputs")
            subset = _prepare_subset(source, temporary, config, progress)
            temporary.replace(prepared)
        else:
            provenance = read_json(prepared / "provenance.json")
            if provenance.get("source_snapshot") != config["source_snapshot"]:
                raise ProtocolError("Existing prepared stage belongs to different inputs")
            for name, record in provenance["outputs"].items():
                if sha256(prepared / name) != record["sha256"]:
                    raise ProtocolError("Existing prepared-stage file changed: " + name)
            subset = read_json(prepared / "audit_summary.json")
        split = output / "splits" / "pair"
        partial_split = output / "splits" / "pair.partial"
        if not split.is_dir():
            if partial_split.exists():
                shutil.rmtree(partial_split)
            manifest = _write_split(prepared, partial_split, config, progress)
            partial_split.replace(split)
        else:
            from .utils import verify_split
            manifest = verify_split(prepared, split)
        if _source_snapshot(source) != config["source_snapshot"]:
            raise ProtocolError("Source inputs changed while constructing the protocol")
        result = {"schema_version": SCHEMA, "status": "completed_protocol", **subset,
                  "status": "completed_protocol", "split_seed": config["seed"],
                  "partition_weights": dict(zip(PARTITIONS, config["weights"])),
                  "partition_rows": {name: manifest["split_statistics"][name]["n_rows"] for name in PARTITIONS},
                  "partition_pair_groups": manifest["allocation_audit"]["partition_pair_group_counts"],
                  "all_retained_types_positive_in_train_valid_calibration_test": True,
                  "split_manifest_sha256": sha256(split / "manifest.json"),
                  "prepared_relative_path": "prepared", "split_relative_path": "splits/pair",
                  "models_trained": False, "old_checkpoints_reused": False,
                  "source_license_scope_not_expanded": True}
        save_json(output / "protocol_summary.json", result)
        with contextlib.suppress(FileNotFoundError):
            (output / "FAILED.json").unlink()
        progress.write("completed_protocol", status="complete", model_type_count=result["model_type_count"])
        return result
    except BaseException as exc:
        save_json(output / "FAILED.json", {"schema_version": SCHEMA, "status": "failed_or_interrupted",
                  "error_type": type(exc).__name__, "error": str(exc), "updated_at_utc": utc_now(),
                  "resume": "Rerun the same command; completed stages are checked and reused."})
        progress.write("failed_or_interrupted", status="failed", error=str(exc))
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
