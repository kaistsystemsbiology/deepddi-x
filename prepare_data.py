from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Iterable

PARSER_VERSION = "deepddix.context_slots.v1"
NORMALIZATION_VERSION = "nfkc_casefold_whitespace.v1"
_PLACEHOLDER = re.compile(r"#drug[12]|\[(?:a|b)\]", re.IGNORECASE)


def normalize_text(value: str) -> str:

    if not isinstance(value, str):
        raise TypeError("Text and aliases must be strings")
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _alias_set(values: str | Iterable[str]) -> set[str]:
    if isinstance(values, str):
        values = [values]
    return {normalized for value in values if (normalized := normalize_text(value))}


@dataclass(frozen=True)
class _Family:
    name: str
    expression: str
    symmetric: bool
    source_role: int | None
    target_role: int | None
    target_scope: str
    named_metabolite: bool = False

    @property
    def pattern(self) -> re.Pattern[str]:
        return _PATTERNS[self.name]




_FAMILIES = (
    _Family(
        "combination_risk",
        r"the risk or severity of (?P<effect>.+?) can be (?P<change>increased|decreased) "
        r"when (?P<endpoint1>.+?) is combined with (?P<endpoint2>.+?)\.",
        True, None, None, "combination_effect",
    ),
    _Family(
        "activity_modulation",
        r"(?P<endpoint1>.+?) may (?P<change>increase|decrease) the (?P<effect>.+?) "
        r"activities of (?P<endpoint2>.+?)\.",
        False, 1, 2, "activity_of_role_2",
    ),
    _Family(
        "disposition_modulation",
        r"the (?P<property>metabolism|excretion|bioavailability|protein binding|absorption) "
        r"of (?P<endpoint1>.+?) can be (?P<change>increased|decreased) "
        r"when combined with (?P<endpoint2>.+?)\.",
        False, 2, 1, "disposition_of_role_1",
    ),
    _Family(
        "serum_concentration_modulation",
        r"the serum concentration of (?P<endpoint1>.+?) can be "
        r"(?P<change>increased|decreased) when it is combined with (?P<endpoint2>.+?)\.",
        False, 2, 1, "serum_concentration_of_role_1",
    ),
    _Family(
        "therapeutic_efficacy_modulation",
        r"the therapeutic efficacy of (?P<endpoint1>.+?) can be "
        r"(?P<change>increased|decreased) when used in combination with (?P<endpoint2>.+?)\.",
        False, 2, 1, "therapeutic_efficacy_of_role_1",
    ),
    _Family(
        "diagnostic_effectiveness_modulation",
        r"(?P<endpoint1>.+?) may (?P<change>increase|decrease) effectiveness of "
        r"(?P<endpoint2>.+?) as a diagnostic agent\.",
        False, 1, 2, "diagnostic_effectiveness_of_role_2",
    ),
    _Family(
        "specific_drug_hypersensitivity",
        r"the risk of a hypersensitivity reaction to (?P<endpoint1>.+?) is increased "
        r"when it is combined with (?P<endpoint2>.+?)\.",
        False, 2, 1, "hypersensitivity_to_role_1",
    ),
    _Family(
        "decreased_excretion_rate_consequence",
        r"(?P<endpoint1>.+?) may decrease the excretion rate of (?P<endpoint2>.+?) "
        r"which could result in a higher serum level\.",
        False, 1, 2, "excretion_rate_and_consequence_of_role_2",
    ),
    _Family(
        "increased_excretion_rate_consequence",
        r"(?P<endpoint1>.+?) may increase the excretion rate of (?P<endpoint2>.+?) "
        r"which could result in a lower serum level and potentially a reduction in efficacy\.",
        False, 1, 2, "excretion_rate_and_consequence_of_role_2",
    ),
    _Family(
        "decreased_absorption_consequence",
        r"(?P<endpoint1>.+?) can cause a decrease in the absorption of (?P<endpoint2>.+?) "
        r"resulting in a reduced serum concentration and potentially a decrease in efficacy\.",
        False, 1, 2, "absorption_and_consequence_of_role_2",
    ),
    _Family(
        "increased_absorption_consequence",
        r"(?P<endpoint1>.+?) can cause an increase in the absorption of (?P<endpoint2>.+?) "
        r"resulting in an increased serum concentration and potentially a worsening of adverse effects\.",
        False, 1, 2, "absorption_and_consequence_of_role_2",
    ),
    _Family(
        "generic_active_metabolites_concentration",
        r"the serum concentration of the active metabolites of (?P<endpoint1>.+?) can be "
        r"(?P<change>increased|decreased) when (?P<repeat_endpoint1>.+?) "
        r"is used in combination with (?P<endpoint2>.+?)\.",
        False, 2, 1, "active_metabolites_of_role_1",
    ),
    _Family(
        "generic_active_metabolites_reduced_consequence",
        r"the serum concentration of the active metabolites of (?P<endpoint1>.+?) can be "
        r"reduced when (?P<repeat_endpoint1>.+?) is used in combination with "
        r"(?P<endpoint2>.+?) resulting in a loss in efficacy\.",
        False, 2, 1, "active_metabolites_of_role_1_with_efficacy_consequence",
    ),
    _Family(
        "named_active_metabolite_concentration",
        r"the serum concentration of (?P<metabolite>.+?), an active metabolite of "
        r"(?P<endpoint1>.+?), can be (?P<change>increased|decreased) "
        r"when used in combination with (?P<endpoint2>.+?)\.",
        False, 2, 1, "named_active_metabolite_of_asserted_role_1",
        named_metabolite=True,
    ),
)
_PATTERNS = {family.name: re.compile(family.expression) for family in _FAMILIES}


def _resolve_slot(value: str, owner_aliases: set[str], partner_aliases: set[str]) -> list[str]:

    matches = []
    if value in owner_aliases:
        matches.append("owner")
    if value in partner_aliases:
        matches.append("partner")
    return matches


def _protected_effect_alias_hits(
    match: re.Match[str],
    owner_aliases: set[str],
    partner_aliases: set[str],
) -> list[dict]:








    if "effect" not in match.re.groupindex:
        return []
    effect = match.group("effect")
    effect_start, effect_end = match.span("effect")
    aliases = owner_aliases | partner_aliases
    hits = []
    for alias in sorted(aliases, key=lambda name: (-len(name), name)):
        if alias not in effect:
            continue
        endpoints = [endpoint for endpoint, values in
                     (("owner", owner_aliases), ("partner", partner_aliases)) if alias in values]
        for occurrence in re.finditer(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", effect):
            start, end = occurrence.span()
            hits.append({
                "matched_alias": alias,
                "matched_endpoint_roles": endpoints,
                "protected_field": "effect",
                "effect_span_in_normalized_description": [effect_start, effect_end],
                "alias_span_in_effect": [start, end],
                "alias_span_in_normalized_description": [effect_start + start, effect_start + end],
                "overlaps_another_endpoint_alias_hit": False,
            })
    hits.sort(key=lambda hit: (hit["alias_span_in_effect"][0],
                              -(hit["alias_span_in_effect"][1] - hit["alias_span_in_effect"][0]),
                              hit["matched_alias"]))
    for index, hit in enumerate(hits):
        start, end = hit["alias_span_in_effect"]
        hit["overlaps_another_endpoint_alias_hit"] = any(
            other_index != index and start < other["alias_span_in_effect"][1]
            and other["alias_span_in_effect"][0] < end
            for other_index, other in enumerate(hits)
        )
    return hits


def _render_template(text: str, match: re.Match[str]) -> str:
    replacements = []
    for name, role in (("endpoint1", 1), ("endpoint2", 2), ("repeat_endpoint1", 1)):
        if name in match.re.groupindex:
            begin, end = match.span(name)
            replacements.append((begin, end, f"#Drug{role}"))
    result = []
    cursor = 0
    for begin, end, placeholder in sorted(replacements):
        if begin < cursor:
            raise ValueError("Endpoint slot spans overlap")
        result.extend((text[cursor:begin], placeholder))
        cursor = end
    result.append(text[cursor:])
    return "".join(result)


def parse_description(
    description: str,
    names_a: str | Iterable[str],
    names_b: str | Iterable[str],
) -> dict:




















    text = normalize_text(description)
    owner_aliases = _alias_set(names_a)
    partner_aliases = _alias_set(names_b)
    result = {
        "parser_version": PARSER_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "status": "unresolved",
        "canonical_template": None,
        "family": None,
        "orientation": None,
        "template_role_to_endpoint": {},
        "symmetric": None,
        "source_role": None,
        "target_role": None,
        "captured_endpoint_strings": {},
        "review_reasons": [],
        "normalized_description": text,
        "review_metadata": {
            "endpoint_match_policy": "exact_normalized_full_slot",
            "no_fuzzy_or_elimination_resolution": True,
            "accepted_is_not_semantically_reviewed": True,
            "protected_effect_endpoint_name_review_version": "v1",
            "protected_effect_endpoint_name_review_scope": "endpoint_aliases_in_effect_only",
            "protected_effect_endpoint_name_hits": [],
            "lexical_review_reasons": [],
        },
    }
    if not text:
        result["review_reasons"] = ["empty_description"]
        return result
    matches = [(family, match) for family in _FAMILIES if (match := family.pattern.fullmatch(text))]
    if len(matches) != 1:
        result["review_reasons"] = ["unknown_sentence_grammar" if not matches else "ambiguous_sentence_grammar"]
        result["review_metadata"]["matching_families"] = [family.name for family, _ in matches]
        return result
    family, match = matches[0]
    result.update(family=family.name, symmetric=family.symmetric,
                  source_role=family.source_role, target_role=family.target_role)
    result["review_metadata"]["relation_target_scope"] = family.target_scope
    result["review_metadata"]["protected_fields"] = {
        name: value for name, value in match.groupdict().items()
        if value is not None and name not in {"endpoint1", "endpoint2", "repeat_endpoint1"}
    }
    effect_hits = _protected_effect_alias_hits(match, owner_aliases, partner_aliases)
    advisory_reasons = ["protected_effect_endpoint_name_hit_review"] if effect_hits else []
    result["review_metadata"].update(
        protected_effect_endpoint_name_hits=effect_hits,
        lexical_review_reasons=advisory_reasons,
    )
    slot_names = [name for name in ("endpoint1", "endpoint2", "repeat_endpoint1") if name in match.re.groupindex]
    captures = {name: match.group(name) for name in slot_names}
    result["captured_endpoint_strings"] = captures
    result["review_metadata"]["endpoint_spans_in_normalized_description"] = {
        name: list(match.span(name)) for name in slot_names
    }
    slot_matches = {name: _resolve_slot(value, owner_aliases, partner_aliases)
                    for name, value in captures.items()}
    result["review_metadata"]["endpoint_alias_matches"] = slot_matches
    reasons = []
    for name, identities in slot_matches.items():
        if not identities:
            reasons.append(f"{name}_not_an_exact_alias")
        elif len(identities) > 1:
            reasons.append(f"{name}_alias_ambiguous_between_endpoints")
    if not reasons:
        identity1 = slot_matches["endpoint1"][0]
        identity2 = slot_matches["endpoint2"][0]
        if identity1 == identity2:
            reasons.append("primary_slots_resolve_to_same_endpoint")
        if "repeat_endpoint1" in slot_matches and slot_matches["repeat_endpoint1"][0] != identity1:
            reasons.append("repeated_role1_slot_resolves_to_other_endpoint")
        if not reasons:
            result["template_role_to_endpoint"] = {"1": identity1, "2": identity2}
            result["orientation"] = 1 if identity1 == "owner" else -1
            result["canonical_template"] = _render_template(text, match)
    protected_placeholders = [name for name, value in result["review_metadata"]["protected_fields"].items()
                              if _PLACEHOLDER.search(value)]
    if protected_placeholders:
        reasons.append("literal_placeholder_in_protected_nonendpoint_text")
        result["review_metadata"]["protected_fields_with_placeholders"] = protected_placeholders
    if family.named_metabolite:
        result["status"] = "hold_named_metabolite_parent_review"
        result["review_metadata"].update(
            named_metabolite_text=match.group("metabolite"),
            asserted_parent_string=match.group("endpoint1"),
            metabolite_parent_relation_verified=False,
            source_pharmacology_autoaccepted=False,
        )
        result["review_reasons"] = ["named_metabolite_parent_relation_requires_review", *reasons, *advisory_reasons]
        return result
    if reasons:
        result["status"] = "unresolved"
        result["review_reasons"] = [*reasons, *advisory_reasons]
        if result["canonical_template"] is not None:
            result["review_metadata"]["unaccepted_candidate_template"] = result["canonical_template"]
            result["canonical_template"] = None
        return result
    result["status"] = "accepted"
    result["review_reasons"] = advisory_reasons
    return result


def parse_template_fixture(template: str) -> dict:





    return parse_description(template, ["[A]", "#Drug1"], ["[B]", "#Drug2"])



import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import shutil
import sqlite3
import sys
import tarfile
import time
import xml.etree.ElementTree as ET


SCHEMA_VERSION = 'deepddix.dynamic_type_rebuild.v1'
DB_NAME = 'PRIVATE_sources.sqlite'
CORE_OUTPUTS = ('label_ontology.tsv', 'type_semantics.json', 'events.tsv.gz',
                'all_unresolved.tsv.gz', 'accepted_review_records.tsv.gz',
                'template_review_counts.tsv', 'report.json')


class RebuildError(RuntimeError):
    pass


def stamp():
    return datetime.now(timezone.utc).isoformat()


def json_text(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def sha_text(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def meta_get(connection, key, default=None):
    row = connection.execute('SELECT value FROM metadata WHERE key=?', (key,)).fetchone()
    return json.loads(row[0]) if row else default


def meta_set(connection, key, value):
    connection.execute('INSERT INTO metadata VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                       (key, json_text(value)))


def snapshot(path):
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def atomic_bytes(path, raw):
    temporary = path.with_name('.' + path.name + '.tmp.' + str(os.getpid()))
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n').encode())


@contextmanager
def staged_text(path, compressed=False):
    temporary = path.with_name('.' + path.name + '.tmp.' + str(os.getpid()))
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, 'wb') as binary:
            if compressed:
                with gzip.GzipFile(filename='', fileobj=binary, mode='wb', mtime=0) as zipped:
                    with io.TextIOWrapper(zipped, encoding='utf-8', newline='') as stream:
                        yield stream
            else:
                with io.TextIOWrapper(binary, encoding='utf-8', newline='') as stream:
                    yield stream
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


@contextmanager
def run_lock(output):
    path = output / 'run.lock'
    with path.open('a+', encoding='ascii') as stream:
        path.chmod(0o600)
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RebuildError('Another builder holds the output-directory lock') from error
        stream.seek(0)
        stream.truncate()
        stream.write(str(os.getpid()) + '\n')
        stream.flush()
        yield


class Progress:
    def __init__(self, output, interval):
        self.output, self.interval = output, interval
        self.started = self.phase_started = time.monotonic()
        self.last = 0.0
        self.phase, self.status = 'starting', 'running'
        self.read_bytes = self.total_bytes = 0
        self.observed_drugs = self.committed_drugs = self.committed_records = 0
        self.total_records = None
        self.resume_baseline = 0
        self.current_drug_pending_records = 0
        self.prior_active_seconds = 0.0

    def set_phase(self, phase):
        self.phase, self.phase_started = phase, time.monotonic()
        self.read_bytes = 0
        self.resume_baseline = self.committed_records
        self.update(force=True)

    def update(self, force=False):
        now = time.monotonic()
        if not force and now - self.last < self.interval:
            return
        elapsed = now - self.phase_started
        observed = self.committed_records - self.resume_baseline
        throughput = observed / elapsed if self.phase == 'parse_all_descriptions' and elapsed > 0 and observed > 0 else None
        remaining = self.total_records - self.committed_records if self.total_records is not None else None
        eta = remaining / throughput if throughput and remaining is not None else None
        xml_phase = self.phase in {'index_all_top_level_drug_names', 'parse_all_descriptions', 'verify_input_snapshot_for_resume'}
        value = {'updated_at_utc': stamp(), 'status': self.status, 'phase': self.phase,
                 'attempt_elapsed_seconds': round(now - self.started, 2),
                 'phase_elapsed_seconds': round(elapsed, 2), 'observed_top_level_drugs': self.observed_drugs,
                 'last_committed_drug_ordinal': self.committed_drugs,
                 'committed_source_records': self.committed_records,
                 'expected_source_records': self.total_records,
                 'current_drug_uncommitted_records': self.current_drug_pending_records,
                 'current_file_bytes_read': self.read_bytes, 'current_file_bytes_total': self.total_bytes,
                 'byte_progress_scope': 'XML_input' if xml_phase else 'current_export_file_or_unmeasured',
                 'buffered_XML_bytes_read': self.read_bytes if xml_phase else None,
                 'XML_file_bytes': self.total_bytes if xml_phase else None,
                 'buffered_XML_percent': round(100 * self.read_bytes / self.total_bytes, 2) if xml_phase and self.total_bytes else None,
                 'committed_record_percent': round(100 * self.committed_records / self.total_records, 3) if self.total_records else None,
                 'measured_committed_records_per_second': throughput,
                 'current_parse_stage_eta_seconds': eta,
                 'eta_excludes_exports_and_review': True,
                 'buffered_bytes_are_not_processed_record_completion': True,
                 'checkpoint_scope': 'One complete top-level drug; an interrupted current drug is rolled back'}
        atomic_json(self.output / 'progress.json', value)
        print('REBUILD phase={} status={} committed_drugs={} committed_records={}/{} current_drug_pending={} rate={} parse_eta_s={} current_file_bytes={}/{}'.format(
            self.phase, self.status, self.committed_drugs, self.committed_records,
            self.total_records if self.total_records is not None else 'unknown', self.current_drug_pending_records,
            round(throughput, 1) if throughput else 'unmeasured', round(eta) if eta is not None else 'unmeasured',
            self.read_bytes, self.total_bytes), flush=True)
        self.last = now


class HashingReader:
    def __init__(self, stream, progress):
        self.stream, self.progress = stream, progress
        self.digest, self.bytes = hashlib.sha256(), 0

    def read(self, size=-1):
        block = self.stream.read(size)
        self.digest.update(block)
        self.bytes += len(block)
        self.progress.read_bytes = self.bytes
        self.progress.update()
        return block


def local(tag):
    return tag.rsplit('}', 1)[-1]


def children(element, name):
    return [child for child in element if local(child.tag) == name]


def child_text(element, name):
    found = children(element, name)
    return ''.join(found[0].itertext()).strip() if found else ''


def interaction_entries(drug):
    for block in children(drug, 'drug-interactions'):
        for entry in block:
            if local(entry.tag) == 'drug-interaction':
                yield entry


def stream_drugs(path, progress, result):
    before = snapshot(path)
    progress.total_bytes = before[2]
    depth, root, ordinal = 0, None, 0
    with path.open('rb') as source:
        reader = HashingReader(source, progress)
        for event, element in ET.iterparse(reader, events=('start', 'end')):
            if event == 'start':
                depth += 1
                if root is None:
                    root = element
                    if local(root.tag) != 'drugbank':
                        raise RebuildError('The XML root is not drugbank')
                    result['XML_root_attributes'] = dict(root.attrib)
                continue
            if depth == 2 and local(element.tag) == 'drug':
                ordinal += 1
                progress.observed_drugs = ordinal
                yield ordinal, element
                element.clear()
                root.clear()
                if snapshot(path) != before:
                    raise RebuildError('Input XML changed during parsing')
            depth -= 1
        result.update(sha256=reader.digest.hexdigest(), bytes=reader.bytes, top_level_drugs=ordinal)
    if root is None or ordinal == 0:
        raise RebuildError('No top-level drug records were found')
    if snapshot(path) != before:
        raise RebuildError('Input XML changed during parsing')


def file_sha(path, progress=None):
    before = snapshot(path)
    digest = hashlib.sha256()
    read = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
            read += len(block)
            if progress:
                progress.read_bytes, progress.total_bytes = read, before[2]
                progress.update()
    if snapshot(path) != before or read != before[2]:
        raise RebuildError('File changed while hashing: ' + str(path))
    return digest.hexdigest()


def open_database(path):
    connection = sqlite3.connect(path)
    path.chmod(0o600)
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA journal_mode=WAL')
    connection.execute('PRAGMA synchronous=FULL')
    connection.execute('PRAGMA foreign_keys=ON')
    connection.executescript('''
      CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS drugs(ordinal INTEGER PRIMARY KEY,primary_id TEXT,name TEXT NOT NULL,
        aliases_json TEXT NOT NULL,identifiers_json TEXT NOT NULL,flags_json TEXT NOT NULL,
        interaction_entries INTEGER NOT NULL,description_fields INTEGER NOT NULL,
        missing_description_entries INTEGER NOT NULL,expected_source_records INTEGER NOT NULL);
      CREATE TABLE IF NOT EXISTS identifiers(identifier TEXT NOT NULL,ordinal INTEGER NOT NULL,
        PRIMARY KEY(identifier,ordinal));
      CREATE TABLE IF NOT EXISTS templates(template_sha256 TEXT PRIMARY KEY,sentence TEXT NOT NULL,
        family TEXT NOT NULL,symmetric INTEGER NOT NULL,source_role INTEGER,target_role INTEGER);
      CREATE TABLE IF NOT EXISTS events(event_sha256 TEXT PRIMARY KEY,template_sha256 TEXT NOT NULL,
        drug1_id TEXT NOT NULL,drug2_id TEXT NOT NULL,pair_low TEXT NOT NULL,pair_high TEXT NOT NULL,
        source_count INTEGER NOT NULL);
      CREATE INDEX IF NOT EXISTS events_pair ON events(pair_low,pair_high);
      CREATE TABLE IF NOT EXISTS sources(source_record_id INTEGER PRIMARY KEY,
        owner_ordinal INTEGER NOT NULL,owner_primary_id TEXT,partner_identifier TEXT,partner_primary_id TEXT,
        listed_partner_name TEXT,entry_index INTEGER NOT NULL,description_index INTEGER NOT NULL,
        raw_description TEXT NOT NULL,status TEXT NOT NULL,template_sha256 TEXT,event_sha256 TEXT,
        parser_diagnostics_json TEXT NOT NULL,review_required INTEGER NOT NULL DEFAULT 0,
        accepted_review_flags_json TEXT NOT NULL DEFAULT '[]',
        UNIQUE(owner_ordinal,entry_index,description_index));
      CREATE INDEX IF NOT EXISTS sources_status ON sources(status);
    ''')
    connection.commit()
    return connection


def prepare_names(connection, xml, progress, expected_sha256):
    progress.set_phase('index_all_top_level_drug_names')
    result = {}
    connection.execute('BEGIN')
    try:
        connection.execute('DELETE FROM identifiers')
        connection.execute('DELETE FROM drugs')
        for ordinal, drug in stream_drugs(xml, progress, result):
            id_nodes = children(drug, 'drugbank-id')
            identifiers = sorted({''.join(node.itertext()).strip() for node in id_nodes if ''.join(node.itertext()).strip()})
            primary = [''.join(node.itertext()).strip() for node in id_nodes
                       if node.attrib.get('primary', '').lower() == 'true' and ''.join(node.itertext()).strip()]
            flags = []
            primary_id = primary[0] if len(primary) == 1 else None
            if not primary and len(identifiers) == 1:
                primary_id = identifiers[0]
                flags.append('sole_identifier_used_without_primary_attribute')
            if primary_id is None:
                flags.append('missing_or_ambiguous_primary_identifier')
            name = child_text(drug, 'name')
            aliases = {name} if name else set()
            for block in children(drug, 'synonyms'):
                aliases.update(''.join(node.itertext()).strip() for node in children(block, 'synonym'))
            aliases.discard('')
            entries = fields = missing = records = 0
            for entry in interaction_entries(drug):
                entries += 1
                descriptions = children(entry, 'description')
                fields += len(descriptions)
                missing += int(not descriptions)
                records += len(descriptions) if descriptions else 1
            connection.execute('INSERT INTO drugs VALUES (?,?,?,?,?,?,?,?,?,?)',
                (ordinal, primary_id, name, json_text(sorted(aliases)), json_text(identifiers), json_text(flags),
                 entries, fields, missing, records))
            connection.executemany('INSERT INTO identifiers VALUES (?,?)', [(identifier, ordinal) for identifier in identifiers])
            progress.update()
        if expected_sha256 and result['sha256'] != expected_sha256.lower():
            raise RebuildError('Input SHA256 differs from the supplied expected snapshot')
        meta_set(connection, 'input_snapshot', result)
        meta_set(connection, 'names_complete', True)
        meta_set(connection, 'committed_drug_ordinal', 0)
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    return result


def load_names(connection):
    names = {}
    for row in connection.execute('SELECT * FROM drugs ORDER BY ordinal'):
        names[row['ordinal']] = {'primary_id': row['primary_id'], 'name': row['name'],
            'aliases': json.loads(row['aliases_json']), 'flags': json.loads(row['flags_json']),
            'expected_source_records': row['expected_source_records']}
    identifiers = defaultdict(list)
    for row in connection.execute('SELECT * FROM identifiers'):
        identifiers[row['identifier']].append(row['ordinal'])
    return names, identifiers


def validate_parser_result(result):
    sentence = result.get('canonical_template')
    roles = result.get('template_role_to_endpoint', {})
    if not isinstance(sentence, str) or '#Drug1' not in sentence or '#Drug2' not in sentence:
        raise RebuildError('Accepted parser result has an invalid canonical template')
    if set(roles) != {'1', '2'} or set(roles.values()) != {'owner', 'partner'}:
        raise RebuildError('Accepted parser result does not resolve both endpoint roles')
    if type(result.get('symmetric')) is not bool or not result.get('family'):
        raise RebuildError('Accepted parser result is missing family/symmetry metadata')
    source, target = result.get('source_role'), result.get('target_role')
    if result['symmetric']:
        if source is not None or target is not None:
            raise RebuildError('Symmetric parser result must not assign directed actor roles')
    elif {source, target} != {1, 2}:
        raise RebuildError('Directed parser result must identify distinct source and target roles')


def process_drug(connection, ordinal, element, names, identifiers, progress):
    owner = names[ordinal]
    owner_id = owner['primary_id']
    records = 0
    owner_reasons = []
    if owner_id is None:
        owner_reasons.append('owner_primary_identifier_unresolved')
    elif len(identifiers.get(owner_id, [])) != 1:
        owner_reasons.append('owner_identifier_ambiguous')
    for entry_index, entry in enumerate(interaction_entries(element), 1):
        partner_identifier = child_text(entry, 'drugbank-id')
        listed_name = child_text(entry, 'name')
        matches = identifiers.get(partner_identifier, [])
        partner = names[matches[0]] if len(matches) == 1 else None
        partner_id = partner['primary_id'] if partner else None
        identity_reasons = list(owner_reasons)
        if not matches:
            identity_reasons.append('partner_identifier_unresolved')
        elif len(matches) > 1:
            identity_reasons.append('partner_identifier_ambiguous')
        elif partner_id is None:
            identity_reasons.append('partner_primary_identifier_unresolved')
        elif len(identifiers.get(partner_id, [])) != 1:
            identity_reasons.append('partner_primary_identifier_ambiguous')
        if owner_id is not None and owner_id == partner_id:
            identity_reasons.append('self_pair_requires_review')
        partner_aliases = list(partner['aliases']) if partner else []
        if listed_name:
            partner_aliases.append(listed_name)
        descriptions = children(entry, 'description')
        for index, node in enumerate(descriptions or [None], 1):
            raw = ''.join(node.itertext()) if node is not None else ''
            result = parse_description(raw, owner['aliases'], partner_aliases)
            result = dict(result)
            reasons = list(result.get('review_reasons', [])) + identity_reasons
            if node is None:
                reasons.append('missing_description_field')
            if identity_reasons or node is None:
                result['status'] = 'unresolved_identity_or_missing_description'
            result['review_reasons'] = sorted(set(reasons))
            result['owner_identity_flags'] = owner['flags']
            result['partner_identity_flags'] = partner['flags'] if partner else []
            status = result.get('status', 'unresolved')
            review_flags = []
            if status == 'accepted':
                review_flags = sorted(set(result.get('review_reasons', []) +
                    result.get('review_metadata', {}).get('lexical_review_reasons', [])))
            template_sha = event_sha = None
            if status == 'accepted':
                validate_parser_result(result)
                template_sha = sha_text(result['canonical_template'])
                semantic = (template_sha, result['canonical_template'], result['family'], int(result['symmetric']),
                            result.get('source_role'), result.get('target_role'))
                existing = connection.execute('SELECT * FROM templates WHERE template_sha256=?', (template_sha,)).fetchone()
                if existing is not None and tuple(existing) != semantic:
                    raise RebuildError('Canonical template has inconsistent semantic metadata')
                connection.execute('INSERT OR IGNORE INTO templates VALUES (?,?,?,?,?,?)', semantic)
                ids = {'owner': owner_id, 'partner': partner_id}
                drug1 = ids[result['template_role_to_endpoint']['1']]
                drug2 = ids[result['template_role_to_endpoint']['2']]
                pair_low, pair_high = sorted((drug1, drug2))
                if result['symmetric']:
                    drug1, drug2 = pair_low, pair_high
                event_sha = sha_text(json_text([template_sha, drug1, drug2]))
                connection.execute('''INSERT INTO events VALUES (?,?,?,?,?,?,1)
                    ON CONFLICT(event_sha256) DO UPDATE SET source_count=source_count+1''',
                    (event_sha, template_sha, drug1, drug2, pair_low, pair_high))
            connection.execute('''INSERT INTO sources(owner_ordinal,owner_primary_id,partner_identifier,
                partner_primary_id,listed_partner_name,entry_index,description_index,raw_description,status,
                template_sha256,event_sha256,parser_diagnostics_json,review_required,accepted_review_flags_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                (ordinal, owner_id, partner_identifier, partner_id, listed_name, entry_index,
                 index if node is not None else 0, raw, status, template_sha, event_sha, json_text(result),
                 int(bool(review_flags)), json_text(review_flags)))
            records += 1
            progress.current_drug_pending_records = records
            progress.update()
    if records != owner['expected_source_records']:
        raise RebuildError('Per-drug source count differs from the first-pass inventory')
    return records


def read_catalog(path):
    if path is None:
        return set(), None
    path = Path(path).expanduser().resolve()
    digest = file_sha(path)
    if path.suffix.lower() == '.json':
        value = json.loads(path.read_text(encoding='utf-8-sig'))
        rows = value.get('templates', []) if isinstance(value, dict) else value
    else:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream, delimiter='\t'))
    if not isinstance(rows, list):
        raise RebuildError('Reviewed catalog must contain a list of templates')
    keys = set()
    catalog_statuses = Counter()
    for row in rows:
        if isinstance(row, str):
            sentence, key = row, None
        elif isinstance(row, dict):
            sentence = next((row.get(field) for field in ('canonical_template', 'sentence',
                'canonical_AB_text_display', 'original_template', 'canonical_lookup_text') if row.get(field)), None)
            key = row.get('template_sha256')
        else:
            catalog_statuses['unsupported_catalog_row'] += 1
            continue
        if sentence:
            parsed = parse_template_fixture(sentence)
            catalog_statuses[parsed['status']] += 1
            if parsed['status'] == 'accepted':
                keys.add(sha_text(parsed['canonical_template']))
        elif key and len(key) == 64 and all(c in '0123456789abcdefABCDEF' for c in key):
            keys.add(key.lower())
            catalog_statuses['hash_only_canonical_key_declared'] += 1
        else:
            catalog_statuses['missing_usable_template'] += 1
    return keys, {'path': str(path), 'sha256': digest, 'template_keys': len(keys), 'used_as_filter': False,
        'catalog_rows': len(rows), 'comparison_parse_status_counts': dict(catalog_statuses),
        'comparison_normalization': 'parse_template_fixture; accepted canonical text is hashed; supplied display hashes do not constrain production acceptance'}


def scalar(connection, sql):
    return int(connection.execute(sql).fetchone()[0])


def export_results(connection, output, progress, catalog_keys, catalog_info):
    progress.set_phase('export_dynamic_ontology_and_events')
    templates = [dict(row) for row in connection.execute('SELECT * FROM templates ORDER BY template_sha256')]
    label_by_sha = {row['template_sha256']: index for index, row in enumerate(templates)}
    with staged_text(output / 'label_ontology.tsv') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['type', 'sentence', 'template_sha256', 'family', 'symmetric', 'source_role', 'target_role'])
        for row in templates:
            writer.writerow([label_by_sha[row['template_sha256']], row['sentence'], row['template_sha256'],
                             row['family'], bool(row['symmetric']), row['source_role'], row['target_role']])
    ontology_sha = file_sha(output / 'label_ontology.tsv')
    semantics = {'schema_version': SCHEMA_VERSION, 'ontology_file': 'label_ontology.tsv',
        'ontology_sha256': ontology_sha, 'label_index_base': 0,
        'label_assignment': 'Consecutive indices of the sorted canonical-template SHA256 keys',
        'parser_version': PARSER_VERSION,
        'code_identity': meta_get(connection, 'code_identity'), 'training_ready': False,
        'role_policy': 'Drug1/Drug2 follow parsed sentence slots; directed actor and affected IDs follow source_role/target_role; symmetric events sort endpoint IDs',
        'types': [{'type': label_by_sha[row['template_sha256']], **row,
                   'reviewed_catalog_match': row['template_sha256'] in catalog_keys} for row in templates]}
    atomic_json(output / 'type_semantics.json', semantics)
    with staged_text(output / 'events.tsv.gz', compressed=True) as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['event_sha256', 'drug1_id', 'drug2_id', 'type', 'template_sha256',
                         'source_count', 'symmetric', 'actor_drug_id', 'affected_drug_id'])
        query = '''SELECT e.*,t.symmetric,t.source_role,t.target_role FROM events e
                   JOIN templates t USING(template_sha256) ORDER BY e.event_sha256'''
        for row in connection.execute(query):
            role_ids = {1: row['drug1_id'], 2: row['drug2_id']}
            writer.writerow([row['event_sha256'], row['drug1_id'], row['drug2_id'],
                label_by_sha[row['template_sha256']], row['template_sha256'], row['source_count'],
                bool(row['symmetric']), role_ids.get(row['source_role'], ''), role_ids.get(row['target_role'], '')])
            progress.update()
    progress.set_phase('export_every_unresolved_source_record')
    with staged_text(output / 'all_unresolved.tsv.gz', compressed=True) as stream:
        writer = csv.writer(stream, delimiter='\t')
        columns = ['source_record_id', 'owner_ordinal', 'owner_primary_id', 'partner_identifier',
                   'partner_primary_id', 'listed_partner_name', 'entry_index', 'description_index',
                   'raw_description', 'status', 'parser_diagnostics_json']
        writer.writerow(columns)
        for row in connection.execute("SELECT " + ','.join(columns) + " FROM sources WHERE status!='accepted' ORDER BY source_record_id"):
            writer.writerow(tuple(row))
            progress.update()
    progress.set_phase('export_all_accepted_records_requiring_name_review')
    review_counts, review_flag_counts = Counter(), defaultdict(Counter)
    with staged_text(output / 'accepted_review_records.tsv.gz', compressed=True) as stream:
        writer = csv.writer(stream, delimiter='\t')
        columns = ['source_record_id', 'owner_ordinal', 'owner_primary_id', 'partner_identifier',
                   'partner_primary_id', 'listed_partner_name', 'entry_index', 'description_index',
                   'raw_description', 'status', 'template_sha256', 'event_sha256',
                   'accepted_review_flags_json', 'parser_diagnostics_json']
        writer.writerow(columns)
        for row in connection.execute('SELECT ' + ','.join(columns) + " FROM sources WHERE status='accepted' AND review_required=1 ORDER BY source_record_id"):
            writer.writerow(tuple(row))
            key = row['template_sha256']
            review_counts[key] += 1
            review_flag_counts[key].update(json.loads(row['accepted_review_flags_json']))
            progress.update()
    type_counts = {row[0]: (row[1], row[2]) for row in connection.execute(
        'SELECT template_sha256,SUM(source_count),COUNT(*) FROM events GROUP BY template_sha256')}
    type_pair_counts = {row[0]: row[1] for row in connection.execute('''SELECT template_sha256,COUNT(*) FROM
        (SELECT DISTINCT template_sha256,pair_low,pair_high FROM events) GROUP BY template_sha256''')}
    with staged_text(output / 'template_review_counts.tsv') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['type', 'template_sha256', 'accepted_source_records', 'unique_events', 'distinct_unordered_pairs',
                         'accepted_name_review_source_records', 'review_flags_and_record_counts_json',
                         'reviewed_catalog_match', 'semantically_reviewed'])
        for row in templates:
            key = row['template_sha256']
            writer.writerow([label_by_sha[key], key, *type_counts[key], type_pair_counts[key], review_counts[key],
                             json_text(dict(review_flag_counts[key])), key in catalog_keys, False])
    progress.set_phase('validate_source_accounting')
    total = scalar(connection, 'SELECT COUNT(*) FROM sources')
    expected = scalar(connection, 'SELECT COALESCE(SUM(expected_source_records),0) FROM drugs')
    accepted = scalar(connection, "SELECT COUNT(*) FROM sources WHERE status='accepted'")
    unresolved = scalar(connection, "SELECT COUNT(*) FROM sources WHERE status!='accepted'")
    event_count = scalar(connection, 'SELECT COUNT(*) FROM events')
    event_sources = scalar(connection, 'SELECT COALESCE(SUM(source_count),0) FROM events')
    statuses = {row[0]: row[1] for row in connection.execute('SELECT status,COUNT(*) FROM sources GROUP BY status')}
    checks = {'source_rows_equal_first_pass_expected': total == expected,
              'accepted_plus_unresolved_equal_total': accepted + unresolved == total,
              'independent_status_counts_cover_total': sum(statuses.values()) == total,
              'event_source_counts_equal_accepted_sources': event_sources == accepted,
              'every_accepted_source_has_event': scalar(connection, "SELECT COUNT(*) FROM sources s LEFT JOIN events e USING(event_sha256) WHERE s.status='accepted' AND e.event_sha256 IS NULL") == 0,
              'no_unresolved_source_has_an_event': scalar(connection, "SELECT COUNT(*) FROM sources WHERE status!='accepted' AND event_sha256 IS NOT NULL") == 0,
              'all_top_level_drugs_committed': meta_get(connection, 'committed_drug_ordinal') == scalar(connection, 'SELECT COUNT(*) FROM drugs'),
              'label_indices_derived_from_same_template_mapping': len(label_by_sha) == len(templates)}
    if not all(checks.values()):
        raise RebuildError('Source conservation or event/label accounting failed')
    pair_distribution = list(connection.execute('''SELECT distinct_types,COUNT(*) AS pairs FROM
       (SELECT COUNT(DISTINCT template_sha256) AS distinct_types FROM events GROUP BY pair_low,pair_high)
       GROUP BY distinct_types ORDER BY distinct_types'''))
    report = {'schema_version': SCHEMA_VERSION, 'status': 'completed_type_rebuild', 'completed_at_utc': stamp(),
        'input_snapshot': meta_get(connection, 'input_snapshot'), 'second_pass_snapshot': meta_get(connection, 'second_pass_snapshot'),
        'XML_path': meta_get(connection, 'XML_path'),
        'code_identity': meta_get(connection, 'code_identity'), 'reviewed_catalog': catalog_info,
        'top_level_drug_records': scalar(connection, 'SELECT COUNT(*) FROM drugs'),
        'raw_interaction_entries': scalar(connection, 'SELECT COALESCE(SUM(interaction_entries),0) FROM drugs'),
        'raw_description_fields': scalar(connection, 'SELECT COALESCE(SUM(description_fields),0) FROM drugs'),
        'missing_description_entries': scalar(connection, 'SELECT COALESCE(SUM(missing_description_entries),0) FROM drugs'),
        'all_source_records': total, 'accepted_source_records': accepted, 'unresolved_source_records': unresolved,
        'accepted_records_requiring_lexical_name_review': sum(review_counts.values()),
        'accepted_templates_with_lexical_name_review': sum(count > 0 for count in review_counts.values()),
        'grammar_accepted_does_not_mean_semantically_reviewed': True,
        'source_status_counts': statuses, 'dynamic_type_count': len(templates), 'unique_events': event_count,
        'duplicate_accepted_source_records_collapsed': accepted - event_count,
        'unique_accepted_unordered_pairs': sum(row[1] for row in pair_distribution),
        'multi_label_pair_count': sum(row[1] for row in pair_distribution if row[0] > 1),
        'distinct_type_count_per_unordered_pair_distribution': {str(row[0]): row[1] for row in pair_distribution},
        'multi_assertion_pair_count': scalar(connection, 'SELECT COUNT(*) FROM (SELECT 1 FROM events GROUP BY pair_low,pair_high HAVING COUNT(*)>1)'),
        'new_templates_not_in_reviewed_catalog': sum(row['template_sha256'] not in catalog_keys for row in templates),
        'reviewed_catalog_only_compared_never_filtered': True, 'ontology_sha256': ontology_sha,
        'accounting_checks': checks, 'training_ready': False,
        'training_readiness_pending': ['Review newly observed template semantics and all held/unresolved evidence',
            'Resolve role/schema integration with downstream models', 'Build structure-eligible data and leakage-controlled splits'],
        'predefined_type_count_or_vocabulary_gate_used': False, 'SMILES_or_structure_filter_used': False,
        'multi_label_assertions_discarded_for_single_labelness': False,
        'full_raw_source_database': DB_NAME, 'complete_unresolved_export': 'all_unresolved.tsv.gz',
        'unresolved_export_is_sampled': False, 'raw_descriptions_truncated': False,
        'complete_accepted_name_review_export': 'accepted_review_records.tsv.gz',
        'attempt_elapsed_seconds_before_final_hashing': round(time.monotonic() - progress.started, 3),
        'cumulative_active_seconds_before_final_hashing': round(progress.prior_active_seconds + time.monotonic() - progress.started, 3),
        'source_database_bytes_main_plus_WAL_at_report': sum(path.stat().st_size for path in
            (output / DB_NAME, output / (DB_NAME + '-wal')) if path.is_file()),
        'output_directory_disk_free_bytes_at_report': shutil.disk_usage(output).free,
        'checkpoint_policy': 'One top-level drug per SQLite transaction; incomplete drug rolls back',
        'model_training_executed': False, 'GPU_accessed': False, 'network_accessed': False,
        'scientific_input_modified': False, 'notebook_executed': False,
        'limitations': ['Lexical template IDs are not automatically certified clinical interaction classes',
            'XML filename and metadata do not independently verify release identity or usage permission',
            'No claim of clinical completeness is made for unresolved or held descriptions']}
    atomic_json(output / 'report.json', report)
    progress.set_phase('hash_exported_files')
    hashes = {name: {'sha256': file_sha(output / name, progress), 'bytes': (output / name).stat().st_size} for name in CORE_OUTPUTS}
    atomic_json(output / 'output_manifest.json', {'schema_version': SCHEMA_VERSION, 'files': hashes})
    meta_set(connection, 'completed_outputs', hashes)
    meta_set(connection, 'completed', True)
    connection.commit()
    return report


def build(xml, output, resume=False, expected_sha256=None, reviewed_catalog=None, progress_interval=5.0):
    xml, output = Path(xml).expanduser().resolve(), Path(output).expanduser().resolve()
    if not xml.is_file():
        raise RebuildError('Explicit XML input does not exist')
    if progress_interval <= 0:
        raise RebuildError('Progress interval must be positive')
    if expected_sha256 is not None and (len(expected_sha256) != 64 or any(c not in '0123456789abcdefABCDEF' for c in expected_sha256)):
        raise RebuildError('Expected SHA256 must be 64 hexadecimal characters')
    if output.exists() and not resume:
        raise RebuildError('Output exists; use --resume for this run or select a new directory')
    if resume and not (output / DB_NAME).is_file():
        raise RebuildError('No resumable source database exists in the selected output directory')
    output.mkdir(parents=True, exist_ok=resume, mode=0o700)
    output.chmod(0o700)
    with run_lock(output):
        progress = Progress(output, progress_interval)
        connection = open_database(output / DB_NAME)
        try:
            progress.prior_active_seconds = meta_get(connection, 'cumulative_active_seconds', 0.0)
            catalog_keys, catalog_info = read_catalog(reviewed_catalog)
            identity = {'schema_version': SCHEMA_VERSION, 'builder_sha256': file_sha(Path(__file__).resolve()),
                        'parser_sha256': file_sha(Path(__file__).resolve()),
                        'parser_version': PARSER_VERSION,
                        'catalog_sha256': catalog_info['sha256'] if catalog_info else None,
                        'configuration': {'structure_filter': False, 'source_scope': 'all_top_level_drug_DDI_description_fields',
                                          'alias_sources': ['canonical_name', 'synonyms', 'listed_partner_name']}}
            if resume:
                if meta_get(connection, 'code_identity') != identity:
                    raise RebuildError('Resume rejected: builder/parser/catalog/config identity changed')
                if meta_get(connection, 'XML_path') != str(xml):
                    raise RebuildError('Resume rejected: explicit XML path changed')
                if meta_get(connection, 'input_snapshot_invalid', False):
                    raise RebuildError('This run observed an input snapshot mismatch; use a new output directory')
                if meta_get(connection, 'names_complete', False):
                    progress.set_phase('verify_input_snapshot_for_resume')
                    current_sha = file_sha(xml, progress)
                    if current_sha != meta_get(connection, 'input_snapshot')['sha256']:
                        raise RebuildError('Resume rejected: XML content SHA256 changed')
                    if expected_sha256 and current_sha != expected_sha256.lower():
                        raise RebuildError('Resume rejected: expected XML SHA256 differs')
            else:
                meta_set(connection, 'code_identity', identity)
                meta_set(connection, 'XML_path', str(xml))
                meta_set(connection, 'created_at_utc', stamp())
                connection.commit()
            if meta_get(connection, 'completed', False):
                progress.set_phase('verify_completed_outputs')
                for name, facts in meta_get(connection, 'completed_outputs').items():
                    if not (output / name).is_file() or file_sha(output / name, progress) != facts['sha256']:
                        raise RebuildError('Completed output verification failed: ' + name)
                report = json.loads((output / 'report.json').read_text())
                progress.committed_records = report['all_source_records']
                progress.committed_drugs = report['top_level_drug_records']
                progress.total_records = report['all_source_records']
                progress.status = 'completed_verified_noop'
                progress.update(force=True)
                return report
            if not meta_get(connection, 'names_complete', False):
                prepare_names(connection, xml, progress, expected_sha256)
            names, identifiers = load_names(connection)
            progress.total_records = sum(item['expected_source_records'] for item in names.values())
            progress.committed_drugs = meta_get(connection, 'committed_drug_ordinal', 0)
            progress.committed_records = scalar(connection, 'SELECT COUNT(*) FROM sources')
            if not meta_get(connection, 'parse_complete', False):
                cursor = progress.committed_drugs
                progress.set_phase('parse_all_descriptions')
                second_snapshot = {}
                for ordinal, drug in stream_drugs(xml, progress, second_snapshot):
                    if ordinal <= cursor:
                        continue
                    connection.execute('BEGIN')
                    try:
                        count = process_drug(connection, ordinal, drug, names, identifiers, progress)
                        meta_set(connection, 'committed_drug_ordinal', ordinal)
                        meta_set(connection, 'cumulative_active_seconds', progress.prior_active_seconds + time.monotonic() - progress.started)
                        connection.commit()
                    except BaseException:
                        connection.rollback()
                        raise
                    progress.committed_drugs = ordinal
                    progress.committed_records += count
                    progress.current_drug_pending_records = 0
                    progress.update()
                first = meta_get(connection, 'input_snapshot')
                if second_snapshot['sha256'] != first['sha256'] or second_snapshot['top_level_drugs'] != first['top_level_drugs']:
                    meta_set(connection, 'input_snapshot_invalid', True)
                    connection.commit()
                    raise RebuildError('Second XML pass does not match the first-pass snapshot')
                meta_set(connection, 'parse_complete', True)
                meta_set(connection, 'second_pass_snapshot', second_snapshot)
                connection.commit()
            report = export_results(connection, output, progress, catalog_keys, catalog_info)
            progress.status = 'completed'
            progress.phase = 'completed'
            progress.update(force=True)
            return report
        except BaseException as error:
            connection.rollback()
            if isinstance(error, RebuildError) and ('Input XML changed' in str(error) or 'Second XML pass does not match' in str(error)):
                meta_set(connection, 'input_snapshot_invalid', True)
            meta_set(connection, 'cumulative_active_seconds', progress.prior_active_seconds + time.monotonic() - progress.started)
            connection.commit()
            progress.committed_drugs = meta_get(connection, 'committed_drug_ordinal', 0)
            progress.committed_records = scalar(connection, 'SELECT COUNT(*) FROM sources')
            progress.current_drug_pending_records = 0
            progress.status = 'interrupted_resumable' if isinstance(error, KeyboardInterrupt) else 'failed_or_blocked'
            progress.update(force=True)
            atomic_json(output / 'last_attempt_status.json', {'status': progress.status, 'error_type': type(error).__name__,
                'message': str(error), 'last_committed_drug_ordinal': progress.committed_drugs,
                'committed_source_records': progress.committed_records, 'updated_at_utc': stamp()})
            raise
        finally:
            connection.rollback()
            connection.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            connection.close()





import csv
import gzip
import hashlib
import json
from pathlib import Path
import re

SCHEMA = 'deepddix.dynamic_type_rebuild.v1'
REVIEW_SCHEMA = 'deepddix.template_semantics_review.v1'
REQUIRED_FILES = ('report.json', 'label_ontology.tsv', 'type_semantics.json',
                  'events.tsv.gz', 'all_unresolved.tsv.gz', 'accepted_review_records.tsv.gz')
EVENT_COLUMNS = {'event_sha256', 'drug1_id', 'drug2_id', 'type', 'template_sha256',
                 'source_count', 'symmetric', 'actor_drug_id', 'affected_drug_id'}
GENERIC_SENTENCE = re.compile(
    r'^the risk or severity of adverse effects can be (increased|decreased) '
    r'when #drug1 is combined with #drug2\.$')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def is_generic_adverse_effect(sentence):
    return bool(GENERIC_SENTENCE.fullmatch(' '.join(str(sentence).casefold().split())))


def boolean(value):
    if value is True or value == 1 or value in ('True', 'true', '1'):
        return True
    if value is False or value == 0 or value in ('False', 'false', '0'):
        return False
    raise ValueError('Invalid semantic Boolean value')


def normalize_semantics(ontology_path, sidecar_path=None):

    ontology_path = Path(ontology_path)
    sidecar_path = Path(sidecar_path) if sidecar_path else ontology_path.with_name('type_semantics.json')
    source = read_json(sidecar_path)
    if source.get('schema_version') != SCHEMA or source.get('label_index_base') != 0:
        raise ValueError('Unsupported rebuilt type semantic schema or index base')
    ontology_hash = digest(ontology_path)
    if source.get('ontology_sha256') != ontology_hash:
        raise ValueError('Rebuilt ontology does not match its semantic sidecar')
    with ontology_path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        columns = {'type', 'sentence', 'template_sha256', 'family', 'symmetric', 'source_role', 'target_role'}
        if not columns.issubset(reader.fieldnames or []):
            raise ValueError('Rebuilt ontology is missing role or template identity fields')
        rows = list(reader)
    identifiers = [int(row['type']) for row in rows]
    if not rows or identifiers != list(range(len(rows))):
        raise ValueError('Rebuilt ontology must use contiguous numeric IDs 0..K-1 in file order')
    raw_types = source.get('types')
    if not isinstance(raw_types, list) or [row.get('type') for row in raw_types] != identifiers:
        raise ValueError('Rebuilt ontology and semantic type membership differ')
    labels = {}
    hashes = []
    for row, rule in zip(rows, raw_types):
        label = int(row['type'])
        sentence = row['sentence']
        key = hashlib.sha256(sentence.encode('utf-8')).hexdigest()
        if row['template_sha256'] != key or rule.get('template_sha256') != key:
            raise ValueError('Canonical statement hash mismatch for type ' + str(label))
        if '#Drug1' not in sentence or '#Drug2' not in sentence:
            raise ValueError('Type statement lacks exact sentence-slot placeholders')
        if sentence != rule.get('sentence') or row['family'] != rule.get('family'):
            raise ValueError('Type statement or family differs between ontology and semantics')
        symmetric = boolean(row['symmetric'])
        if symmetric != boolean(rule.get('symmetric')):
            raise ValueError('Type symmetry differs between ontology and semantics')
        source_role = int(row['source_role']) if row['source_role'] else None
        target_role = int(row['target_role']) if row['target_role'] else None
        if (source_role, target_role) != (rule.get('source_role'), rule.get('target_role')):
            raise ValueError('Type direction roles differ between ontology and semantics')
        if symmetric and (source_role is not None or target_role is not None):
            raise ValueError('Symmetric statements cannot carry directed roles')
        if not symmetric and {source_role, target_role} != {1, 2}:
            raise ValueError('Directed statements require distinct source and target sentence roles')
        labels[str(label)] = {**rule, 'symmetric': symmetric, 'relation_type': key,
                              'generic_adverse_effect': is_generic_adverse_effect(sentence)}
        hashes.append(key)
    if hashes != sorted(set(hashes)):
        raise ValueError('Dynamic labels must follow unique sorted canonical-template SHA256 keys')
    return {'schema_version': SCHEMA, 'ontology_sha256': ontology_hash,
            'label_index_base': 0, 'labels': labels,
            'symmetric_type_ids': [i for i in identifiers if labels[str(i)]['symmetric']],
            'directional_type_ids': [i for i in identifiers if not labels[str(i)]['symmetric']],
            'generic_type_ids': [i for i in identifiers if labels[str(i)]['generic_adverse_effect']],
            'upstream_training_ready': source.get('training_ready'),
            'role_policy': source.get('role_policy'), 'parser_version': source.get('parser_version'),
            'raw_semantics_sha256': digest(sidecar_path)}


def load_rebuild(directory, review_path, xml_sha256=None):

    directory = Path(directory).expanduser().resolve()
    if review_path is None:
        raise ValueError('--type-review-decisions is required for rebuilt type training')
    review_path = Path(review_path).expanduser().resolve()
    manifest_path = directory / 'output_manifest.json'
    manifest = read_json(manifest_path)
    if manifest.get('schema_version') != SCHEMA:
        raise ValueError('Unsupported type rebuild output manifest')
    records = manifest.get('files', {})
    for name in REQUIRED_FILES:
        path = directory / name
        expected = records.get(name)
        if not isinstance(expected, dict) or not path.is_file():
            raise ValueError('Authoritative type rebuild output is missing: ' + name)
        if path.stat().st_size != expected.get('bytes') or digest(path) != expected.get('sha256'):
            raise ValueError('Authoritative type rebuild output changed: ' + name)
    report = read_json(directory / 'report.json')
    if report.get('schema_version') != SCHEMA or report.get('status') != 'completed_type_rebuild':
        raise ValueError('Type rebuild is not complete')
    checks = report.get('accounting_checks', {})
    if not checks or any(value is not True for value in checks.values()):
        raise ValueError('Type rebuild source accounting did not pass')
    if report['accepted_source_records'] + report['unresolved_source_records'] != report['all_source_records']:
        raise ValueError('Type rebuild accepted and unresolved source totals do not reconcile')
    first_hash = report.get('input_snapshot', {}).get('sha256')
    if not first_hash or report.get('second_pass_snapshot', {}).get('sha256') != first_hash:
        raise ValueError('Type rebuild XML snapshots differ')
    if xml_sha256 is not None and first_hash != xml_sha256:
        raise ValueError('Structure XML SHA256 differs from the authoritative raw type rebuild')
    rules = normalize_semantics(directory / 'label_ontology.tsv')
    if len(rules['labels']) != report.get('dynamic_type_count') or report.get('ontology_sha256') != rules['ontology_sha256']:
        raise ValueError('Type rebuild report and ontology membership differ')
    review = read_json(review_path)
    if (review.get('schema_version') != REVIEW_SCHEMA
            or review.get('decision') != 'approved_for_source_annotation_training'
            or review.get('ontology_sha256') != rules['ontology_sha256']
            or review.get('accepted_type_ids') != list(range(len(rules['labels'])))):
        raise ValueError('Explicit review does not approve the exact rebuilt statement inventory')
    if (review.get('output_manifest_sha256') != digest(manifest_path)
            or review.get('report_sha256') != records['report.json']['sha256']):
        raise ValueError('Review decision is not bound to this exact rebuild manifest and report')
    if report.get('accepted_records_requiring_lexical_name_review', 0) and review.get(
            'accepted_lexical_name_review_policy') != 'retain_flagged_accepted_events_after_review':
        raise ValueError('Flagged accepted name records require an explicit reviewed disposition')
    return {'directory': directory, 'review_path': review_path, 'manifest': manifest,
            'report': report, 'rules': rules, 'review': review,
            'manifest_sha256': digest(manifest_path), 'review_sha256': digest(review_path),
            'xml_sha256': first_hash}


def source_inputs(bundle):
    directory = bundle['directory']
    return [('type_rebuild_manifest', directory / 'output_manifest.json'),
            ('type_rebuild_report', directory / 'report.json'),
            ('type_rebuild_events', directory / 'events.tsv.gz'),
            ('type_semantics', directory / 'type_semantics.json'),
            ('type_unresolved_records', directory / 'all_unresolved.tsv.gz'),
            ('type_accepted_review_records', directory / 'accepted_review_records.tsv.gz'),
            ('type_review_decisions', bundle['review_path'])]


def validated_input_records(bundle):

    result = []
    for role, path in source_inputs(bundle):
        if role == 'type_rebuild_manifest':
            value = bundle['manifest_sha256']
        elif role == 'type_review_decisions':
            value = bundle['review_sha256']
        else:
            value = bundle['manifest']['files'][path.name]['sha256']
        result.append({'role': role, 'path': str(path.resolve()),
                       'sha256': value, 'bytes': path.stat().st_size})
    return result


def import_events(bundle, drugs, connection, counts, review, trace, progress):

    from deepddix.dataset import pair_group, row_id
    from deepddix.dataset import canonical_event_key, event_key_text
    directory, rules, report = bundle['directory'], bundle['rules'], bundle['report']
    unresolved_count = 0
    with gzip.open(directory / 'all_unresolved.tsv.gz', 'rt', encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        required = {'owner_primary_id', 'partner_primary_id', 'status', 'source_record_id'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Complete unresolved export lacks source identity fields')
        for row in reader:
            unresolved_count += 1
            a, b = drugs.get(row['owner_primary_id']), drugs.get(row['partner_primary_id'])
            if a is not None and b is not None and a.mol_id and b.mol_id and a.mol_id != b.mol_id:
                connection.execute('INSERT OR IGNORE INTO type_quarantine VALUES (?,?)',
                    (pair_group(a.mol_id, b.mol_id), 'raw_rebuild_unresolved_or_held'))
                counts['rebuild_unresolved_sources_with_structure_pair'] += 1
            else:
                counts['rebuild_unresolved_sources_without_distinct_structure_pair'] += 1
    if unresolved_count != report['unresolved_source_records']:
        raise ValueError('Complete unresolved source count differs from the rebuild report')
    counts['rebuild_unresolved_source_records'] = unresolved_count
    counts['xml_interaction_entries'] = report['raw_interaction_entries']
    event_count = source_count = 0
    previous_hash = ''
    progress.phase('rebuild_type_events', 'Importing verified raw type events', unit='events',
                   total=report['unique_events'], scope='Raw accepted events before structural exclusions')
    with gzip.open(directory / 'events.tsv.gz', 'rt', encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if not EVENT_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError('Authoritative type event export has an unsupported schema')
        for row in reader:
            event_count += 1
            progress.update(event_count, counters=counts)
            event_hash = row['event_sha256']
            if event_hash <= previous_hash:
                raise ValueError('Raw event hashes must be unique and sorted')
            previous_hash = event_hash
            label = int(row['type'])
            rule = rules['labels'].get(str(label))
            if rule is None or row['template_sha256'] != rule['template_sha256']:
                raise ValueError('Event refers to an unknown type or different statement hash')
            source_n = int(row['source_count'])
            if source_n < 1:
                raise ValueError('An accepted raw event must have positive source support')
            source_count += source_n
            one, two = row['drug1_id'], row['drug2_id']
            if one == two or not one or not two:
                raise ValueError('Accepted raw event contains invalid endpoint identities')
            symmetric = boolean(row['symmetric'])
            if symmetric != rule['symmetric'] or (symmetric and one >= two):
                raise ValueError('Raw event symmetry/canonical endpoint order is inconsistent')
            expected_hash = hashlib.sha256(json.dumps([rule['template_sha256'], one, two],
                ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            if event_hash != expected_hash:
                raise ValueError('Raw event identity hash differs from sentence slots')
            slots = {1: one, 2: two}
            actor = '' if symmetric else slots[rule['source_role']]
            affected = '' if symmetric else slots[rule['target_role']]
            if (row['actor_drug_id'], row['affected_drug_id']) != (actor, affected):
                raise ValueError('Raw event actor/affected roles disagree with its template slots')
            a_drug, b_drug = drugs.get(one), drugs.get(two)
            if a_drug is None or b_drug is None or not a_drug.mol_id or not b_drug.mol_id:
                counts['rebuild_events_missing_identity_or_structure'] += 1
                counts['rebuild_sources_missing_identity_or_structure'] += source_n
                review.add('type_excluded', {'event_sha256': event_hash, 'drug1_id': one, 'drug2_id': two,
                           'source_count': source_n, 'reason': 'missing_identity_or_structure'})
                continue
            a, b = a_drug.mol_id, b_drug.mol_id
            if a == b:
                counts['rebuild_events_self_pairs_after_alias_merge'] += 1
                counts['rebuild_sources_self_pairs_after_alias_merge'] += source_n
                continue
            counts['rebuild_structure_eligible_raw_events'] += 1
            counts['xml_template_matched_entries'] += source_n
            template_a, template_b = a, b
            group = pair_group(a, b)
            connection.execute('INSERT OR IGNORE INTO source_type_annotations VALUES (?,?,?,?,?)',
                               (a, b, label, group, int(symmetric)))
            text = event_key_text(label, a, b, rules=rules)
            connection.execute('INSERT OR IGNORE INTO semantic_events VALUES (?,?,?)',
                               (text, group, int(symmetric)))
            if symmetric:
                a, b = sorted((a, b))
            connection.execute('INSERT OR IGNORE INTO type_labels VALUES (?,?,?,?)', (a, b, label, group))
            trace.write(json.dumps({'source': 'verified_type_rebuild_event', 'event_sha256': event_hash,
                'source_count': source_n, 'drug1_id': one, 'drug2_id': two, 'type_id': label,
                'source_row_id': row_id(a, b), 'drug_a': a, 'drug_b': b,
                'template_drug1': template_a, 'template_drug2': template_b,
                'semantic_event_key': canonical_event_key(label, template_a, template_b, rules=rules),
                'semantic_event_id': hashlib.sha256(text.encode()).hexdigest(), 'symmetric': symmetric,
                'status': 'verified_raw_event; final mask may be quarantined by unresolved structure aliases'}) + '\n')
            if event_count % 10000 == 0:
                connection.commit()
            progress.update(event_count, counters=counts)
    if event_count != report['unique_events'] or source_count != report['accepted_source_records']:
        raise ValueError('Imported raw event/source totals differ from the complete rebuild')
    counts['rebuild_raw_events'] = event_count
    counts['rebuild_accepted_source_records'] = source_count
    connection.commit()


def compare_reviewed_rebuild(new, old, approval, xml):

    previous = load_rebuild(old, approval, file_sha(xml))
    report = read_json(new / 'report.json')
    if report['input_snapshot']['sha256'] != previous['xml_sha256']:
        raise ValueError('The fresh reconstruction used a different XML snapshot')
    for name in ('label_ontology.tsv', 'events.tsv.gz', 'all_unresolved.tsv.gz', 'accepted_review_records.tsv.gz'):
        if digest(new / name) != digest(old / name):
            raise ValueError('Reconstruction differs from reviewed local data: ' + name)
    rules = normalize_semantics(new / 'label_ontology.tsv')
    def scientific(rules):
        return {k: {field: value[field] for field in ('sentence','family','symmetric','source_role','target_role','template_sha256')} for k,value in rules['labels'].items()}
    if scientific(rules) != scientific(previous['rules']):
        raise ValueError('Reconstructed semantics differ from the local reviewed data')
    print('LOCAL_REVIEW_EQUIVALENCE=passed', flush=True)
    return old, approval


def approve_reviewed(directory, reviewer, confirmation):

    if not reviewer or not confirmation:
        raise ValueError('A reviewer and explicit confirmation are required')
    rules = normalize_semantics(directory / 'label_ontology.tsv')
    report = read_json(directory / 'report.json')
    manifest = read_json(directory / 'output_manifest.json')
    for name in REQUIRED_FILES:
        record = manifest['files'][name]
        if digest(directory / name) != record['sha256'] or (directory / name).stat().st_size != record['bytes']:
            raise ValueError('Review inputs changed: ' + name)
    if report.get('status') != 'completed_type_rebuild' or not all(report['accounting_checks'].values()):
        raise ValueError('Source reconstruction did not complete')
    path = directory.parent / 'type_review_decisions.json'
    if path.exists():
        raise FileExistsError(path)
    decision = {'schema_version': REVIEW_SCHEMA, 'decision': 'approved_for_source_annotation_training',
                'reviewed_at_utc': stamp(), 'reviewer': reviewer,
                'review_scope': 'Human review of the complete locally generated inventory, roles, unresolved records and flagged accepted events',
                'ontology_sha256': rules['ontology_sha256'], 'output_manifest_sha256': digest(directory / 'output_manifest.json'),
                'report_sha256': manifest['files']['report.json']['sha256'],
                'accepted_type_ids': list(range(len(rules['labels']))),
                'accepted_lexical_name_review_policy': 'retain_flagged_accepted_events_after_review',
                'unresolved_policy': 'Exclude held or unresolved records; retain only reviewed accepted events',
                'clinical_truth_of_all_source_relationships_independently_certified': False,
                'license_or_public_redistribution_permission_granted_by_this_record': False}

    atomic_json(path, decision)
    try:
        load_rebuild(directory, path)
    except BaseException:
        path.unlink()
        raise
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description='Prepare the final local DeepDDI-X dataset and features.')
    parser.add_argument('--xml', type=Path, default=Path('data/drugbank/full_database_5113.xml'))
    parser.add_argument('--ddinter', type=Path, default=Path('data/ddinter'))
    parser.add_argument('--root', type=Path, default=Path('runs/main'))
    parser.add_argument('--reviewed-rebuild', type=Path, help='Existing local reviewed reconstruction for equivalence verification')
    parser.add_argument('--review-decisions', type=Path, help='Existing local human review decision')
    parser.add_argument('--approve-reviewed', action='store_true', help='Record human approval after inspecting all local review files')
    parser.add_argument('--reviewer', help='Name or identifier of the person who actually reviewed the files')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--validate-paper-counts', action='store_true', help='Check final dataset totals and reference count against the reported study')
    args = parser.parse_args(argv)
    from deepddix.dataset import prepare_data as prepare_records
    from deepddix.dataset import prepare_support_protocol
    from deepddix.preprocessing import prepare_features
    from deepddix.utils import verify_features, save_json
    root = args.root.resolve(); xml = args.xml.resolve(); ddinter = args.ddinter.resolve()


    work = root.parent / (root.name + '_local_inputs')
    raw = work / 'rebuild'; prepared = work / 'prepared_source'
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.reviewed_rebuild is not None and args.review_decisions is None:
        parser.error('--reviewed-rebuild requires --review-decisions')
    if args.approve_reviewed and (args.reviewed_rebuild or args.review_decisions):
        parser.error('Choose either local approval or existing reviewed input')

    build(xml, raw, resume=raw.exists())
    if args.reviewed_rebuild:
        reviewed, review = compare_reviewed_rebuild(raw, args.reviewed_rebuild.resolve(), args.review_decisions.resolve(), xml)
    else:
        reviewed = raw
        review = args.review_decisions or work / 'type_review_decisions.json'
        if args.approve_reviewed:
            if not args.reviewer:
                parser.error('--reviewer is required with --approve-reviewed')
            print('Approve only after checking the entire inventory, all unresolved rows and flagged accepted records.')
            confirmation = input('Type REVIEWED to attest that this review has been completed: ').strip() == 'REVIEWED'
            review = approve_reviewed(raw, args.reviewer, confirmation)
        if not review.is_file():
            print('LOCAL_REVIEW_REQUIRED=' + str(raw), flush=True)
            print('Inspect the local review files, then rerun with --approve-reviewed --reviewer NAME, or provide the matching local review decision.', flush=True)
            return 2
    validated = load_rebuild(reviewed, review, file_sha(xml))
    if not prepared.exists():
        prepare_records(xml_path=xml, ddinter_dir=ddinter, output_dir=prepared,
                        type_rebuild_dir=reviewed, type_review_decisions=review,
                        expected_ddinter_files=8)
    else:
        prior = read_json(prepared / 'provenance.json')
        for item in prior['input_files']:
            path = Path(item['path'])
            if not path.is_file() or digest(path) != item['sha256']:
                raise ValueError('Local source inputs changed; choose a new run directory')
        expected_csv = {p.resolve() for p in ddinter.glob('*.csv') if p.is_file()}
        original_csv = {Path(x['path']).resolve() for x in prior['input_files'] if x['role']=='ddinter_csv'}
        if expected_csv != original_csv or prior['type_rebuild']['review_decisions_sha256'] != validated['review_sha256']:
            raise ValueError('Existing preparation used other input files or review')
        for name, item in prior['outputs'].items():
            if digest(prepared / name) != item['sha256']:
                raise ValueError('Existing prepared file changed: ' + name)
    summary = prepare_support_protocol(prepared, root, min_pairs=10, seed=17, weights=(70,10,10,10))
    features = root / 'features/pair'
    if not features.exists():
        features.parent.mkdir(parents=True, exist_ok=True)
        prepare_features(root/'prepared', root/'splits/pair', features, pca_components=50, seed=29,
                         threads=args.threads, approved_xml=xml, small_molecule_only=True)
    fm = verify_features(root/'prepared', root/'splits/pair', features)
    counts = {'interaction_types': len(fm['label_ids']),
              'unique_pairs': sum(summary['partition_pair_groups'].values()),
              'reference_structures': fm['pca_reference_count'], 'pca_components': fm['pca_effective_components']}
    if args.validate_paper_counts:
        expected = {'interaction_types':210, 'unique_pairs':1185597, 'reference_structures':2643, 'pca_components':50}
        if counts != expected:
            raise ValueError('Final prepared counts differ from the paper: ' + repr(counts))
    save_json(root/'local_preparation.json', {'final_counts': counts, 'paper_counts_checked': args.validate_paper_counts,
                    'prepared': 'prepared', 'split': 'splits/pair', 'features':'features/pair'})
    print(json.dumps(counts, indent=2), flush=True)
    print('PREPARATION_COMPLETE=' + str(root), flush=True)
    return 0


if __name__ == '__main__':

    sys.modules['prepare_data'] = sys.modules[__name__]
    raise SystemExit(main())
