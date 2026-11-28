from __future__ import annotations
import hashlib
import os
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit, logit, logsumexp
from .dataset import canonical_event_key, load_semantics, render_sentence
from .evaluation import apply_calibration
from .models import FeatureStore, PairModel, batches
from .preprocessing import (
    AUDIT_FILE,
    FINGERPRINT_BITS,
    FINGERPRINT_RADIUS,
    REFERENCE_FILE,
    morgan_bits,
    morgan_generator,
)
from .training import configure_runtime, pause_after_work
from .utils import read_json, sha256




TASKS = ('type', 'severity')
SEVERITY_ORDER = ('Minor', 'Moderate', 'Major')
FINGERPRINT = {'radius': FINGERPRINT_RADIUS, 'bits': FINGERPRINT_BITS, 'include_chirality': True}
def deployment_route(selected, policy):
    if policy == 'selected_joint' and selected.get('joint') == 'mlp_separate_joint_softmax':
        return dict.fromkeys(TASKS, selected['joint'])
    raise ValueError('Unsupported deployment policy: ' + str(policy))


def _verify_calibrator(calibration, entry, roles, labels):
    task = calibration.get('task')
    if (calibration.get('schema_version') != 'deepddix.calibration.v1'
            or (task != 'joint' and roles != {task})
            or calibration.get('label_ids') != labels):
        raise ValueError('Inference calibrator task or label order differs')
    if (calibration.get('fit_partition') != 'calibration'
            or calibration.get('test_used') is not False
            or calibration.get('severity_hard_abstention_enabled') is not False):
        raise ValueError('Inference calibrator does not follow the frozen fitting and coverage rules')
    lineage = [(member['seed'], member['source_checkpoint_sha256']) for member in entry['members']]
    calibrated = [(member['training_seed'], member['checkpoint_sha256'])
                  for member in calibration['members']]
    if lineage != calibrated:
        raise ValueError('Inference calibrator was not fitted for the deployed ensemble members')
    if 'type' in roles:
        k = len(labels)
        active = calibration['type_train_active']
        thresholds = np.asarray(calibration['type_thresholds'], dtype=float)
        fits = np.asarray([(fit['log_scale'], fit['bias']) for fit in calibration['type_label_platt']], dtype=float)
        if (len(active) != k or not all(type(value) is bool for value in active)
                or thresholds.shape != (k,) or not np.isfinite(thresholds).all()
                or np.any((thresholds < 0) | (thresholds > np.where(active, 1, 1.1)))
                or fits.shape != (k, 2) or not np.isfinite(fits).all()):
            raise ValueError('Inference type calibration has invalid dimensions or values')
    if 'severity' in roles:
        temperature = calibration['severity_temperature']
        if (calibration['severity_class_order'] != list(SEVERITY_ORDER)
                or not np.isfinite(temperature) or temperature <= 0):
            raise ValueError('Inference severity calibration has invalid class order or temperature')


def _read_transform(directory, manifest):
    with np.load(directory / 'molecular_transform.npz', allow_pickle=False) as transform:
        references = transform['reference_morgan_bits_packed']
        components, mean = transform['components'], transform['mean']
        labels = transform['label_ids'].tolist()
        symmetry = transform['symmetric_type_mask']
    width = (manifest['fingerprint']['bits'] + 7) // 8
    if (references.ndim != 2 or references.dtype != np.uint8 or references.shape[1] != width
            or not len(references) or len(references) != manifest.get('pca_reference_count', len(references))
            or components.ndim != 2 or components.shape[1] != len(references)
            or not 0 < len(components) <= manifest['pca_dim']
            or mean.shape != (len(references),)
            or not np.isfinite(components).all() or not np.isfinite(mean).all()):
        raise ValueError('Frozen molecular transformation has inconsistent reference or PCA dimensions')
    if (labels != manifest['label_ids'] or symmetry.shape != (len(labels),)
            or not np.isin(symmetry, (0, 1)).all()):
        raise ValueError('Frozen transformation label order or symmetry dimensions differ')
    return references, components, mean, labels, symmetry.astype(bool)


def verify_bundle(directory):
    directory = Path(directory).resolve()
    manifest = read_json(directory / 'manifest.json')
    if manifest.get('schema_version') != 'deepddix.private_inference_bundle.v1':
        raise ValueError('Unsupported inference bundle schema')
    if manifest['model_source_sha256'] != sha256(Path(__file__).with_name('models.py')):
        raise ValueError('Model implementation differs from the inference bundle')
    source_hashes = manifest['source_code_hashes']
    inference_sources = ['models.py', 'deepddix.py', 'preprocessing.py', 'dataset.py',
                         'evaluation.py', 'training.py', 'utils.py', 'prepare_data.py']
    for name in inference_sources:
        path = Path(__file__).parent / name
        if name == 'prepare_data.py':
            path = path.parent.parent / name
        if source_hashes.get(name) != sha256(path):
            raise ValueError('Inference implementation changed: ' + name)
    if manifest.get('fingerprint') != FINGERPRINT or manifest.get('severity_class_order') != list(SEVERITY_ORDER):
        raise ValueError('Unsupported frozen fingerprint or severity class order')
    selection = read_json(directory / 'model_selection.json')
    selected = selection['selected']
    policy = manifest.get('deployment_policy', 'per_task')
    route = deployment_route(selected, policy)
    if (manifest['selected'] != selected
            or ('deployment_policy' in manifest and (
                manifest.get('deployment_selected') != route
                or selection.get('deployment_policy') != policy
                or selection.get('deployment_selected') != route
            ))):
        raise ValueError('Inference bundle deployment differs from the frozen selection')
    if set(route.values()) != set(manifest['models']):
        raise ValueError('Inference bundle does not contain exactly the deployed configurations')
    required = {'molecular_transform.npz', 'label_ontology.tsv', 'type_semantics.json', 'model_selection.json'}
    if 'approved_reference_protocol' in manifest:
        required.update({REFERENCE_FILE, AUDIT_FILE})
    for entry in manifest['models'].values():
        required.add(entry['calibration_file'])
        required.update(member['file'] for member in entry['members'])
        seeds = [member['seed'] for member in entry['members']]
        if len(seeds) < 2 or len(set(seeds)) != len(seeds) or seeds != selection['seeds']:
            raise ValueError('Inference bundle seed order or membership differs from the frozen selection')
    files = manifest['files']
    if not required.issubset(files):
        raise ValueError('Inference bundle manifest lacks hashes for required assets')
    for name, expected in files.items():
        path = directory / name
        if not path.resolve().is_relative_to(directory) or not path.is_file() or sha256(path) != expected:
            raise ValueError('Inference bundle file missing, changed, or outside bundle: ' + name)
    if sha256(directory / 'model_selection.json') != manifest['selection_sha256']:
        raise ValueError('Inference bundle selection snapshot changed')
    _read_transform(directory, manifest)
    for cid, entry in manifest['models'].items():
        roles = {task for task, config in route.items() if config == cid}
        _verify_calibrator(read_json(directory / entry['calibration_file']), entry, roles, manifest['label_ids'])
    return manifest


def _check_governor_uuid(uuid):
    from . import utils
    if (utils._INSTANCE is not None and utils._INSTANCE_PID == os.getpid()
            and utils._INSTANCE.uuid != uuid):
        raise RuntimeError('A cooperative governor for a different GPU is already active; use a fresh inference process')


def _managed_cuda_uuid():
    uuid = os.environ.get('DEEPDDIX_GPU_UUID')
    if not uuid or not uuid.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
        raise RuntimeError('CUDA inference requires a matching exact DEEPDDIX_GPU_UUID and single-UUID '
                           'CUDA_VISIBLE_DEVICES mask; use --device cuda --gpu INDEX_OR_UUID or call '
                           'configure_inference_gpu before FrozenPredictor')
    _check_governor_uuid(uuid)
    return uuid


def configure_inference_gpu(request, memory_fraction=.3):





    if request is None or not str(request).strip() or ',' in str(request):
        raise ValueError('CUDA inference requires one explicit physical --gpu index or full UUID')
    if not .05 <= memory_fraction <= .60:
        raise ValueError('Invalid CUDA inference memory fraction')
    from .utils import query_snapshot, visible_uuids
    snapshot = query_snapshot()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    allowed = visible_uuids(snapshot['gpus'], visible)
    matches = [gpu for gpu in snapshot['gpus'] if gpu['uuid'] in allowed and
               str(request) in {str(gpu['index']), gpu['uuid']}]
    if len(matches) != 1:
        raise ValueError('Requested inference GPU is unavailable or outside existing CUDA_VISIBLE_DEVICES')
    gpu = matches[0]
    total, used = gpu.get('memory_total_mib'), gpu.get('memory_used_mib')
    if (any(isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value)
            for value in (total, used)) or not 0 <= used <= total or total <= 0):
        raise ValueError('Requested GPU has invalid memory measurements')
    reserve = max(.2 * total, 2048.)
    if total - used < reserve + memory_fraction * total:
        raise ValueError('Requested GPU lacks the allocator budget plus shared headroom')
    if torch.cuda.is_initialized() and visible != gpu['uuid']:
        raise RuntimeError('CUDA was already initialized with a different mask; use a fresh inference process')
    _check_governor_uuid(gpu['uuid'])
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    os.environ['DEEPDDIX_GPU_UUID'] = gpu['uuid']
    return gpu['uuid']


class FrozenPredictor:

    def __init__(self, bundle, device='cpu', threads=2, memory_fraction=.3, work_duty=.7):
        if device not in {'cpu', 'cuda'}:
            raise ValueError('Inference device must be cpu or cuda')
        self.gpu_uuid = _managed_cuda_uuid() if device == 'cuda' else None
        self.bundle = Path(bundle).resolve()
        self.manifest = verify_bundle(self.bundle)
        self.deployment_selected = deployment_route(
            self.manifest['selected'], self.manifest.get('deployment_policy', 'per_task'))
        self.device, self.hardware = configure_runtime(device, threads, memory_fraction, 17, work_duty)
        self.work_duty = work_duty
        self.labels = self.manifest['label_ids']
        self.models = {}
        self.calibrators = {}
        from .utils import cooperative_wait
        for cid, entry in self.manifest['models'].items():
            self.models[cid] = []
            calibration = read_json(self.bundle / entry['calibration_file'])
            self.calibrators[cid] = calibration
            for member in entry['members']:
                saved = torch.load(self.bundle / member['file'], map_location='cpu', weights_only=True)
                if saved['label_ids'] != self.labels or saved['seed'] != member['seed']:
                    raise ValueError('Inference member label order or seed differs')
                if saved['source_checkpoint_sha256'] != member['source_checkpoint_sha256']:
                    raise ValueError('Inference member provenance differs')
                if saved.get('task') != calibration['task']:
                    raise ValueError('Inference member task differs from its calibrator')
                cooperative_wait(self.device)
                model = PairModel(**saved['model_config']).to(self.device)
                model.load_state_dict(saved['model_state'], strict=True)
                model.eval()
                self.models[cid].append(model)
        self.type_train_active = np.asarray(
            self.calibrators[self.deployment_selected['type']]['type_train_active'], dtype=bool)
        self.rules = load_semantics(self.bundle / 'label_ontology.tsv')
        if set(self.rules['labels']) != set(map(str, self.labels)):
            raise ValueError('Bundle semantic inventory differs from output labels')

    def predict_store(self, store, rows, batch_size=256, tasks=TASKS):






        import time
        from .utils import cooperative_wait
        if self.device.type == 'cuda' and _managed_cuda_uuid() != self.gpu_uuid:
            raise RuntimeError('The inference GPU assignment changed after model loading; use a fresh inference process')
        rows = np.asarray(rows, dtype=np.int64)
        tasks = tuple(tasks)
        if not tasks or len(set(tasks)) != len(tasks) or set(tasks) - {'type', 'severity'}:
            raise ValueError('Requested tasks must be a nonempty unique subset of type and severity')
        if store.labels != self.labels or store.n_labels != len(self.labels):
            raise ValueError('Feature store label order differs from frozen model')
        if batch_size < 1 or np.any(rows < 0) or np.any(rows >= store.n_rows):
            raise ValueError('Invalid prediction rows or batch size')
        n, k = len(rows), len(self.labels)
        result = {'row_index': rows, 'pair_a': store.data['pair_a'][rows], 'pair_b': store.data['pair_b'][rows]}
        configuration_roles = {}
        for task in tasks:
            configuration_roles.setdefault(self.deployment_selected[task], []).append(task)
        for cid, roles in configuration_roles.items():
            total_type = np.zeros((n, k), np.float64) if 'type' in roles else None
            total_severity = np.zeros((n, 3), np.float64) if 'severity' in roles else None
            for model in self.models[cid]:
                offset = 0
                with torch.inference_mode():
                    for indexes in batches(rows, batch_size):
                        cooperative_wait(self.device)
                        began = time.monotonic()
                        type_logits, severity_logits = model(store.batch(indexes, model.architecture, self.device))
                        size = len(indexes)
                        if total_type is not None:
                            z = type_logits.cpu().numpy().astype(np.float64)
                            active = self.type_train_active
                            if not np.isfinite(z[:, active]).all():
                                raise FloatingPointError('A selected model produced nonfinite active type logits')
                            total_type[offset:offset + size, active] += expit(z[:, active])
                        if total_severity is not None:
                            z = severity_logits.cpu().numpy().astype(np.float64)
                            if not np.isfinite(z).all():
                                raise FloatingPointError('A selected model produced nonfinite severity logits')
                            total_severity[offset:offset + size] += np.exp(z - logsumexp(z,axis=1)[:,None])
                        offset += size
                        pause_after_work(self.device, began, self.work_duty)
            count = len(self.models[cid])
            raw = {'row_index': rows, 'y_type': np.zeros((n, k), np.uint8),
                   'type_logits': np.full((n, k), np.nan, np.float32),
                   'severity_logits': np.full((n, 3), np.nan, np.float32)}
            if total_type is not None:
                active = self.type_train_active
                raw['type_logits'][:, active] = logit(
                    np.clip(total_type[:, active] / count, 1e-7, 1 - 1e-7)).astype(np.float32)
            if total_severity is not None:
                raw['severity_logits'] = np.log(np.clip(total_severity / count, 1e-7, 1)).astype(np.float32)
            calibration = dict(self.calibrators[cid])
            calibration['task'] = roles[0] if len(roles) == 1 else 'joint'
            calibrated = apply_calibration(raw, calibration)
            for task in roles:
                for suffix in ['logits', 'probability', 'prediction']:
                    result[task + '_' + suffix] = calibrated[task + '_' + suffix]
        for task in tasks:
            probability = result[task + '_probability']
            if task == 'type':
                active = self.type_train_active
                if not np.isfinite(probability[:, active]).all():
                    raise FloatingPointError('A selected model produced nonfinite active type probabilities')
                if (not np.isnan(probability[:, ~active]).all()
                        or np.any(result['type_prediction'][:, ~active] != 0)):
                    raise ValueError('Untrained type outputs must be unavailable (NaN) with disabled decisions')
                result['type_train_active'] = active.copy()
            elif not np.isfinite(probability).all():
                raise FloatingPointError('A selected model produced nonfinite severity probabilities')
        return result


def build_smiles_store(bundle, pairs):

    from rdkit import Chem
    from .dataset import canonicalize_smiles
    from .preprocessing import graph_from_mol, tanimoto_profiles
    bundle = Path(bundle)
    manifest = read_json(bundle / 'manifest.json')
    if hasattr(pairs, 'to_dict'):
        pairs = pairs.to_dict(orient='records')
    pairs = [dict(row) for row in pairs]
    if not pairs:
        raise ValueError('At least one input pair is required')
    canonical_pairs = []
    for index, row in enumerate(pairs):
        endpoints = []
        for suffix in ['a', 'b']:
            raw = row.get('smiles_' + suffix)
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError('Input row ' + str(index) + ' lacks a nonempty smiles_' + suffix)
            try:
                endpoints.append(canonicalize_smiles(raw.strip(), Chem))
            except ValueError as exc:
                raise ValueError('Input row ' + str(index) + ' has invalid smiles_' + suffix) from exc
        if endpoints[0] == endpoints[1]:
            raise ValueError('Input row ' + str(index) + ' has identical canonical structures; this was excluded from training')
        canonical_pairs.append(endpoints)
    canonical = sorted({item for pair in canonical_pairs for item in pair})
    positions = {smiles: index for index, smiles in enumerate(canonical)}
    generator = morgan_generator()
    fps, graphs = [], []
    for smiles in canonical:
        mol = Chem.MolFromSmiles(smiles)
        graphs.append(graph_from_mol(mol))
        fps.append(morgan_bits(mol, generator))
    packed, components, mean, labels, symmetry = _read_transform(bundle, manifest)
    references = np.unpackbits(packed, axis=1, count=FINGERPRINT_BITS)
    profiles = tanimoto_profiles(np.asarray(fps, dtype=np.uint8), references)

    projected = profiles @ components.T
    projected -= mean @ components.T
    projected = np.pad(projected, ((0, 0), (0, manifest['pca_dim'] - projected.shape[1]))).astype(np.float32)
    atom_offsets = np.cumsum([0] + [len(g[0]) for g in graphs], dtype=np.int64)
    edge_offsets = np.cumsum([0] + [len(g[1]) for g in graphs], dtype=np.int64)
    ordered_pairs = []
    for a, b in canonical_pairs:
        ordered_pairs.extend([(positions[a], positions[b]), (positions[b], positions[a])])
    pa, pb = np.asarray(ordered_pairs, np.int32).T
    n, k = len(pa), len(labels)
    data = {'mol_ids': np.asarray(['M' + hashlib.sha256(value.encode()).hexdigest()[:24] for value in canonical]),
            'label_ids': np.asarray(labels, np.int32), 'pca': projected, 'pair_a': pa, 'pair_b': pb,
            'type_bits': np.zeros((n, (k + 7) // 8), np.uint8), 'type_mask': np.zeros(n, np.uint8),
            'type_label_mask_bits': np.zeros((n, (k + 7) // 8), np.uint8),
            'symmetric_type_mask': symmetry, 'severity': np.full(n, -1, np.int8),
            'severity_mask': np.zeros(n, np.uint8),
            'atom_features': np.concatenate([g[0] for g in graphs]),
            'bond_features': np.concatenate([g[1] for g in graphs]),
            'edge_src': np.concatenate([g[2] + atom_offsets[i] for i, g in enumerate(graphs)]),
            'edge_dst': np.concatenate([g[3] + atom_offsets[i] for i, g in enumerate(graphs)]),
            'edge_rev': np.concatenate([g[4] + edge_offsets[i] for i, g in enumerate(graphs)]),
            'atom_offsets': atom_offsets, 'edge_offsets': edge_offsets}
    if data['atom_features'].shape[1] != manifest['atom_dim'] or data['bond_features'].shape[1] != manifest['bond_dim']:
        raise ValueError('Graph feature dimensions differ from the frozen model')
    store = FeatureStore.__new__(FeatureStore)
    store.data, store.labels, store.n_labels, store.n_rows = data, labels, k, n
    store.type_semantics = load_semantics(bundle / 'label_ontology.tsv')
    store.generic_type_ids = store.type_semantics.get('generic_type_ids', [])
    return store, pairs, canonical_pairs


def predict_smiles(bundle, pairs, device='cpu', batch_size=256, threads=2, memory_fraction=.3, work_duty=.7):

    predictor = FrozenPredictor(bundle, device, threads, memory_fraction, work_duty)
    store, pairs, canonical = build_smiles_store(bundle, pairs)
    data = predictor.predict_store(store, np.arange(store.n_rows), batch_size)
    active = predictor.type_train_active
    unavailable = [label for label, enabled in zip(predictor.labels, active) if not enabled]
    result = []
    for index, original in enumerate(pairs):
        a, b = canonical[index]
        names = [str(original.get('name_a') or 'Drug_A'), str(original.get('name_b') or 'Drug_B')]
        identities = [str(store.data['mol_ids'][store.data['pair_a'][2 * index]]),
                      str(store.data['mol_ids'][store.data['pair_b'][2 * index]])]
        order_rows = [2 * index, 2 * index + 1]
        events, seen = [], set()

        preferred = order_rows if identities[0] < identities[1] else list(reversed(order_rows))
        for row in preferred:
            reverse = row % 2 == 1
            ordered_ids = list(reversed(identities)) if reverse else identities
            ordered_names = list(reversed(names)) if reverse else names
            for column in np.flatnonzero(data['type_prediction'][row]):
                label = predictor.labels[column]
                key = canonical_event_key(label, ordered_ids[0], ordered_ids[1], rules=predictor.rules)
                if key in seen:
                    continue
                seen.add(key)
                rule = predictor.rules['labels'][str(label)]
                source = None if rule['symmetric'] else ordered_names[rule['source_role'] - 1]
                affected = None if rule['symmetric'] else ordered_names[rule['target_role'] - 1]
                events.append({'type_id': label, 'probability': float(data['type_probability'][row, column]),
                               'directionality': 'symmetric' if rule['symmetric'] else 'directed',
                               'template_order': 'BA' if reverse else 'AB', 'source_drug': source,
                               'affected_drug': affected,
                               'sentence': render_sentence(label, *ordered_names, rules=predictor.rules)})
        psev = data['severity_probability'][2 * index]
        if not np.allclose(psev, data['severity_probability'][2 * index + 1], atol=1e-5, rtol=1e-5):
            raise ValueError('Severity inference violated AB/BA symmetry')
        result.append({'input_index': index, 'input': original, 'canonical_smiles_a': a, 'canonical_smiles_b': b,
                       'label_ids': predictor.labels,
                       'type_train_active': active.tolist(), 'untrained_type_label_ids': unavailable,
                       'untrained_type_policy': 'No positive training support: probability null; no type event emitted',
                       'type_probabilities_AB': [float(value) if enabled else None
                            for value, enabled in zip(data['type_probability'][2 * index], active)],
                       'type_probabilities_BA': [float(value) if enabled else None
                            for value, enabled in zip(data['type_probability'][2 * index + 1], active)],
                       'type_events': events, 'severity': SEVERITY_ORDER[int(psev.argmax())],
                       'severity_probabilities': {name: float(value) for name, value in zip(SEVERITY_ORDER, psev)},
                       'severity_abstention': False, 'source': 'model_prediction',
                       'deployment_selected': predictor.deployment_selected,
                       'model_selection_sha256': predictor.manifest['selection_sha256']})
    return result
