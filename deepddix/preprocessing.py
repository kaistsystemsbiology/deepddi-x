from __future__ import annotations
import csv
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from .dataset import canonicalize_smiles, child_text, iter_xml_drugs, local, norm, primary_id
from .utils import environment, new_directory, read_json, save_json, sha256, utc_now, verify_split




DRUGBANK_RELEASE = '5.1.13'
REFERENCE_FILE = 'approved_references.tsv'
AUDIT_FILE = 'approved_reference_audit.json'
FINGERPRINT_BITS = 2048
FINGERPRINT_RADIUS = 2
FINGERPRINT_DESCRIPTION = ('RDKit Morgan binary 2048 bits, radius 2, chirality enabled; '
                           'fresh baseline, not byte-equivalent to legacy custom count fingerprint')


def morgan_generator():
    from rdkit.Chem import rdFingerprintGenerator

    return rdFingerprintGenerator.GetMorganGenerator(radius=FINGERPRINT_RADIUS, fpSize=FINGERPRINT_BITS,
                                                       includeChirality=True)


def morgan_bits(mol, generator):
    from rdkit import DataStructs

    bits = np.zeros(FINGERPRINT_BITS, np.uint8)
    DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), bits)
    return bits


def _snapshot_contract(prepared, expected_digest):
    provenance = None
    contract = None
    for path in (prepared / 'catalog/source_provenance.json', prepared / 'provenance.json'):
        if not path.is_file():
            continue
        record = read_json(path)
        xml_inputs = [entry for entry in record.get('input_files', []) if entry.get('role') == 'drugbank_xml']
        if not xml_inputs:
            continue
        if len(xml_inputs) != 1:
            raise ValueError('Prepared source provenance does not identify one DrugBank XML snapshot')
        if record.get('drugbank', {}).get('claimed_release') != DRUGBANK_RELEASE:
            raise ValueError('Prepared dataset does not declare DrugBank release ' + DRUGBANK_RELEASE)
        contract = xml_inputs[0]
        provenance = path.relative_to(prepared).as_posix()
        break
    if contract is not None:
        if not contract.get('sha256') or not isinstance(contract.get('bytes'), int):
            raise ValueError('Prepared source lacks the DrugBank XML snapshot hash or byte length')
        if expected_digest is not None and expected_digest != contract['sha256']:
            raise ValueError('Explicit DrugBank XML SHA256 disagrees with prepared source provenance')
        return contract, provenance
    return {'sha256': expected_digest}, None


def _canonical_structure(element, Chem):
    values = set()
    for container in element:
        if local(container.tag) == 'calculated-properties':
            for prop in container:
                if local(prop.tag) == 'property' and norm(child_text(prop, 'kind')) == 'smiles':
                    value = child_text(prop, 'value')
                    if value:
                        values.add(value)
    if not values:
        return None, 'missing_smiles'
    try:
        canonical = {canonicalize_smiles(value, Chem) for value in values}
    except (ValueError, RuntimeError):
        return None, 'invalid_smiles'
    if len(canonical) != 1:
        return None, 'conflicting_smiles'
    return canonical.pop(), 'usable_structure'


def _scan_snapshot(xml, contract):
    from rdkit import Chem, rdBase

    before = xml.stat()
    if contract.get('bytes') is not None and before.st_size != contract['bytes']:
        raise ValueError('DrugBank XML byte length differs from prepared source provenance')
    expected = contract.get('sha256')
    observed = sha256(xml)
    if expected is not None and expected != observed:
        raise ValueError('DrugBank XML SHA256 does not match the requested frozen snapshot')
    metadata = {}
    counts = Counter()
    seen_ids = set()
    structure_drug_ids = defaultdict(list)
    for entry in iter_xml_drugs(xml, metadata):
        drug_id = primary_id(entry)
        if drug_id in seen_ids:
            raise ValueError('Duplicate primary DrugBank ID: ' + drug_id)
        seen_ids.add(drug_id)
        counts['drugbank_records'] += 1
        groups = {norm(''.join(group.itertext())) for container in entry if local(container.tag) == 'groups'
                  for group in container if local(group.tag) == 'group'}
        approved = 'approved' in groups
        small_molecule = norm(entry.get('type')) == 'small molecule'
        molecule, disposition = _canonical_structure(entry, Chem)
        if approved:
            counts['approved_drugbank_records'] += 1
            counts['approved_' + disposition + '_records'] += 1
            counts['approved_and_withdrawn_drugbank_records'] += int('withdrawn' in groups)
            if small_molecule:
                counts['approved_small_molecule_drugbank_records'] += 1
                counts['approved_small_molecule_' + disposition + '_records'] += 1
        if molecule is not None:
            structure_drug_ids[molecule].append((drug_id, approved, small_molecule))
    attributes = metadata.get('root_attributes', {})
    xml_version = attributes.get('version')
    if xml_version != DRUGBANK_RELEASE and (expected is None or xml_version != '5.1'):
        raise ValueError('Could not verify the declared DrugBank ' + DRUGBANK_RELEASE + ' XML release')
    after = xml.stat()
    fields = ('st_ino', 'st_dev', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    if any(getattr(before, field) != getattr(after, field) for field in fields):
        raise ValueError('DrugBank XML changed while preparing the approved reference set')
    scope_counts = ('approved_drugbank_records', 'approved_small_molecule_drugbank_records',
                    'approved_and_withdrawn_drugbank_records')
    dispositions = ('missing_smiles', 'invalid_smiles', 'conflicting_smiles', 'usable_structure')
    for key in scope_counts:
        counts.setdefault(key, 0)
    for prefix in ('approved_', 'approved_small_molecule_'):
        for disposition in dispositions:
            counts.setdefault(prefix + disposition + '_records', 0)
    snapshot = {'release': DRUGBANK_RELEASE, 'sha256': observed, 'bytes': before.st_size,
                'root_xml_version': xml_version, 'exported_on': attributes.get('exported-on'),
                'hash_matched_expected_snapshot': expected is not None, 'rdkit_version': rdBase.rdkitVersion}
    return dict(counts), structure_drug_ids, snapshot


def _legacy_composition(legacy, prepared, molecules, structures, selected):
    if legacy is None:
        return {'status': 'not_audited', 'reason': 'legacy_feature_directory_not_supplied'}
    legacy = Path(legacy)
    manifest_path = legacy / 'manifest.json'
    manifest = read_json(manifest_path)
    if manifest.get('prepared_file_hashes', {}).get('molecules.csv') != sha256(prepared / 'molecules.csv'):
        raise ValueError('Legacy feature manifest belongs to a different prepared molecule table')
    if manifest.get('pca_reference_selection') != 'train-only stable SHA ordering':
        raise ValueError('Legacy reference audit requires the train-only reference feature protocol')
    for name in ('features.npz', 'pca_fit.npz'):
        if sha256(legacy / name) != manifest.get('files', {}).get(name):
            raise ValueError('Legacy feature asset hash differs: ' + name)
    with np.load(legacy / 'features.npz', allow_pickle=False) as arrays, \
         np.load(legacy / 'pca_fit.npz', allow_pickle=False) as fit:
        ids = arrays['mol_ids']
        references = fit['reference_molecule_indices']
        train_ids = fit['fit_molecule_indices']
        if (ids.tolist() != molecules.mol_id.tolist() or references.ndim != 1
                or references.dtype.kind not in 'iu' or len(np.unique(references)) != len(references)
                or len(references) != manifest.get('pca_reference_count')
                or np.any(references < 0) or np.any(references >= len(ids))
                or not np.all(np.isin(references, train_ids))):
            raise ValueError('Legacy feature reference identities do not match their manifest or fitting cohort')
    references = molecules.iloc[references].canonical_smiles.tolist()
    count = len(references)
    approved = sum(any(approval for _, approval, _ in structures.get(smiles, ())) for smiles in references)
    approved_small = sum(any(approval and small for _, approval, small in structures.get(smiles, ()))
                         for smiles in references)
    overlap = sum(smiles in selected for smiles in references)
    return {'status': 'completed', 'legacy_feature_manifest_sha256': sha256(manifest_path),
            'reference_structure_count': count, 'with_approved_drugbank_alias': approved,
            'without_approved_drugbank_alias': count - approved,
            'with_approved_small_molecule_drugbank_alias': approved_small,
            'present_in_new_reference_set': overlap,
            'without_matching_usable_drugbank_structure': sum(smiles not in structures for smiles in references),
            'unit': 'legacy reference structure joined by exact canonical isomeric SMILES'}


def build_approved_references(xml, prepared, molecules, output, *, small_molecule_only=True,
                              legacy_features=None, expected_xml_sha256=None):

    from rdkit import Chem

    xml, prepared, output = Path(xml), Path(prepared), Path(output)
    contract, provenance = _snapshot_contract(prepared, expected_xml_sha256)
    counts, structures, snapshot = _scan_snapshot(xml, contract)
    selected = {}
    for smiles, aliases in structures.items():
        qualifying = sorted(drug_id for drug_id, approved, small in aliases
                            if approved and (small or not small_molecule_only))
        if qualifying:
            selected[smiles] = qualifying
    if not selected:
        raise ValueError('No approved DrugBank structures meet the reference-set definition')
    ordered = sorted(selected, key=lambda smiles: (selected[smiles][0], smiles))
    counts.update(approved_distinct_usable_structures=sum(
                      any(approved for _, approved, _ in aliases) for aliases in structures.values()),
                  approved_small_molecule_distinct_usable_structures=sum(
                      any(approved and small for _, approved, small in aliases) for aliases in structures.values()),
                  reference_structure_count=len(ordered),
                  deduplicated_eligible_drugbank_records=sum(len(ids) - 1 for ids in selected.values()),
                  reference_structures_present_in_prepared_molecule_table=sum(
                      smiles in selected for smiles in molecules.canonical_smiles))
    legacy = _legacy_composition(legacy_features, prepared, molecules, structures, selected)
    generator = morgan_generator()
    bits = np.asarray([morgan_bits(Chem.MolFromSmiles(smiles), generator) for smiles in ordered], np.uint8)
    with (output / REFERENCE_FILE).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(('column_index', 'representative_drugbank_id', 'eligible_drugbank_ids',
                         'all_matching_usable_drugbank_ids', 'canonical_isomeric_smiles', 'structure_sha256'))
        for index, smiles in enumerate(ordered):
            writer.writerow((index, selected[smiles][0], ';'.join(selected[smiles]),
                             ';'.join(sorted(drug_id for drug_id, _, _ in structures[smiles])), smiles,
                             hashlib.sha256(smiles.encode()).hexdigest()))
    report = {'schema_version': 'deepddix.approved_reference_audit.v1', 'snapshot': snapshot,
              'prepared_snapshot_binding': provenance,
              'scope': 'approved_small_molecule' if small_molecule_only else 'approved_all_drug_types',
              'group_rule': 'Exact approved group membership after case and whitespace normalization',
              'includes_records_also_in_withdrawn_group': True,
              'structure_rule': ('DrugBank calculated-property SMILES; all nonempty values must parse to '
                                 'one RDKit canonical isomeric SMILES; no parent structure standardization'),
              'deduplication_rule': 'Exact canonical isomeric SMILES equality',
              'reference_order': 'Ascending representative (smallest eligible) primary DrugBank ID',
              'reference_count_limit': None, 'counts': counts, 'legacy_composition': legacy,
              'reference_table': REFERENCE_FILE, 'reference_table_sha256': sha256(output / REFERENCE_FILE)}
    save_json(output / AUDIT_FILE, report)
    return np.packbits(bits, axis=1), report




for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(_name, '2')


def one_hot(value, values):
    return [float(value == x) for x in values] + [float(value not in values)]


def atom_features(atom):
    from rdkit import Chem
    return (one_hot(atom.GetAtomicNum(), list(range(1,119))) +
            one_hot(atom.GetTotalDegree(), list(range(7))) +
            one_hot(atom.GetFormalCharge(), [-2,-1,0,1,2]) +
            one_hot(int(atom.GetChiralTag()), [0,1,2,3]) +
            one_hot(atom.GetTotalNumHs(), list(range(5))) +
            one_hot(atom.GetHybridization(), [Chem.HybridizationType.UNSPECIFIED,
                    Chem.HybridizationType.SP,Chem.HybridizationType.SP2,Chem.HybridizationType.SP3,
                    Chem.HybridizationType.SP3D,Chem.HybridizationType.SP3D2]) +
            [float(atom.GetIsAromatic()), float(atom.IsInRing()), atom.GetMass()/100.0])


def bond_features(bond):
    from rdkit import Chem
    return (one_hot(bond.GetBondType(), [Chem.BondType.SINGLE,Chem.BondType.DOUBLE,Chem.BondType.TRIPLE,Chem.BondType.AROMATIC]) +
            one_hot(int(bond.GetStereo()), [0,1,2,3,4,5]) +
            [float(bond.GetIsConjugated()),float(bond.IsInRing())])


def graph_from_mol(mol):
    x = np.asarray([atom_features(a) for a in mol.GetAtoms()],dtype=np.float32)
    sources, targets, reverse, edge = [], [], [], []
    for bond in mol.GetBonds():
        a,b = bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        i = len(sources)
        sources.extend([a,b]);targets.extend([b,a]);reverse.extend([i+1,i])
        edge.extend([bond_features(bond),bond_features(bond)])

    return x, np.asarray(edge,dtype=np.float32).reshape(-1,14), np.asarray(sources,np.int64), np.asarray(targets,np.int64), np.asarray(reverse,np.int64)


def ontology(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as handle:
        entries = list(csv.DictReader(handle,delimiter='\t'))
    mapping = {int(x['type']):x['sentence'] for x in entries}
    if len(mapping) != len(entries):raise ValueError('Duplicate ontology IDs')
    return sorted(mapping), mapping


def tanimoto_profiles(fps, reference_fps, block=256):
    reference = np.asarray(reference_fps, dtype=np.float32)
    ref_counts = reference.sum(1)
    result = np.empty((len(fps), len(reference)), np.float32)
    for start in range(0,len(fps),block):
        q = fps[start:start+block].astype(np.float32)
        intersection = q @ reference.T
        union = q.sum(1)[:,None] + ref_counts[None,:] - intersection
        result[start:start+len(q)] = np.divide(intersection,union,out=np.ones_like(intersection),where=union>0)
    return result


def similarity_profiles(fps, references, block=256):
    return tanimoto_profiles(fps, fps[references], block)


def prepare_features(prepared, split, output, max_references=2048, pca_components=50,
                     seed=29, threads=2, molecular_cache=None, *, approved_xml=None,
                     legacy_features=None, small_molecule_only=True, expected_xml_sha256=None):
    from rdkit import Chem
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits
    prepared, split = Path(prepared), Path(split)
    sm = verify_split(prepared,split)
    if (approved_xml is None and max_references < 2) or not 1 <= pca_components <= 100 or not 1 <= threads <= 8:
        raise ValueError('Invalid PCA/reference/thread settings')
    if approved_xml is None and (legacy_features is not None or expected_xml_sha256 is not None or not small_molecule_only):
        raise ValueError('Approved reference audit settings require --approved-xml')
    out = new_directory(output);began=time.monotonic()
    save_json(out/'status.json',{'status':'running','started_at_utc':utc_now()})
    molecules = pd.read_csv(prepared/'molecules.csv',dtype=str,keep_default_na=False)
    pairs = pd.read_csv(prepared/'pairs.csv.gz',dtype={'drug_a':str,'drug_b':str,'type_ids':str},keep_default_na=False)
    if not np.array_equal(pairs.row_id.to_numpy(),np.arange(len(pairs))):raise ValueError('Non-contiguous pair rows')
    ids = molecules.mol_id.tolist();idx = {name:i for i,name in enumerate(ids)}
    if len(idx)!=len(ids):raise ValueError('Duplicate molecule IDs')
    labels, sentences = ontology(prepared/'label_ontology.tsv');label_index={x:i for i,x in enumerate(labels)}
    pa=np.asarray([idx[x] for x in pairs.drug_a],np.int32);pb=np.asarray([idx[x] for x in pairs.drug_b],np.int32)
    packed=np.zeros((len(pairs),(len(labels)+7)//8),np.uint8)
    for i,value in enumerate(pairs.type_ids):
        for label in str(value).split(';'):
            if not label:continue
            column=label_index[int(label)];packed[i,column//8] |= np.uint8(1 << (7-column%8))
    tm=pairs.type_mask.to_numpy(dtype=np.uint8);smask=pairs.severity_mask.to_numpy(dtype=np.uint8)
    from .dataset import load_semantics
    semantics=load_semantics(prepared/'label_ontology.tsv')
    symmetric=np.asarray([semantics['labels'][str(label)]['symmetric'] for label in labels],bool)
    if not {'type_directional_mask','type_symmetric_mask'}.issubset(pairs.columns):
        raise ValueError('v2 features require directional/symmetric supervision masks; prepare with v2 data code')
    directional=pairs.type_directional_mask.to_numpy(dtype=bool)
    undirected=pairs.type_symmetric_mask.to_numpy(dtype=bool)
    observed=(directional[:,None]&~symmetric[None,:])|(undirected[:,None]&symmetric[None,:])
    if not np.array_equal(observed.any(1),tm.astype(bool)):
        raise ValueError('Task-level and per-label type masks disagree')
    truth=np.unpackbits(packed,axis=1,count=len(labels)).astype(bool)
    if np.any(truth&~observed):raise ValueError('Positive type annotation hidden behind an unobserved label mask')
    if np.any(undirected&(pairs.drug_a.to_numpy()>=pairs.drug_b.to_numpy())):
        raise ValueError('Symmetric supervision must occur exactly once on canonical drug order')
    label_mask_bits=np.packbits(observed,axis=1)
    sev=pairs.severity.to_numpy(dtype=np.int8)
    del pairs
    cache_record={'reused':False,'pca_reused':False,'pair_targets_reused':False}
    cached=None
    if molecular_cache is not None:
        from .utils import read_json
        cache_dir=Path(molecular_cache)
        old=read_json(cache_dir/'manifest.json')
        cache_path=cache_dir/'features.npz'
        if old.get('prepared_file_hashes',{}).get('molecules.csv')!=sm['prepared_file_hashes']['molecules.csv']:
            raise ValueError('Molecular cache structure table differs from the new prepared table')
        if old.get('files',{}).get('features.npz')!=sha256(cache_path):
            raise ValueError('Molecular cache file hash does not match its saved manifest')
        if old.get('fingerprint')!=FINGERPRINT_DESCRIPTION or old.get('atom_dim')!=154 or old.get('bond_dim')!=14:
            raise ValueError('Molecular cache feature definition is incompatible')
        with np.load(cache_path,allow_pickle=False) as old_arrays:
            if old_arrays['mol_ids'].tolist()!=ids:
                raise ValueError('Molecular cache molecule order changed')
            names=['atom_features','bond_features','edge_src','edge_dst','edge_rev','atom_offsets','edge_offsets','morgan_bits_packed']
            cached={name:old_arrays[name].copy() for name in names}
        cache_record.update(reused=True,features_sha256=sha256(cache_path),
                            source_manifest_sha256=sha256(cache_dir/'manifest.json'))
        print('MOLECULAR_CACHE_VERIFIED: reusing graphs and fingerprints; refitting training-only PCA',flush=True)
    if cached is not None:
        x=cached['atom_features'];e=cached['bond_features']
        src=cached['edge_src'];dst=cached['edge_dst'];rev=cached['edge_rev']
        atom_offsets=cached['atom_offsets'];edge_offsets=cached['edge_offsets']
        fps=np.unpackbits(cached['morgan_bits_packed'], axis=1, count=FINGERPRINT_BITS)
        del cached
    else:
        graphs=[];fingerprints=[];generator=morgan_generator()
        for i, row in molecules.iterrows():
            mol=Chem.MolFromSmiles(row.canonical_smiles)
            if mol is None or mol.GetNumAtoms()==0:raise ValueError('Invalid prepared structure: '+row.mol_id)
            graphs.append(graph_from_mol(mol))
            fingerprints.append(morgan_bits(mol, generator))
            if (i+1)%1000==0:print(f'FEATURE_MOLECULES={i+1}/{len(molecules)}',flush=True)
        fps=np.asarray(fingerprints,np.uint8)
        atom_offsets=np.cumsum([0]+[len(g[0]) for g in graphs],dtype=np.int64)
        edge_offsets=np.cumsum([0]+[len(g[1]) for g in graphs],dtype=np.int64)
        x=np.concatenate([g[0] for g in graphs]);e=np.concatenate([g[1] for g in graphs])
        src=np.concatenate([g[2]+atom_offsets[i] for i,g in enumerate(graphs)])
        dst=np.concatenate([g[3]+atom_offsets[i] for i,g in enumerate(graphs)])
        rev=np.concatenate([g[4]+edge_offsets[i] for i,g in enumerate(graphs)])
        del graphs
    train=np.load(split/'train.npy',allow_pickle=False)
    if len(train)==0:raise ValueError('Empty training partition')
    train_molecules=np.unique(np.concatenate([pa[train],pb[train]]))
    if len(train_molecules)<2:raise ValueError('Need at least two training molecules')
    approved_protocol = None
    reference_files = []
    if approved_xml is None:
        ordered=sorted(train_molecules.tolist(),key=lambda i:hashlib.sha256(f'{seed}:{ids[i]}'.encode()).hexdigest())
        references=np.asarray(ordered[:max_references],np.int32)
        reference_fps = fps[references]
        reference_selection = 'train-only stable SHA ordering'
        fit_reference_arrays = {'reference_molecule_indices': references}
    else:
        reference_bits, reference_audit = build_approved_references(
            approved_xml, prepared, molecules, out, small_molecule_only=small_molecule_only,
            legacy_features=legacy_features, expected_xml_sha256=expected_xml_sha256)
        reference_fps = np.unpackbits(reference_bits, axis=1, count=FINGERPRINT_BITS)
        reference_selection = 'complete frozen DrugBank approved reference structures'
        fit_reference_arrays = {'reference_morgan_bits_packed': reference_bits}
        reference_files = [AUDIT_FILE, REFERENCE_FILE]
        with (out / REFERENCE_FILE).open(encoding='utf-8', newline='') as handle:
            reference_smiles = {row['canonical_isomeric_smiles'] for row in csv.DictReader(handle, delimiter='\t')}
        train_set = set(molecules.iloc[train_molecules].canonical_smiles)
        exposure = {}
        for part in ('train', 'valid', 'calibration', 'test'):
            rows = np.load(split / (part + '.npy'), allow_pickle=False)
            indices = np.unique(np.concatenate([pa[rows], pb[rows]]))
            structures = set(molecules.iloc[indices].canonical_smiles)
            exposure[part] = {'molecular_structures': len(structures),
                              'structures_in_reference_set': len(structures & reference_smiles),
                              'structures_in_reference_set_absent_from_train': len((structures & reference_smiles) - train_set)}
        approved_protocol = {'scope': reference_audit['scope'], 'snapshot': reference_audit['snapshot'],
                             'audit_file': AUDIT_FILE, 'reference_table': REFERENCE_FILE,
                             'reference_count_limit': None, 'partition_structure_exposure': exposure}
    with threadpool_limits(limits=threads):
        profiles=tanimoto_profiles(fps,reference_fps)
        effective=min(pca_components,len(train_molecules)-1,len(reference_fps))
        pca=PCA(n_components=effective,svd_solver='randomized',random_state=seed)
        pca.fit(profiles[train_molecules])
        projected=pca.transform(profiles).astype(np.float32)
    pca50=np.pad(projected,((0,0),(0,pca_components-effective))).astype(np.float32)
    del profiles
    np.savez_compressed(out/'pca_fit.npz',components=pca.components_,mean=pca.mean_,
                        explained_variance_ratio=pca.explained_variance_ratio_,
                        fit_molecule_indices=train_molecules, **fit_reference_arrays)
    np.savez_compressed(out/'features.npz',mol_ids=np.asarray(ids),label_ids=np.asarray(labels,np.int32),
                        atom_features=x,bond_features=e,edge_src=src,edge_dst=dst,edge_rev=rev,
                        atom_offsets=atom_offsets,edge_offsets=edge_offsets,morgan_bits_packed=np.packbits(fps,axis=1),
                        pca=pca50,pair_a=pa,pair_b=pb,type_bits=packed,type_mask=tm,
                        type_label_mask_bits=label_mask_bits,symmetric_type_mask=symmetric,
                        severity=sev,severity_mask=smask,
                        type_semantics_json=np.asarray(json.dumps(semantics, sort_keys=True)),
                        generic_type_ids=np.asarray(semantics.get('generic_type_ids', []), np.int32))
    manifest={'schema_version':'deepddix.features.v2','created_at_utc':utc_now(),
              'prepared_file_hashes':sm['prepared_file_hashes'],'split_manifest_sha256':sha256(split/'manifest.json'),
              'files':{name:sha256(out/name) for name in ['features.npz','pca_fit.npz', *reference_files]},
              'n_rows':len(pa),'n_molecules':len(ids),'label_ids':labels,'label_sentences':{str(k):v for k,v in sentences.items()},
              'symmetric_type_mask':symmetric.tolist(),'type_observation_policy':'Directional slots only on observed role rows; symmetric slots once per canonical unordered pair; masked slots are not negatives',
              'type_semantics_schema':semantics['schema_version'],
              'type_semantics_sha256':sha256(prepared/'type_semantics.json'),
              'label_index_base':semantics.get('label_index_base', min(labels)),
              'generic_type_ids':semantics.get('generic_type_ids', []),
              'generic_type_policy':'Exact generic adverse-effect statement semantics; numeric annotation IDs have no intrinsic clinical meaning',
              'feature_seed':int(seed),
              'atom_dim':int(x.shape[1]),'bond_dim':int(e.shape[1]),'pca_dim':pca_components,
              'pca_effective_components':effective,'pca_fit_molecule_count':len(train_molecules),
              'pca_reference_count':len(reference_fps),'pca_fit_uses_train_only':True,
              'pca_reference_selection':reference_selection,
              'fingerprint':FINGERPRINT_DESCRIPTION,
              'graph_atom_features':'atomic number 1..118+other, total degree, charge, chirality, H count, hybridization, aromatic/ring flags, mass/100',
              'graph_bond_features':'bond type, stereo, conjugation and ring flags; two directed edges per bond',
              'molecular_cache':cache_record,
              'fitted_statistics_from_validation_calibration_or_test':False,'environment':environment(),
              'elapsed_seconds':time.monotonic()-began}
    if approved_protocol is not None:
        manifest['approved_reference_protocol'] = approved_protocol
    save_json(out/'manifest.json',manifest);save_json(out/'status.json',{'status':'completed_features','finished_at_utc':utc_now()})
    return manifest
