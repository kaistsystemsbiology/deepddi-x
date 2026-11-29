from __future__ import annotations
import copy
import json
import numpy as np
import torch
from torch import nn


class FeatureStore:
    def __init__(self, path):
        with np.load(path,allow_pickle=False) as d:
            self.data={key:d[key].copy() for key in d.files if key!='morgan_bits_packed'}
        self.n_rows=len(self.data['pair_a']);self.labels=self.data['label_ids'].tolist()
        self.n_labels=len(self.labels)
        self.type_semantics=json.loads(str(self.data['type_semantics_json'].item())) if 'type_semantics_json' in self.data else None
        self.generic_type_ids=self.data.get('generic_type_ids',np.asarray([],np.int32)).tolist()
        if self.type_semantics is not None and set(self.type_semantics['labels']) != {str(label) for label in self.labels}:
            raise ValueError('Feature label order and bound semantic inventory differ')

    def targets(self,rows):
        d=self.data
        return (np.unpackbits(d['type_bits'][rows],axis=1,count=self.n_labels).astype(np.float32),
                d['type_mask'][rows].astype(bool),d['severity'][rows].astype(np.int64),d['severity_mask'][rows].astype(bool))

    def label_mask(self,rows):
        if 'type_label_mask_bits' in self.data:
            return np.unpackbits(self.data['type_label_mask_bits'][rows],axis=1,count=self.n_labels).astype(bool)
        return np.broadcast_to(self.data['type_mask'][rows].astype(bool)[:,None],(len(rows),self.n_labels)).copy()

    def batch(self, rows, architecture, device):
        d=self.data;rows=np.asarray(rows,np.int64)
        a=d['pair_a'][rows];b=d['pair_b'][rows]
        out={'rows':rows}
        if architecture != 'mlp_separate':
            raise ValueError(f'Invalid architecture configuration: {architecture!r}')
        out.update(a_pca=torch.as_tensor(d['pca'][a],device=device),b_pca=torch.as_tensor(d['pca'][b],device=device))
        y,tm,sev,sm=self.targets(rows)
        out.update(y_type=torch.as_tensor(y,device=device),type_mask=torch.as_tensor(tm,device=device),
                   type_label_mask=torch.as_tensor(self.label_mask(rows),device=device),
                   y_severity=torch.as_tensor(sev,device=device),severity_mask=torch.as_tensor(sm,device=device))
        return out


def dense_head(input_dim,hidden,output_dim,dropout):
    return nn.Sequential(nn.Linear(input_dim,hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,output_dim))


class DenseDrugEncoder(nn.Module):

    def __init__(self, input_dim=50, width=256, output_dim=128, dropout=.1):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, output_dim), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, value):
        return self.network(value)


class SeverityOutput(nn.Module):

    def __init__(self, network, kind='softmax'):
        super().__init__()
        if kind != 'softmax':
            raise ValueError('Only the DeepDDI-X severity head is supported')
        self.network = network
        self.kind = kind

    @staticmethod
    def output_dimension(kind):
        if kind != 'softmax':
            raise ValueError('Only the DeepDDI-X severity head is supported')
        return 3

    def forward(self, value):
        return self.network(value)


class PairModel(nn.Module):
    def __init__(self, architecture, atom_dim, bond_dim, n_labels, pca_dim=50,
                 hidden=128, depth=3, dropout=.1, mlp_width=1024, mlp_layers=4,
                 mlp_dropout=.3, symmetric_type_mask=None, severity_head='softmax',
                 dense_encoder_width=256, dense_encoder_dim=128):
        super().__init__()
        self.architecture = architecture
        self.severity_head_kind = severity_head
        if n_labels < 1 or dense_encoder_width < 1 or dense_encoder_dim < 1:
            raise ValueError('Model dimensions must be positive')
        symmetry = (torch.zeros(n_labels, dtype=torch.bool) if symmetric_type_mask is None
                    else torch.as_tensor(symmetric_type_mask, dtype=torch.bool))
        if symmetry.shape != (n_labels,):
            raise ValueError('Symmetric label mask must match the ontology order')
        self.register_buffer('symmetric_type_mask', symmetry)
        severity_outputs = SeverityOutput.output_dimension(severity_head)
        if architecture != 'mlp_separate':
            raise ValueError(f'Invalid architecture configuration: {architecture!r}')
        self.type_encoder = DenseDrugEncoder(pca_dim, dense_encoder_width, dense_encoder_dim, dropout)
        self.severity_encoder = copy.deepcopy(self.type_encoder)
        self.type_head = dense_head(4 * dense_encoder_dim, 2 * dense_encoder_dim,
                                    n_labels, dropout)
        severity_network = dense_head(3 * dense_encoder_dim, dense_encoder_dim,
                                       severity_outputs, dropout)
        self.severity_head = SeverityOutput(severity_network, severity_head)

    def inactive_modules(self, task):
        if task != 'joint':
            raise ValueError('DeepDDI-X uses joint training')
        return []

    def freeze_inactive_modules(self, task):
        for module in self.inactive_modules(task):
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def _type_prediction(self, a, b):
        ty = self.type_head(torch.cat([a, b, a * b, a - b], 1))
        if self.symmetric_type_mask.any():
            reverse = self.type_head(torch.cat([b, a, a * b, b - a], 1))
            ty = torch.where(self.symmetric_type_mask, (ty + reverse) * .5, ty)
        return ty

    @staticmethod
    def _encode_pair(encoder, a, b):
        encoded = encoder(torch.cat([a, b], 0))
        return encoded[:len(a)], encoded[len(a):]

    def forward(self, batch):
        a, b = self._encode_pair(self.type_encoder, batch['a_pca'], batch['b_pca'])
        severity_a, severity_b = self._encode_pair(
            self.severity_encoder, batch['a_pca'], batch['b_pca'])
        ty = self._type_prediction(a, b)
        return ty, self.severity_head(torch.cat([
            severity_a + severity_b, torch.abs(severity_a - severity_b),
            severity_a * severity_b], 1))


def batches(indices,batch_size,shuffle_seed=None):
    indices=np.asarray(indices,np.int64).copy()
    if shuffle_seed is not None:np.random.default_rng(shuffle_seed).shuffle(indices)
    if len(indices)<2 and shuffle_seed is not None:raise ValueError('Need at least two training rows')
    chunks=[indices[i:i+batch_size] for i in range(0,len(indices),batch_size)]

    if shuffle_seed is not None and len(chunks)>1 and len(chunks[-1])==1:
        tail=chunks.pop()
        chunks[-1]=np.concatenate([chunks[-1],tail])
    yield from chunks
