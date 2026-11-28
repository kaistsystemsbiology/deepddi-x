from __future__ import annotations
import argparse
import copy
import fcntl
import json
import math
import os
import random
import signal
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .models import FeatureStore, PairModel, batches
from .utils import (
    code_hashes,
    environment,
    new_directory,
    read_json,
    save_json,
    sha256,
    utc_now,
    verify_features,
)




for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ.setdefault(_name,'2')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def configure_runtime(device,threads,memory_fraction,seed,work_duty):
    if not 1<=threads<=8 or not .05<=memory_fraction<=.60 or not .1<=work_duty<=1.:
        raise ValueError('Invalid resource limits')
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[name]=str(threads)
    torch.set_num_threads(threads)

    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    actual='cpu';memory_applied=None;gpu_name=None
    if device=='cuda':
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError('CUDA worker requires exactly one visible GPU; use one GPU per worker')
        torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(memory_fraction,0)
        torch.cuda.manual_seed_all(seed);actual='cuda:0';memory_applied=memory_fraction
        gpu_name=torch.cuda.get_device_name(0)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

    torch.use_deterministic_algorithms(True,warn_only=True)
    return torch.device(actual),{'device_actual':actual,'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'actual_CPU_threads':torch.get_num_threads(),'actual_interop_threads':torch.get_num_interop_threads(),
            'cuda_memory_fraction_applied':memory_applied,'work_duty':work_duty,'gpu_name':gpu_name,
            'hard_gpu_utilization_cap':False,'bitwise_cross_hardware_reproducibility_guaranteed':False}


def model_configuration(args,features):
    return {'architecture':args.architecture,'atom_dim':features['atom_dim'],'bond_dim':features['bond_dim'],
            'n_labels':len(features['label_ids']),'pca_dim':features['pca_dim'],'hidden':args.hidden,'depth':args.depth,
            'dropout':args.dropout,'mlp_width':args.mlp_width,'mlp_layers':args.mlp_layers,'mlp_dropout':args.mlp_dropout,
            'symmetric_type_mask':features.get('symmetric_type_mask',[False]*len(features['label_ids'])),
            'severity_head':getattr(args,'severity_head','softmax'),
            'dense_encoder_width':getattr(args,'dense_encoder_width',256),
            'dense_encoder_dim':getattr(args,'dense_encoder_dim',128)}


def task_rows(store,indices,task):
    indices=np.asarray(indices,np.int64)
    if task=='type':return indices[store.data['type_mask'][indices].astype(bool)]
    if task=='severity':return indices[store.data['severity_mask'][indices].astype(bool)]
    return indices


def observed_type_mask(store,rows,row_mask,n_labels):

    if hasattr(store,'label_mask'):
        observed=np.asarray(store.label_mask(rows),bool)
    else:
        observed=np.broadcast_to(np.asarray(row_mask,bool)[:,None],(len(rows),n_labels))
    if observed.shape!=(len(rows),n_labels):raise ValueError('Type observation mask shape mismatch')
    return observed & np.asarray(row_mask,bool)[:,None]


def training_statistics(store,rows,task,pos_weight_mode):
    k=store.n_labels;positive=np.zeros(k,np.int64);observed_counts=np.zeros(k,np.int64)
    nt=0;ns=0;severity_counts=np.zeros(3,np.int64)
    for part in batches(rows,8192):
        y,tm,sev,sm=store.targets(part)
        observed=observed_type_mask(store,part,tm,k)
        positive+=np.where(observed,y,0).sum(0).astype(np.int64)
        observed_counts+=observed.sum(0);nt+=int(observed.any(1).sum());ns+=int(sm.sum())
        severity_counts+=np.bincount(sev[sm],minlength=3)
    active=(positive>0) if task in {'joint','type'} else np.zeros(k,dtype=bool)
    if task in {'joint','type'} and (nt==0 or active.sum()==0):raise ValueError('No type labels in training')
    if task in {'joint','severity'} and (ns==0 or np.any(severity_counts==0)):
        raise ValueError('Severity training requires all three classes; inspect mapping/split support')
    weights=np.ones(k,np.float32)
    if pos_weight_mode=='sqrt':
        weights[active]=np.clip(np.sqrt((observed_counts[active]-positive[active])/positive[active]),1.,20.)


    type_reference=1.;supervised_type_rows=0
    if active.any():
        p=np.clip(positive[active]/np.maximum(observed_counts[active],1),1e-7,1-1e-7)
        optimum=weights[active]*p/(1-p+weights[active]*p)


        total=0.
        for part in batches(rows,8192):
            y,tm,_,_=store.targets(part)
            observed=observed_type_mask(store,part,tm,k)[:,active]
            counts=observed.sum(1);eligible=counts>0
            losses=-weights[active]*y[:,active]*np.log(optimum)-(1-y[:,active])*np.log(1-optimum)
            total+=float((np.where(observed,losses,0).sum(1)[eligible]/counts[eligible]).sum())
            supervised_type_rows+=int(eligible.sum())
        type_reference=total/max(supervised_type_rows,1)
    proportions=severity_counts/max(ns,1)
    severity_reference=float(-np.sum(proportions[proportions>0]*np.log(proportions[proportions>0]))) if ns else 1.
    return {'type_positive_counts':positive.tolist(),'type_observed_counts':observed_counts.tolist(),
            'type_observed_rows':nt,'type_train_active':active.tolist(),
            'type_pos_weights':weights.tolist(),'severity_counts':severity_counts.tolist(),'severity_observed_rows':ns,
            'type_supervised_rows':supervised_type_rows if task in {'joint','type'} else 0,
            'severity_supervised_rows':ns if task in {'joint','severity'} else 0,
            'type_reference_loss':max(type_reference,1e-6),'severity_reference_loss':max(severity_reference,1e-6),
            'type_loss_denominator':'mean over observed train-active labels per row, then mean over rows with at least one eligible label'}


class TaskLoss:
    def __init__(self,statistics,task,device,severity_weight=1.):
        self.task=task;self.severity_weight=severity_weight
        self.active=torch.tensor(statistics['type_train_active'],dtype=torch.bool,device=device)
        self.weights=torch.tensor(statistics['type_pos_weights'],dtype=torch.float32,device=device)

    def __call__(self,output,batch):
        ty,se=output;total=ty.sum()*0+se.sum()*0
        sums={'type_loss_sum':0.,'type_rows':0,'severity_loss_sum':0.,'severity_rows':0}
        tm=batch['type_mask'];sm=batch['severity_mask']
        if self.task in {'joint','type'} and tm.any() and self.active.any():
            observed=batch.get('type_label_mask',tm[:,None]).bool().expand_as(ty)
            observed=observed & tm[:,None] & self.active[None,:]
            counts=observed.sum(1);eligible=counts>0
            if eligible.any():

                target=torch.where(observed,batch['y_type'],torch.zeros_like(ty))
                element=nn.functional.binary_cross_entropy_with_logits(ty,target,pos_weight=self.weights,reduction='none')
                losses=torch.where(observed,element,torch.zeros_like(element)).sum(1)[eligible]/counts[eligible]
                total=total+losses.mean()
                sums.update(type_loss_sum=float(losses.detach().sum()),type_rows=int(eligible.sum()))
        if self.task in {'joint','severity'} and sm.any():
            losses=nn.functional.cross_entropy(se[sm],batch['y_severity'][sm],reduction='none')
            total=total+self.severity_weight*losses.mean()
            sums.update(severity_loss_sum=float(losses.detach().sum()),severity_rows=int(sm.sum()))
        sums.update(classification_counts(output,batch,self.active,self.task))
        return total,sums


def classification_counts(output,batch,active,task):

    ty,se=output;counts={}
    with torch.no_grad():
        if task in {'joint','type'}:
            observed=batch.get('type_label_mask',batch['type_mask'][:,None]).bool().expand_as(ty)
            observed=observed & batch['type_mask'][:,None] & active[None,:]
            positive=(batch['y_type']>.5) & observed
            predicted=(ty>=0) & observed
            values=torch.stack([(positive & predicted).sum(0),
                                (~positive & predicted & observed).sum(0),
                                (positive & ~predicted).sum(0)]).cpu().tolist()
            counts.update(dict(zip(['type_tp','type_fp','type_fn'],values)))
        if task in {'joint','severity'}:
            observed=batch['severity_mask'];truth=batch['y_severity'][observed]
            prediction=se[observed].argmax(1)
            counts['severity_confusion']=torch.bincount(3*truth+prediction,minlength=9).cpu().tolist()
    return counts


def merge_sums(destination,source):
    for key,value in source.items():
        if isinstance(value,list):
            before=destination.get(key,[0]*len(value))
            if len(before)!=len(value):raise ValueError('Accumulated class counts changed dimensions')
            destination[key]=[int(a)+int(b) for a,b in zip(before,value)]
        else:destination[key]=destination.get(key,0)+value


def summarize_loss(sums,statistics,task,severity_weight,checkpoint_rule='loss'):
    result={};normalized=[]
    for name,reference,weight in [('type','type_reference_loss',1.),('severity','severity_reference_loss',severity_weight)]:
        count=int(sums.get(name+'_rows',0));result[name+'_rows']=count
        result[name+'_loss']=sums.get(name+'_loss_sum',0.)/count if count else None
        if task in {'joint',name}:
            if count==0:raise ValueError('No observed '+name+' rows in required partition')
            normalized.append(weight*result[name+'_loss']/statistics[reference])
    normalized_nll=sum(normalized)/sum([1. if x=='type' else severity_weight for x in ['type','severity'] if task in {'joint',x}])
    result['normalized_nll']=normalized_nll
    scores=[]
    if task in {'joint','type'}:
        active=np.asarray(statistics['type_train_active'],bool)
        tp=np.asarray(sums.get('type_tp',[]),np.int64)
        fp=np.asarray(sums.get('type_fp',[]),np.int64)
        fn=np.asarray(sums.get('type_fn',[]),np.int64)
        if tp.shape==active.shape and fp.shape==active.shape and fn.shape==active.shape:
            denominator=2*tp+fp+fn
            f1=np.divide(2*tp,denominator,out=np.zeros_like(tp,dtype=np.float64),where=denominator>0)
            result['type_macro_f1']=float(f1[active].mean())
            result['type_macro_label_count']=int(active.sum())
            scores.append(result['type_macro_f1'])
        elif checkpoint_rule=='macro_f1':raise ValueError('Type macro-F1 selection requires class counts')
    if task in {'joint','severity'}:
        confusion=np.asarray(sums.get('severity_confusion',[]),np.int64)
        if confusion.shape==(9,):
            confusion=confusion.reshape(3,3);tp=np.diag(confusion)
            denominator=confusion.sum(1)+confusion.sum(0)
            f1=np.divide(2*tp,denominator,out=np.zeros(3,np.float64),where=denominator>0)
            result['severity_macro_f1']=float(f1.mean())
            result['severity_accuracy']=float(tp.sum()/max(confusion.sum(),1))
            scores.append(result['severity_macro_f1'])
        elif checkpoint_rule=='macro_f1':raise ValueError('Severity macro-F1 selection requires class counts')
    result['mean_task_macro_f1']=float(np.mean(scores)) if scores else None
    result['checkpoint_rule']=checkpoint_rule
    result['type_decision_probability_threshold']=.5
    result['selection_loss']=(1.-result['mean_task_macro_f1']) if checkpoint_rule=='macro_f1' else normalized_nll
    return result


def pause_after_work(device,began,work_duty):
    if device.type=='cuda':torch.cuda.synchronize()
    work=time.monotonic()-began
    pause=work*(1./work_duty-1.)
    if pause>0:time.sleep(pause)
    return work,pause


def one_epoch(model,store,rows,optimizer,loss_function,args,device,epoch,training=True,limit_batches=0,
              aggregate=None,start_batch=0,boundary_callback=None,stop_check=None):






    model.train(training)
    aggregate=copy.deepcopy(aggregate) if aggregate else {}
    for key,value in [('seconds',0.),('rows_processed',0),('batches',0),('work_seconds',0.),('pause_seconds',0.)]:
        aggregate.setdefault(key,value)
    if int(aggregate['batches'])!=start_batch:raise ValueError('Checkpoint batch cursor and aggregate disagree')
    for inactive in model.inactive_modules(args.task):inactive.eval()
    total_batches=0
    context=torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_index,ix in enumerate(batches(rows,args.batch_size,args.seed+epoch if training else None)):
            total_batches=batch_index+1
            if batch_index<start_batch:continue
            from .utils import cooperative_wait
            cooperative_wait(device,stop_check=stop_check)
            batch_began=time.monotonic()
            batch=store.batch(ix,args.architecture,device)
            if training:optimizer.zero_grad(set_to_none=True)
            output=model(batch);loss,sums=loss_function(output,batch)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            if training:
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
                if aggregate['batches']==0 and (Path(args.output)/'status.json').is_file():
                    observed=read_json(Path(args.output)/'status.json')
                    observed['training_executed']=True;save_json(Path(args.output)/'status.json',observed)
            merge_sums(aggregate,sums)
            aggregate['rows_processed']+=len(ix);aggregate['batches']=batch_index+1
            work,pause=pause_after_work(device,batch_began,args.work_duty)
            aggregate['work_seconds']+=work;aggregate['pause_seconds']+=pause
            aggregate['seconds']+=time.monotonic()-batch_began
            if boundary_callback is not None:boundary_callback(aggregate,batch_index+1)
            if aggregate['batches']%100==0:
                print(f'EPOCH={epoch} MODE={"train" if training else "valid"} BATCH={aggregate["batches"]} ROWS={aggregate["rows_processed"]}',flush=True)
            if limit_batches and aggregate['batches']>=limit_batches:break
    if start_batch>total_batches:raise ValueError('Checkpoint batch cursor exceeds this partition')
    return aggregate


def _fsync_directory(path):
    fd=os.open(str(path),os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def atomic_torch_save(path,content):

    path=Path(path);tmp=path.with_name(path.name+'.writing')
    with tmp.open('wb') as handle:
        torch.save(content,handle);handle.flush();os.fsync(handle.fileno())
    os.replace(tmp,path);_fsync_directory(path.parent)


def _cpu_copy(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:_cpu_copy(v) for k,v in value.items()}
    if isinstance(value,list):return [_cpu_copy(v) for v in value]
    if isinstance(value,tuple):return tuple(_cpu_copy(v) for v in value)
    return copy.deepcopy(value)


def capture_rng():
    state=np.random.get_state()
    return {'python_rng_state':random.getstate(),
            'numpy_rng_state':{'algorithm':state[0],'keys':torch.tensor(state[1].astype(np.int64)),
                               'position':int(state[2]),'has_gauss':int(state[3]),'cached_gaussian':float(state[4])},
            'torch_rng_state':torch.get_rng_state().clone(),
            'cuda_rng_states':[x.cpu().clone() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else []}


def restore_rng(state,device):
    random.setstate(state['python_rng_state']);ns=state['numpy_rng_state']
    np.random.set_state((ns['algorithm'],ns['keys'].cpu().numpy().astype(np.uint32),
                         ns['position'],ns['has_gauss'],ns['cached_gaussian']))
    torch.set_rng_state(state['torch_rng_state'].cpu())
    if device.type=='cuda':
        if len(state['cuda_rng_states'])!=torch.cuda.device_count():raise ValueError('Resume CUDA RNG device count mismatch')
        torch.cuda.set_rng_state_all(state['cuda_rng_states'])


def checkpoint(model,optimizer,epoch,best,best_epoch,stale,args,config,statistics,features,split_hash,feature_hash):

    result={'schema_version':'deepddix.checkpoint.v2','model_state':_cpu_copy(model.state_dict()),
            'optimizer_state':_cpu_copy(optimizer.state_dict()),'epoch':epoch,
            'best_validation_loss':best,'best_epoch':best_epoch,'stale_epochs':stale,
            'model_config':copy.deepcopy(config),'train_args':_argument_dict(args),
            'training_statistics':copy.deepcopy(statistics),'label_ids':list(features['label_ids']),
            'split_manifest_sha256':split_hash,'feature_manifest_sha256':feature_hash,
            'source_code_hashes':code_hashes()}
    result.update(capture_rng());return result


def interrupted(signum,frame):

    raise KeyboardInterrupt('Interrupted by signal '+str(signum))


class StopRequest:
    def __init__(self):self.signum=None
    def __call__(self,signum,frame):
        if self.signum is None:self.signum=int(signum)
    def raise_if_requested(self):
        if self.signum is not None:raise KeyboardInterrupt('Checkpoint saved at completed batch boundary after signal '+str(self.signum))


@contextmanager
def run_lock(out):

    fd=os.open(str(Path(out)/'.training.lock'),os.O_RDWR|os.O_CREAT,0o600)
    try:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise RuntimeError('Another training process owns this run directory: '+str(out)) from exc
        os.ftruncate(fd,0);os.write(fd,(json.dumps({'pid':os.getpid(),'acquired_at_utc':utc_now()})+'\n').encode())
        os.fsync(fd)
        yield
    finally:
        fcntl.flock(fd,fcntl.LOCK_UN);os.close(fd)


def _argument_dict(args):
    return {key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()}


def _frozen_args(args):
    ignored={'output','prepared','split','features','resume','resume_in_place'}
    return {key:value for key,value in _argument_dict(args).items() if key not in ignored}


def _identity(args):
    env=environment()
    return {'schema_version':'deepddix.training_identity.v2','source_code_hashes':code_hashes(),
            'frozen_args':_frozen_args(args),'split_manifest_sha256':sha256(args.split/'manifest.json'),
            'feature_manifest_sha256':sha256(args.features/'manifest.json'),
            'runtime_versions':{'python':list(sys.version_info[:3]),
                                'torch':env['packages']['torch'],'numpy':env['packages']['numpy']}}


def verify_resume_identity(prior,current,allow_extended_epochs=False):
    for key in ['schema_version','source_code_hashes','split_manifest_sha256','feature_manifest_sha256','runtime_versions']:
        if prior.get(key)!=current.get(key):raise ValueError('Resume identity mismatch: '+key)
    before=copy.deepcopy(prior['frozen_args']);after=copy.deepcopy(current['frozen_args'])
    if allow_extended_epochs:
        if after['epochs']<before['epochs']:raise ValueError('Resume NEW cannot reduce the original maximum epochs')
        before.pop('epochs');after.pop('epochs')
    changed=sorted(key for key in set(before)|set(after) if before.get(key)!=after.get(key))
    if changed:raise ValueError('Resume changed frozen training setting(s): '+', '.join(changed))


def _tensor_tree_equal(a,b):
    if torch.is_tensor(a) or torch.is_tensor(b):return torch.is_tensor(a) and torch.is_tensor(b) and torch.equal(a,b)
    if type(a)!=type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(_tensor_tree_equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(_tensor_tree_equal(x,y) for x,y in zip(a,b))
    return a==b


def _restore_best(out,best_checkpoint):
    if best_checkpoint is None:return False
    path=out/'best.pt';matches=False
    if path.is_file():
        try:matches=_tensor_tree_equal(torch.load(path,map_location='cpu',weights_only=True),best_checkpoint)
        except Exception:matches=False
    if not matches:atomic_torch_save(path,best_checkpoint)
    return not matches


def _write_history(out,history):
    tmp=out/'epochs.jsonl.writing'
    with tmp.open('w',encoding='utf-8') as handle:
        for item in history:handle.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
        handle.flush();os.fsync(handle.fileno())
    os.replace(tmp,out/'epochs.jsonl')


def _new_progress(epoch=0,completed_epochs=0,global_step=0):
    return {'phase':'train','epoch_index':epoch,'train_next_batch':0,'valid_next_batch':0,
            'train_aggregate':{},'valid_aggregate':{},'global_step':global_step,'completed_epochs':completed_epochs}


def _validate_progress(progress,history,args,train,valid):
    if progress.get('phase') not in {'train','validation','completed'}:raise ValueError('Unknown checkpoint phase')
    for key in ['epoch_index','train_next_batch','valid_next_batch','global_step','completed_epochs']:
        if not isinstance(progress.get(key),int) or progress[key]<0:raise ValueError('Invalid checkpoint cursor: '+key)
    if progress['completed_epochs']!=len(history):raise ValueError('Checkpoint history and completed epoch count disagree')
    if progress['epoch_index']!=len(history):raise ValueError('Checkpoint epoch cursor and history disagree')
    for name,rows in [('train',train),('valid',valid)]:
        cursor=progress[name+'_next_batch'];aggregate=progress[name+'_aggregate']
        if cursor!=int(aggregate.get('batches',0)):raise ValueError('Checkpoint cursor and aggregate disagree: '+name)
        sizes=[len(x) for x in batches(rows,args.batch_size,args.seed+progress['epoch_index'] if name=='train' else None)]
        if cursor>len(sizes) or int(aggregate.get('rows_processed',0))!=sum(sizes[:cursor]):
            raise ValueError('Checkpoint cursor and deterministic batch membership disagree: '+name)


def run(args,epoch_callback=None):





    for key,default in [('resume',None),('resume_in_place',False),('checkpoint_every_batches',100),('checkpoint_every_seconds',300.),('severity_head','softmax'),
                        ('dense_encoder_width',256),('dense_encoder_dim',128),('checkpoint_rule','macro_f1')]:
        if not hasattr(args,key):setattr(args,key,default)
    if (args.architecture,args.task,args.severity_head) != ('mlp_separate','joint','softmax'):
        raise ValueError('Only the final DeepDDI-X configuration is supported')
    for key in ['prepared','split','features','output']:setattr(args,key,Path(getattr(args,key)).expanduser().resolve())
    if args.resume is not None:args.resume=Path(args.resume).expanduser().resolve()
    if args.epochs<1 or args.patience<1 or args.batch_size<2 or args.depth<1 or args.hidden<8 or args.lr<=0 or args.severity_weight<=0:
        raise ValueError('Invalid training hyperparameters')
    if args.checkpoint_every_batches<1 or args.checkpoint_every_seconds<=0:raise ValueError('Checkpoint intervals must be positive')
    if args.resume_in_place and args.resume is not None:raise ValueError('Choose --resume-in-place OR --resume SOURCE --output NEW')
    if args.benchmark_batches and args.resume is not None:raise ValueError('A benchmark cannot resume a scientific checkpoint')
    if args.resume_in_place:
        out=args.output
        if not out.is_dir():raise ValueError('--resume-in-place requires an existing run directory')
    else:out=new_directory(args.output)
    with run_lock(out):return _run_locked(args,out,epoch_callback)


def _run_locked(args,out,epoch_callback):
    began=time.monotonic()
    old_status=read_json(out/'status.json') if (out/'status.json').is_file() else {}
    status={'status':'starting','started_at_utc':old_status.get('started_at_utc',utc_now()),
            'training_executed':False,'test_used':False,'calibration_used':False,'resume_in_place':bool(args.resume_in_place)}

    stop=StopRequest();previous={sig:signal.signal(sig,stop) for sig in (signal.SIGTERM,signal.SIGINT)}
    runtime={'epochs':[],'environment':environment()}
    elapsed_before=0.;progress=_new_progress();history=[];best=math.inf;best_epoch=-1;stale=0;best_checkpoint=None
    validated_attempt=False;invocation_start_step=0
    try:
        current_identity=_identity(args)
        runtime['source_code_hashes']=current_identity['source_code_hashes']
        identity_path=out/'checkpoint_identity.json'
        if args.resume_in_place:
            if identity_path.is_file():verify_resume_identity(read_json(identity_path),current_identity)
            else:

                unexpected=[p.name for p in out.iterdir() if p.name!='.training.lock' and not p.name.endswith('.writing')]
                if unexpected:raise ValueError('Cannot prove safe initialization without checkpoint_identity.json: '+', '.join(unexpected))
        completed_reuse=args.resume_in_place and old_status.get('status')=='completed_training'
        if completed_reuse:



            if not (out/'best.pt').is_file():
                raise ValueError('Completed run selected checkpoint is missing')
            if old_status.get('selected_checkpoint_sha256')!=sha256(out/'best.pt'):
                raise ValueError('Completed run selected checkpoint hash differs from its recorded result')
            if not (out/'last.pt').is_file():
                raise ValueError('Completed run lacks its authoritative last.pt')
        if not identity_path.is_file():save_json(identity_path,current_identity)
        fm=verify_features(args.prepared,args.split,args.features)
        split_hash=current_identity['split_manifest_sha256'];feature_hash=current_identity['feature_manifest_sha256']
        device,hardware=configure_runtime(args.device,args.threads,args.memory_fraction,args.seed,args.work_duty)
        runtime['hardware']=hardware
        store=FeatureStore(args.features/'features.npz')
        required_masks={'type_label_mask_bits','symmetric_type_mask'}
        if not required_masks.issubset(store.data):
            raise ValueError('Training requires v2 per-label observation and symmetry masks; rebuild the feature cache with this frozen package')
        if store.data['symmetric_type_mask'].astype(bool).tolist()!=fm.get('symmetric_type_mask'):
            raise ValueError('Feature array and manifest symmetry masks disagree; rebuild v2 features')
        train=task_rows(store,np.load(args.split/'train.npy',allow_pickle=False),args.task)
        valid=None if args.benchmark_batches else task_rows(store,np.load(args.split/'valid.npy',allow_pickle=False),args.task)
        if len(train)<2:raise ValueError('Too few training rows')
        if valid is not None and len(valid)==0:raise ValueError('Empty validation partition')
        statistics=training_statistics(store,train,args.task,args.type_pos_weight)
        config=model_configuration(args,fm);model=PairModel(**config).to(device)
        model.freeze_inactive_modules(args.task)
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr,weight_decay=args.weight_decay)
        loss_function=TaskLoss(statistics,args.task,device,args.severity_weight)
        runtime.update(n_train=len(train),n_valid=len(valid) if valid is not None else None,model_config=config,
            parameter_count=sum(p.numel() for p in model.parameters()),trainable_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
            training_statistics=statistics,split_manifest_sha256=split_hash,feature_manifest_sha256=feature_hash,
            checkpoint_selection=('maximum validation macro-F1; joint tasks use equal mean of fixed-scope type and severity macros; fixed type probability threshold 0.5' if args.checkpoint_rule=='macro_f1' else 'minimum mean task NLL normalized by constant training-marginal predictor; validation only'),
            checkpoint_objective_key='selection_loss',checkpoint_objective_definition=('1 - mean_task_macro_f1' if args.checkpoint_rule=='macro_f1' else 'normalized_nll'),
            training_loss='type weighted BCE on observed labels; severity_weight times exact observed-row three-class negative log likelihood',
            args=_argument_dict(args),checkpoint_schema='deepddix.checkpoint.v2',
            timing_note='cumulative persisted time plus current session; work lost to SIGKILL after the last checkpoint is not recoverable as timing evidence')
        if args.benchmark_batches:
            if args.resume_in_place and old_status.get('status')=='benchmark_completed':
                return read_json(out/'benchmark.json')
            validated_attempt=True
            save_json(out/'runtime.json',runtime);status['status']='running';save_json(out/'status.json',status)
            def benchmark_boundary(aggregate,cursor):stop.raise_if_requested()
            actual=one_epoch(model,store,train,optimizer,loss_function,args,device,0,True,args.benchmark_batches,boundary_callback=benchmark_boundary,stop_check=stop.raise_if_requested)
            eps=actual['rows_processed']/actual['seconds'];per_epoch=len(train)/eps
            report={'schema_version':'deepddix.benchmark.v1','status':'benchmark_completed','architecture':args.architecture,'task':args.task,
                    'n_train_rows':len(train),'measured_batches':actual['batches'],'measured_examples':actual['rows_processed'],
                    'elapsed_seconds':actual['seconds'],'examples_per_second':eps,'seconds_per_train_epoch':per_epoch,
                    'max_epochs':args.epochs,'estimated_training_hours_upper':per_epoch*args.epochs/3600.,
                    'estimate_scope':'extrapolated training compute including cooperative pauses; excludes validation/calibration/test/setup, not a guaranteed upper bound',
                    'peak_allocated_bytes':torch.cuda.max_memory_allocated(0) if device.type=='cuda' else 0,
                    'hardware':hardware,'batch_size':args.batch_size,'seed':args.seed,'trained_checkpoint_for_science':False,
                    'measurement_includes_first_batch_warmup':True,'n_valid_rows_evaluated':0,'n_test_rows_evaluated':0,'finished_at_utc':utc_now()}
            save_json(out/'benchmark.json',report);runtime.update(total_seconds=time.monotonic()-began,benchmark=report)
            save_json(out/'runtime.json',runtime)
            status.update(status='benchmark_completed',training_executed=True,finished_at_utc=utc_now(),trained_checkpoint_for_science=False)
            save_json(out/'status.json',status);return report
        source=(out/'last.pt') if args.resume_in_place and (out/'last.pt').is_file() else args.resume
        if source is not None:
            prior=torch.load(source,map_location='cpu',weights_only=True)
            if prior.get('schema_version')!='deepddix.checkpoint.v2' or 'resume_identity' not in prior:
                raise ValueError('This checkpoint lacks v2 step/RNG identity; do not silently treat an old epoch checkpoint as exact resume')
            verify_resume_identity(prior['resume_identity'],current_identity,allow_extended_epochs=not args.resume_in_place)
            for key,expected in [('model_config',config),('training_statistics',statistics),('label_ids',fm['label_ids'])]:
                if prior.get(key)!=expected:raise ValueError('Resume derived input/configuration mismatch: '+key)
            progress=copy.deepcopy(prior['progress']);history=copy.deepcopy(prior['history'])
            _validate_progress(progress,history,args,train,valid)
            best=float(prior['best_validation_loss']);best_epoch=int(prior['best_epoch']);stale=int(prior['stale_epochs'])
            best_checkpoint=prior.get('best_checkpoint')
            if best_checkpoint is None and best_epoch>=0:
                if prior.get('snapshot_role')=='selected_best':best_checkpoint=copy.deepcopy(prior)
                else:raise ValueError('Checkpoint lost its recoverable best state')
            if best_checkpoint is not None:
                for key,expected in [('model_config',config),('training_statistics',statistics),('label_ids',fm['label_ids'])]:
                    if best_checkpoint.get(key)!=expected:raise ValueError('Embedded best identity mismatch: '+key)
                if best_checkpoint['epoch']!=best_epoch or best_checkpoint['best_validation_loss']!=best:
                    raise ValueError('Embedded best checkpoint does not match the early-stopping state')
            if completed_reuse:
                if progress['phase']!='completed':
                    raise ValueError('Completed run status disagrees with its last checkpoint phase')
                selected=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
                if best_checkpoint is None or not _tensor_tree_equal(selected,best_checkpoint):
                    raise ValueError('Completed run selected checkpoint differs from its authoritative best state')


                result=read_json(out/'runtime.json')
                result.update(reused_completed_run=True,optimizer_steps_this_invocation=0)
                save_json(out/('resume_reuse_check_'+str(time.time_ns())+'.json'),
                          {'status':'verified_completed_run_reused','at_utc':utc_now(),
                           'training_executed_this_invocation':False,'optimizer_steps_this_invocation':0,
                           'checkpoint_sha256':sha256(out/'best.pt'),'last_checkpoint_sha256':sha256(out/'last.pt')})
                return result
            if not args.resume_in_place and progress['phase']=='completed':
                if stale>=args.patience:raise ValueError('Prior run already met early stopping; protocol cannot reset patience')
                if progress['epoch_index']>=args.epochs:raise ValueError('Resume already reached requested maximum epochs')
                progress['phase']='train';progress.pop('stop_reason',None)
            model.load_state_dict(prior['model_state']);optimizer.load_state_dict(prior['optimizer_state'])


            restore_rng(prior,device)
            elapsed_before=float(prior.get('elapsed_seconds',0.))
            runtime['resume']={'checkpoint':str(source),'sha256':sha256(source),'in_place':bool(args.resume_in_place),
                               'global_step':progress['global_step'],'phase':progress['phase'],
                               'epoch_index':progress['epoch_index'],'train_next_batch':progress['train_next_batch'],
                               'valid_next_batch':progress['valid_next_batch']}
            runtime['best_reconstructed_from_last']=_restore_best(out,best_checkpoint)
        elif args.resume_in_place:
            if old_status.get('training_executed') or (out/'best.pt').exists() or (out/'epochs.jsonl').exists():
                raise ValueError('Run contains training evidence but no authoritative last.pt; cannot safely reset it')
            runtime['resume']={'in_place':True,'initialization_restarted_before_first_checkpoint':True}
        validated_attempt=True;invocation_start_step=progress['global_step']
        runtime['epochs']=history
        last_save_time=time.monotonic();last_save_step=progress['global_step']
        def snapshot(role='last'):
            last_epoch=history[-1]['epoch_index'] if history else -1
            ck=checkpoint(model,optimizer,last_epoch,best,best_epoch,stale,args,config,statistics,fm,split_hash,feature_hash)
            ck.update(progress=copy.deepcopy(progress),history=copy.deepcopy(history),
                      resume_identity=copy.deepcopy(current_identity),source_code_hashes=current_identity['source_code_hashes'],
                      elapsed_seconds=elapsed_before+time.monotonic()-began,snapshot_role=role)
            if role=='last':ck['best_checkpoint']=best_checkpoint
            return ck
        def persist(reason):
            nonlocal last_save_time,last_save_step
            ck=snapshot();ck['checkpoint_reason']=reason
            atomic_torch_save(out/'last.pt',ck)


            _restore_best(out,best_checkpoint)
            _write_history(out,history)
            runtime.update(epochs=history,total_seconds=ck['elapsed_seconds'])
            save_json(out/'runtime.json',runtime)
            status.update(status='running',training_executed=progress['global_step']>0,
                          epoch_index=progress['epoch_index'],epochs_completed=progress['completed_epochs'],
                          global_step=progress['global_step'],phase=progress['phase'],
                          train_next_batch=progress['train_next_batch'],valid_next_batch=progress['valid_next_batch'],
                          checkpoint='last.pt',checkpoint_schema='deepddix.checkpoint.v2',checkpoint_reason=reason)
            if best_epoch>=0:status.update(best_epoch=best_epoch+1,best_epoch_index=best_epoch,best_validation_loss=best)
            save_json(out/'status.json',status)
            save_json(out/'checkpoint_metadata.json',{'schema_version':'deepddix.checkpoint_metadata.v2',
                      'checkpoint':'last.pt','checkpoint_sha256':sha256(out/'last.pt'),'progress':progress,
                      'best_epoch':best_epoch+1 if best_epoch>=0 else None,'has_best':best_checkpoint is not None,
                      'saved_at_utc':utc_now(),'reason':reason})
            last_save_time=time.monotonic();last_save_step=progress['global_step']
        if progress['phase']!='completed':persist('resume_loaded' if source is not None else 'initialized_before_first_step')
        if stop.signum is not None:
            persist('signal_before_next_batch');stop.raise_if_requested()
        while progress['phase']!='completed':
            epoch=progress['epoch_index']
            if epoch>=args.epochs:raise ValueError('Invalid resumable checkpoint beyond the epoch budget')
            def boundary(aggregate,cursor,training):
                name='train' if training else 'valid'
                progress[name+'_aggregate']=copy.deepcopy(aggregate);progress[name+'_next_batch']=cursor
                if training:progress['global_step']+=1
                due_batches=progress['global_step']-last_save_step>=args.checkpoint_every_batches
                due_time=time.monotonic()-last_save_time>=args.checkpoint_every_seconds
                if stop.signum is not None or due_batches or due_time:
                    persist('signal' if stop.signum is not None else 'batch_interval' if due_batches else 'time_interval')
                stop.raise_if_requested()
            if progress['phase']=='train':
                tr=one_epoch(model,store,train,optimizer,loss_function,args,device,epoch,True,
                             aggregate=progress['train_aggregate'],start_batch=progress['train_next_batch'],
                             boundary_callback=lambda aggregate,cursor:boundary(aggregate,cursor,True),stop_check=stop.raise_if_requested)
                progress['train_aggregate']=tr;progress['phase']='validation';persist('training_epoch_complete')
            va=one_epoch(model,store,valid,optimizer,loss_function,args,device,epoch,False,
                         aggregate=progress['valid_aggregate'],start_batch=progress['valid_next_batch'],
                         boundary_callback=lambda aggregate,cursor:boundary(aggregate,cursor,False),stop_check=stop.raise_if_requested)
            progress['valid_aggregate']=va;tr=progress['train_aggregate']
            tr_metrics=summarize_loss(tr,statistics,args.task,args.severity_weight,args.checkpoint_rule)
            va_metrics=summarize_loss(va,statistics,args.task,args.severity_weight,args.checkpoint_rule);current=va_metrics['selection_loss']
            improved=current<best-1e-6
            if improved:best=current;best_epoch=epoch;stale=0
            else:stale+=1
            entry={'epoch':epoch+1,'epoch_index':epoch,'train':tr_metrics,'valid':va_metrics,
                   'train_seconds':tr['seconds'],'validation_seconds':va['seconds'],
                   'train_rows_processed':tr['rows_processed'],'valid_rows_processed':va['rows_processed'],
                   'selected_as_best':improved,'stale_epochs':stale,'global_step':progress['global_step']}
            history.append(entry);progress=_new_progress(epoch+1,len(history),progress['global_step'])
            if stale>=args.patience or epoch+1>=args.epochs:
                progress.update(phase='completed',stop_reason='early_stopping' if stale>=args.patience else 'maximum_epochs')
            if improved:best_checkpoint=snapshot('selected_best')
            persist('epoch_complete')
            print(f'EPOCH_COMPLETED={epoch+1} VALID_SELECTION_LOSS={current:.6f} BEST_EPOCH={best_epoch+1}',flush=True)
            if epoch_callback is not None:
                rng=capture_rng()
                try:should_stop=bool(epoch_callback(copy.deepcopy(entry)))
                finally:restore_rng(rng,device)
                if should_stop:
                    progress.update(phase='completed',stop_reason='epoch_callback');persist('epoch_callback_stop')
            if stop.signum is not None:
                persist('signal_after_epoch');stop.raise_if_requested()
        if best_checkpoint is None or best_epoch<0:raise RuntimeError('Training finished without a selected validation checkpoint')
        _restore_best(out,best_checkpoint);_write_history(out,history)
        runtime.update(epochs=history,total_seconds=elapsed_before+time.monotonic()-began,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(0) if device.type=='cuda' else 0,
                       best_checkpoint_sha256=sha256(out/'best.pt'),last_checkpoint_sha256=sha256(out/'last.pt'),
                       stop_reason=progress.get('stop_reason'),reused_completed_run=bool(args.resume_in_place and old_status.get('status')=='completed_training'),
                       optimizer_steps_this_invocation=progress['global_step']-invocation_start_step)
        save_json(out/'runtime.json',runtime)
        final_status='stopped_by_callback' if progress.get('stop_reason')=='epoch_callback' else 'completed_training'
        status.update(status=final_status,training_executed=progress['global_step']>0,
                      finished_at_utc=old_status.get('finished_at_utc',utc_now()) if runtime['reused_completed_run'] else utc_now(),
                      reused_completed_run=runtime['reused_completed_run'],
                      training_executed_this_invocation=progress['global_step']>invocation_start_step,
                      optimizer_steps_this_invocation=progress['global_step']-invocation_start_step,
                      best_epoch=best_epoch+1,best_epoch_index=best_epoch,epochs_completed=len(history),
                      checkpoint_rule=args.checkpoint_rule,best_validation_objective=best,
                      best_validation_macro_f1=(1.-best) if args.checkpoint_rule=='macro_f1' else None,
                      global_step=progress['global_step'],selected_checkpoint='best.pt',selected_checkpoint_sha256=sha256(out/'best.pt'),
                      test_used=False,calibration_used=False,stop_reason=progress.get('stop_reason'))
        save_json(out/'status.json',status);return runtime
    except BaseException as exc:


        if args.resume_in_place and not validated_attempt:

            stamp=str(time.time_ns())
            save_json(out/('resume_verification_failure_'+stamp+'.json'),
                      {'status':'resume_blocked','error_type':type(exc).__name__,'error':str(exc),'at_utc':utc_now()})
            raise
        status['training_executed']=progress.get('global_step',0)>0 or old_status.get('training_executed',False)
        if (out/'status.json').is_file():status['training_executed']|=read_json(out/'status.json').get('training_executed',False)
        status.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',finished_at_utc=utc_now(),
                      error_type=type(exc).__name__,error=str(exc),resumable=(out/'last.pt').is_file(),
                      recovery_note='Only last.pt is authoritative; incomplete .writing files and partial current-batch state are ignored')
        save_json(out/'status.json',status);(out/'traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    finally:
        for sig,handler in previous.items():signal.signal(sig,handler)


def parser():
    p=argparse.ArgumentParser(description='Training and checkpoint recovery for DeepDDI-X.')
    for name in ['prepared','split','features','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--architecture',choices=['mlp_separate'],default='mlp_separate')
    p.add_argument('--task',choices=['joint'],default='joint')
    p.add_argument('--severity-head',choices=['softmax'],default='softmax')
    p.add_argument('--checkpoint-rule',choices=['loss','macro_f1'],default='macro_f1')
    p.add_argument('--dense-encoder-width',type=int,default=256)
    p.add_argument('--dense-encoder-dim',type=int,default=128)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--patience',type=int,default=8);p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--hidden',type=int,default=128);p.add_argument('--depth',type=int,default=3)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--weight-decay',type=float,default=.0001)
    p.add_argument('--dropout',type=float,default=.1);p.add_argument('--type-pos-weight',choices=['none','sqrt'],default='sqrt')
    p.add_argument('--severity-weight',type=float,default=1.)
    p.add_argument('--mlp-width',type=int,default=1024);p.add_argument('--mlp-layers',type=int,default=4);p.add_argument('--mlp-dropout',type=float,default=.3)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--memory-fraction',type=float,default=.35)
    p.add_argument('--work-duty',type=float,default=.70);p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--benchmark-batches',type=int,default=0);p.add_argument('--resume',type=Path)
    p.add_argument('--resume-in-place',action='store_true',help='Resume the existing --output directory without changing the frozen protocol')
    p.add_argument('--checkpoint-every-batches',type=int,default=100)
    p.add_argument('--checkpoint-every-seconds',type=float,default=300.)
    return p
