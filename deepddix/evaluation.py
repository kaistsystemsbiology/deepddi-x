from __future__ import annotations
import csv
import fcntl
import gzip
import json
import os
import re
import shutil
import signal
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, logsumexp
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from .dataset import canonical_event_key, load_semantics, render_sentence
from .models import FeatureStore, PairModel, batches
from .preprocessing import AUDIT_FILE, REFERENCE_FILE
from .training import configure_runtime, interrupted, pause_after_work, task_rows
from .utils import (
    code_hashes,
    environment,
    input_paths,
    new_directory,
    read_json,
    save_json,
    sha256,
    utc_now,
    verify_features,
)




def fit_platt(logits,truth,initial=(0.,0.),regularization=0.,max_points=200000,seed=17):
    z=np.asarray(logits,float).ravel();y=np.asarray(truth,float).ravel()
    if len(z)>max_points:
        ix=np.random.default_rng(seed).choice(len(z),max_points,replace=False);z=z[ix];y=y[ix]
    if len(z)==0 or not 0<y.sum()<len(y):return {'log_scale':0.,'bias':0.,'status':'identity_insufficient_classes','fit_points':len(z)}
    center=np.asarray(initial,float)
    def objective(parameters):
        scale=np.exp(parameters[0]);value=scale*z+parameters[1]
        residual=expit(value)-y
        loss=np.mean(np.logaddexp(0.,value)-y*value)+regularization*np.sum((parameters-center)**2)
        gradient=np.asarray([np.mean(residual*z)*scale,np.mean(residual)])+2*regularization*(parameters-center)
        return float(loss),gradient
    result=minimize(objective,center,jac=True,method='L-BFGS-B',bounds=[(-3.,3.),(-10.,10.)],options={'maxiter':100})
    if not result.success or not np.isfinite(result.x).all():
        return {'log_scale':float(center[0]),'bias':float(center[1]),'status':'fallback_optimizer_failed','fit_points':len(z),'reason':str(result.message)}
    return {'log_scale':float(result.x[0]),'bias':float(result.x[1]),'status':'fitted','fit_points':len(z)}


def threshold_curve(probability,truth,grid):

    slots=np.searchsorted(grid,probability,side='right')
    positives=np.bincount(slots,weights=np.asarray(truth,float),minlength=len(grid)+1)
    negatives=np.bincount(slots,weights=1-np.asarray(truth,float),minlength=len(grid)+1)
    tp=np.cumsum(positives[::-1])[::-1][1:];fp=np.cumsum(negatives[::-1])[::-1][1:]
    fn=float(np.sum(truth))-tp
    return np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp),where=2*tp+fp+fn>0)


def fit_calibration(data,active,task,seed=17,min_threshold_positives=20,min_platt_positives=50):
    active=np.asarray(active,bool);k=len(active)
    result={'schema_version':'deepddix.calibration.v1','task':task,'fit_partition':'calibration',
            'test_used':False,'type_train_active':active.tolist(),'severity_hard_abstention_enabled':False,
            'type_threshold_grid':'0.01..0.99 step0.01','threshold_ties':'highest threshold',
            'minimum_positive_and_negative_for_label_threshold':min_threshold_positives,
            'minimum_positive_and_negative_for_label_platt':min_platt_positives}
    if task in {'joint','type'}:
        mask=data['type_mask'].astype(bool);z=data['type_logits'][mask];y=data['y_type'][mask]
        observed=data.get('type_label_mask',np.broadcast_to(data['type_mask'][:,None],data['y_type'].shape))[mask].astype(bool)
        if len(y)==0:raise ValueError('No type labels in calibration partition')
        if np.any(y.astype(bool)&~observed):raise ValueError('Positive calibration labels outside observation masks')
        eligible_entries=observed&active[None,:]
        global_fit=fit_platt(z[eligible_entries],y[eligible_entries],seed=seed)
        fits=[];probability=np.zeros_like(z,dtype=np.float32)
        for j in range(k):
            use=observed[:,j];pos=int(y[use,j].sum());neg=int(use.sum())-pos
            if not active[j]:fit={'log_scale':0.,'bias':0.,'status':'untrained_label','fit_points':0}
            elif min(pos,neg)>=min_platt_positives:
                fit=fit_platt(z[use,j],y[use,j],(global_fit['log_scale'],global_fit['bias']),regularization=.001,max_points=50000,seed=seed+j)
            else:fit={**global_fit,'status':'global_fallback_low_support'}
            fits.append({**fit,'positive_support':pos,'negative_support':neg})
            probability[:,j]=expit(np.exp(fit['log_scale'])*z[:,j]+fit['bias']) if active[j] else 0.
        grid=np.arange(1,100,dtype=float)/100.
        curves=np.asarray([threshold_curve(probability[observed[:,j],j],y[observed[:,j],j],grid) for j in range(k)])
        eligible=active&((y*observed).sum(0)>0)
        mean_curve=curves[eligible].mean(0) if eligible.any() else np.zeros(len(grid))
        global_threshold=float(grid[np.flatnonzero(mean_curve==mean_curve.max())[-1]])
        thresholds=[];rules=[]
        for j in range(k):
            use=observed[:,j];pos=int(y[use,j].sum());neg=int(use.sum())-pos
            if not active[j]:threshold=1.1;rule='untrained_never_positive'
            elif min(pos,neg)<min_threshold_positives:threshold=global_threshold;rule='global_fallback_low_support'
            else:threshold=float(grid[np.flatnonzero(curves[j]==curves[j].max())[-1]]);rule='per_label_calibration_F1'
            thresholds.append(threshold);rules.append(rule)
        result.update(type_global_platt=global_fit,type_label_platt=fits,type_global_threshold=global_threshold,
                      type_thresholds=thresholds,type_threshold_rules=rules,type_calibration_rows=len(y),
                      type_calibration_observed_counts=observed.sum(0).tolist(),
                      type_observation_policy='Per-label direction/symmetry masks; unobserved slots excluded from fitting and thresholds')
    if task in {'joint','severity'}:
        mask=data['severity_mask'].astype(bool);z=data['severity_logits'][mask].astype(float);y=data['y_severity'][mask].astype(int)
        if len(y)==0:raise ValueError('No severity labels in calibration partition')
        def objective(log_temperature):
            logits=z/np.exp(log_temperature)
            return float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(y)),y]))
        fit=minimize_scalar(objective,bounds=(-3.,3.),method='bounded')
        if not fit.success:raise RuntimeError('Severity temperature fitting failed')
        result.update(severity_temperature=float(np.exp(fit.x)),severity_calibration_rows=len(y),
                      severity_calibration_class_counts=np.bincount(y,minlength=3).tolist(),
                      severity_class_order=['Minor','Moderate','Major'])
    return result


def apply_calibration(raw,calibration):
    data={key:value.copy() for key,value in raw.items()};n=len(data['row_index']);k=data['y_type'].shape[1]
    task=calibration['task'];active=np.asarray(calibration['type_train_active'],bool)
    probability=np.full((n,k),np.nan,np.float32);predicted=np.zeros((n,k),np.uint8)
    if task in {'joint','type'}:
        for j,fit in enumerate(calibration['type_label_platt']):
            if active[j]:probability[:,j]=expit(np.exp(fit['log_scale'])*data['type_logits'][:,j]+fit['bias'])
        predicted[:,active]=(probability[:,active]>=np.asarray(calibration['type_thresholds'])[active]).astype(np.uint8)
    sev_probability=np.full((n,3),np.nan,np.float32);sev_prediction=np.full(n,-1,np.int8)
    if task in {'joint','severity'}:
        logits=data['severity_logits'].astype(float)/calibration['severity_temperature']
        sev_probability=np.exp(logits-logsumexp(logits,axis=1)[:,None]).astype(np.float32)
        sev_prediction=sev_probability.argmax(1).astype(np.int8)
    data.update(type_probability=probability,type_prediction=predicted,severity_probability=sev_probability,severity_prediction=sev_prediction)
    return data




def ratio(a,b):return float(a/b) if b else None


def type_metrics(y,probability,prediction,labels,active,observed=None,*,generic_type_ids=()):
    if len(y)==0 or len(labels)==0:
        return {'n_rows':len(y),'n_ontology_labels':len(labels),'status':'no_observed_type_labels',
                'macro_F1_primary':None,'macro_F1_primary_denominator':len(labels),
                'macro_F1_all_ontology':None,'macro_F1_supported':None,'micro_F1':None,
                'n_train_active_labels':int(np.sum(active)),'n_test_supported_labels':0,
                'evaluated_label_slots':0,
                'macro_F1_train_active':None,'macro_F1_train_active_denominator':int(np.sum(active)),
                'macro_F1_train_active_supported':None,'macro_F1_train_active_supported_denominator':0,
                'micro_F1_train_active_supported':None,'train_active_supported_label_ids':[]}
    y=np.asarray(y,dtype=bool);p=np.asarray(prediction,dtype=bool);labels=np.asarray(labels)
    observed=np.ones_like(y,dtype=bool) if observed is None else np.asarray(observed,bool)
    if observed.shape!=y.shape or np.any(y&~observed):raise ValueError('Invalid per-label observation mask')
    if not observed.any():
        report=type_metrics(y[:0],probability[:0],prediction[:0],labels,active,observed[:0])
        report['n_rows']=len(y)
        return report
    p=p&observed;support=(y&observed).sum(0);counts=observed.sum(0)
    tp=np.sum(y&p&observed,0);fp=np.sum(~y&p&observed,0);fn=np.sum(y&~p&observed,0)
    f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros(len(labels),float),where=2*tp+fp+fn>0)
    per=[]
    for j,label in enumerate(labels):
        use=observed[:,j]
        ap=float(average_precision_score(y[use,j],probability[use,j])) if support[j] and active[j] else None
        auc=float(roc_auc_score(y[use,j],probability[use,j])) if 0<support[j]<counts[j] and active[j] else None
        per.append({'label_id':int(label),'train_active':bool(active[j]),'positive_support':int(support[j]),
                    'observed_count':int(counts[j]),'negative_annotation_support':int(counts[j]-support[j]),
                    'TP':int(tp[j]),'FP':int(fp[j]),'FN':int(fn[j]),'precision':ratio(tp[j],tp[j]+fp[j]),
                    'recall':ratio(tp[j],tp[j]+fn[j]),'F1':float(f1[j]),'AP':ap,'AUROC':auc})
    ap_values=[row['AP'] for row in per if row['AP'] is not None]
    report={'n_rows':len(y),'n_ontology_labels':len(labels),'n_train_active_labels':int(np.sum(active)),
            'n_test_supported_labels':int(np.sum(support>0)),
            'test_positive_annotations_in_untrained_labels':int(support[~np.asarray(active,bool)].sum()),
            'macro_F1_all_ontology':float(f1.mean()),'macro_F1_supported':float(f1[support>0].mean()) if np.any(support>0) else None,
            'macro_F1_primary':float(f1.mean()),'macro_F1_primary_denominator':len(labels),
            'macro_F1_primary_definition':'Arithmetic mean of per-label F1 across the frozen eligible ontology; no test-performance filtering',
            'micro_F1':ratio(2*tp.sum(),2*tp.sum()+fp.sum()+fn.sum()),'micro_precision':ratio(tp.sum(),tp.sum()+fp.sum()),
            'micro_recall':ratio(tp.sum(),tp.sum()+fn.sum()),'macro_AP_evaluable':float(np.mean(ap_values)) if ap_values else None,
            'AP_evaluable_label_count':len(ap_values),'subset_accuracy':float(np.mean(np.all((y==p)|~observed,axis=1))),
            'hamming_loss':ratio(np.sum((y!=p)&observed),observed.sum()),'mean_predicted_types':float(p.sum(1).mean()),
            'total_positive_annotated_events':int(support.sum()),'total_predicted_events_on_observed_slots':int(p.sum()),
            'evaluated_label_slots':int(observed.sum()),
            'prediction_count_scope':'Observed per-label slots only; canonical symmetric supervision occurs once per unordered pair',
            'subset_accuracy_scope':'Exact match on observed slots, not a claim about unannotated directions',
            'no_type_retained_rows':int(np.sum(p.sum(1)==0)),'per_label':per,
            'zero_F1_denominator_convention':0,'untrained_labels_predicted_positive':False,
            'negative_semantics':'unrecorded annotation; not confirmed clinical absence'}
    active=np.asarray(active,bool)
    seen_supported=active&(support>0)
    report.update(
        macro_F1_train_active=float(f1[active].mean()) if active.any() else None,
        macro_F1_train_active_denominator=int(active.sum()),
        macro_F1_train_active_supported=float(f1[seen_supported].mean()) if seen_supported.any() else None,
        macro_F1_train_active_supported_denominator=int(seen_supported.sum()),
        micro_F1_train_active_supported=ratio(2*tp[seen_supported].sum(),
            2*tp[seen_supported].sum()+fp[seen_supported].sum()+fn[seen_supported].sum()) if seen_supported.any() else None,
        train_active_supported_label_ids=labels[seen_supported].tolist(),
        untrained_label_ids=labels[~active].tolist(),
        support_subset_policy='Secondary subsets use training-positive labels and observed positive support in this cohort; the full frozen ontology remains the primary denominator.')
    active_observed=observed&np.asarray(active,bool)[None,:]
    if active_observed.any():
        pa=np.clip(np.asarray(probability)[active_observed].astype(float),1e-7,1-1e-7)
        ya=y[active_observed].astype(float)
        report['Brier_annotation_active_labels']=float(np.mean((pa-ya)**2))
        report['NLL_annotation_active_labels']=float(np.mean(-ya*np.log(pa)-(1-ya)*np.log(1-pa)))
    generic=np.isin(labels,list(generic_type_ids))
    if generic.any():
        true_generic=y[:,generic].any(1);predicted_generic=p[:,generic].any(1)
        report['generic_adverse_effects']={'label_ids':labels[generic].tolist(),
            'true_positive_rows':int(true_generic.sum()),'predicted_positive_rows':int(predicted_generic.sum()),
            'true_only_generic_rows':int(np.sum(true_generic&~y[:,~generic].any(1))),
            'predicted_only_generic_rows':int(np.sum(predicted_generic&~p[:,~generic].any(1))),
            'definition':'Exact broad adverse-effect statement metadata, not a fixed numeric ID'}
        keep=~generic
        report['excluding_generic_adverse_effects']=type_metrics(y[:,keep],probability[:,keep],p[:,keep],labels[keep],np.asarray(active)[keep],observed[:,keep])
    return report


def severity_metrics(y,probability):
    if len(y)==0:
        return {'n_rows':0,'status':'no_observed_severity_labels','accuracy':None,'macro_F1':None,
                'mean_absolute_grade_error':None,'two_grade_error_rate':None,'two_grade_error_count':None,
                'quadratic_weighted_kappa':None,'NLL':None,'raw_Major_recall':None,'raw_Minor_recall':None,
                'per_class':[{'class':name,'support':0,'recall':None,'precision':None}
                             for name in ['Minor','Moderate','Major']]}
    y=np.asarray(y,np.int64);probability=np.asarray(probability,float)
    pred=probability.argmax(1);confidence=probability.max(1);correct=pred==y
    bins=np.minimum((confidence*15).astype(int),14);ece=0.
    for b in range(15):
        select=bins==b
        if select.any():ece+=select.mean()*abs(float(correct[select].mean()-confidence[select].mean()))
    truth=np.eye(3)[y];cm=confusion_matrix(y,pred,labels=[0,1,2])
    true_major=int(np.sum(y==2));selective=[]
    for threshold in [.5,.6,.7,.8,.9]:
        accepted=confidence>=threshold;reported_major=accepted&(pred==2)
        tp=int(np.sum(reported_major&(y==2)))
        selective.append({'confidence_threshold':threshold,'coverage':float(accepted.mean()),'accepted_rows':int(accepted.sum()),
                          'Major_precision_among_reported':ratio(tp,int(reported_major.sum())),
                          'Major_recall_over_all_true_Major':ratio(tp,true_major),
                          'abstained_true_Major':int(np.sum((y==2)&~accepted)),
                          'accepted_accuracy':float(correct[accepted].mean()) if accepted.any() else None})
    per=[]
    for c,name in enumerate(['Minor','Moderate','Major']):
        yc=y==c;count=int(yc.sum())
        per.append({'class':name,'support':count,'recall':ratio(cm[c,c],cm[c].sum()),
                    'precision':ratio(cm[c,c],cm[:,c].sum()),
                    'AP':float(average_precision_score(yc,probability[:,c])) if count else None,
                    'AUROC':float(roc_auc_score(yc,probability[:,c])) if 0<count<len(y) else None})
    qwk=cohen_kappa_score(y,pred,labels=[0,1,2],weights='quadratic') if len(np.unique(y))>1 or len(np.unique(pred))>1 else float('nan')
    return {'n_rows':len(y),'accuracy':float(correct.mean()),'macro_F1':float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),
            'mean_absolute_grade_error':float(np.abs(y-pred).mean()),
            'two_grade_error_rate':float(np.mean(np.abs(y-pred)==2)),
            'two_grade_error_count':int(np.sum(np.abs(y-pred)==2)),
            'quadratic_weighted_kappa':float(qwk) if np.isfinite(qwk) else None,
            'balanced_accuracy_supported_classes':float(np.mean([r['recall'] for r in per if r['recall'] is not None])),
            'NLL':float(-np.log(np.clip(probability[np.arange(len(y)),y],1e-12,1)).mean()),
            'Brier_sum_over_classes':float(((probability-truth)**2).sum(1).mean()),'ECE_15_equal_width_bins':ece,
            'confusion_matrix_true_rows_predicted_columns':cm.tolist(),'per_class':per,
            'primary_hard_abstention':False,'raw_Major_recall':ratio(cm[2,2],true_major),
            'raw_Minor_recall':ratio(cm[0,0],int(np.sum(y==0))),
            'secondary_fixed_threshold_sensitivity':selective}


def all_metrics(data,labels,active,task,selection=None,*,generic_type_ids=()):
    select=np.ones(len(data['row_index']),bool) if selection is None else np.asarray(selection,bool)
    output={'cohort_rows':int(select.sum()),'task':task}
    tm=select&data['type_mask'].astype(bool);sm=select&data['severity_mask'].astype(bool)
    if task in {'joint','type'}:
        observed=data.get('type_label_mask',np.broadcast_to(data['type_mask'][:,None],data['y_type'].shape)).astype(bool)
        output['type']=type_metrics(data['y_type'][tm],data['type_probability'][tm],data['type_prediction'][tm],labels,active,observed[tm],generic_type_ids=generic_type_ids)
        if 'pair_a' in data:
            a,b=data['pair_a'][tm],data['pair_b'][tm]
            pairs=np.stack([np.minimum(a,b),np.maximum(a,b)],axis=1)
            output['type']['unique_unordered_pairs_with_type_supervision']=len(np.unique(pairs,axis=0))
    if task in {'joint','severity'}:output['severity']=severity_metrics(data['y_severity'][sm],data['severity_probability'][sm])
    return output




def export_semantic_predictions(directory,data,store,task):
    if task not in {'joint','type'}:return None
    directory=Path(directory);rules=getattr(store,'type_semantics',None) or load_semantics();ids=store.data['mol_ids'];labels=np.asarray(store.labels)
    if not set(map(str,store.labels)).issubset(rules['labels']):raise ValueError('Prediction labels lack bound sentence semantics')
    a,b=data['pair_a'],data['pair_b'];lo,hi=np.minimum(a,b),np.maximum(a,b)
    reverse=ids[a]>ids[b]
    order=np.lexsort((reverse,hi,lo))
    raw_entries=int(data['type_prediction'].sum());duplicates=0;events=0;symmetric=0;pair_count=0
    supported=set();last_pair=None;seen=set();pair_had_event=False
    with gzip.open(directory/'test_semantic_events.csv.gz','wt',encoding='utf-8',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['drug_low','drug_high','type_id','relation_id','directionality','source_drug','affected_drug',
                         'template_drug1','template_drug2','calibrated_probability','source_prediction_row','sentence'])
        for row in order:
            pair=(int(lo[row]),int(hi[row]))
            if pair!=last_pair:
                pair_count+=int(pair_had_event);pair_had_event=False;seen=set();last_pair=pair
            for column in np.flatnonzero(data['type_prediction'][row]):
                label=int(labels[column]);drug1,drug2=str(ids[a[row]]),str(ids[b[row]])
                key=canonical_event_key(label,drug1,drug2,rules=rules)
                if key in seen:duplicates+=1;continue
                seen.add(key);events+=1;pair_had_event=True;supported.add(label)
                rule=rules['labels'][str(label)];role=key[2]
                if rule['symmetric']:
                    symmetric+=1;drug1,drug2=key[0];source=target=''
                else:source,target=role[1:]
                writer.writerow([*key[0],label,key[1],'symmetric' if rule['symmetric'] else 'directed',source,target,
                                 drug1,drug2,float(data['type_probability'][row,column]),int(data['row_index'][row]),
                                 render_sentence(label,drug1,drug2,rules=rules)])
    pair_count+=int(pair_had_event)
    report={'ontology_annotation_ids':len(labels),'prediction_rows':len(data['row_index']),
            'predicted_positive_label_entries_before_semantic_deduplication':raw_entries,
            'predicted_unique_full_statement_events':events,'predicted_unique_symmetric_events':symmetric,
            'predicted_unique_directed_events':events-symmetric,'duplicate_event_entries_removed':duplicates,
            'unique_unordered_pairs_with_retained_predictions':pair_count,
            'distinct_predicted_annotation_ids':len(supported),'predicted_annotation_ids':sorted(supported),
            'type_semantics_schema':rules['schema_version'],'ontology_sha256':rules['ontology_sha256'],
            'source':'Threshold-retained model outputs on the supplied inference cohort, not source database support or clinical truth',
            'deduplication':'Exact semantic event key; symmetric AB/BA once, directional source/target preserved; no fuzzy merging of different full statements',
            'duplicate_probability_policy':'Use canonical orientation first when both are present; symmetric model logits share an enforced AB/BA-invariant construction',
            'composite_templates_split_into_extra_types':False,
            'not_all_possible_directions_necessarily_present':'Evaluation cohorts retain their annotated role rows; future panel inference must explicitly supply both orientations for directional coverage.'}
    if events+duplicates!=raw_entries:raise AssertionError('Prediction event accounting does not reconcile')
    save_json(directory/'test_semantic_event_counts.json',report)
    return report




for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(_name,'2')


def predict(model,store,rows,architecture,device,batch_size,work_duty,task):
    ty=[];se=[];model.eval()
    with torch.inference_mode():
        for batch_number,ix in enumerate(batches(rows,batch_size)):
            from .utils import cooperative_wait
            cooperative_wait(device)
            began=time.monotonic();a,b=model(store.batch(ix,architecture,device))
            ty.append(a.cpu().numpy());se.append(b.cpu().numpy())
            pause_after_work(device,began,work_duty)
            if (batch_number+1)%100==0:print('EVALUATION_BATCH='+str(batch_number+1),flush=True)
    n=len(rows);k=store.n_labels
    type_logits=np.concatenate(ty) if ty else np.empty((0,k),np.float32)
    severity_logits=np.concatenate(se) if se else np.empty((0,3),np.float32)
    if task=='severity':type_logits[:]=np.nan
    if task=='type':severity_logits[:]=np.nan
    y,tm,sev,sm=store.targets(rows)
    return {'row_index':np.asarray(rows,np.int64),'pair_a':store.data['pair_a'][rows],'pair_b':store.data['pair_b'][rows],
            'y_type':y.astype(np.uint8),'type_mask':tm,'y_severity':sev,'severity_mask':sm,
            'type_label_mask':store.label_mask(rows),
            'type_logits':type_logits,'severity_logits':severity_logits}


def evaluation_reports(data,store,split,task,active):
    result={'all':all_metrics(data,store.labels,active,task,generic_type_ids=store.generic_type_ids),'protocol_fixed_strata':{},'actual_model_training_seen_strata':{}}
    for c in [1,2,3]:
        indices=np.load(Path(split)/f'test_c{c}.npy',allow_pickle=False)
        result['protocol_fixed_strata']['C'+str(c)]=all_metrics(data,store.labels,active,task,np.isin(data['row_index'],indices),generic_type_ids=store.generic_type_ids)
    train=task_rows(store,np.load(Path(split)/'train.npy',allow_pickle=False),task)
    seen=np.unique(np.concatenate([store.data['pair_a'][train],store.data['pair_b'][train]]))
    count=np.isin(data['pair_a'],seen).astype(int)+np.isin(data['pair_b'],seen).astype(int)
    for c,nseen in [(1,2),(2,1),(3,0)]:
        result['actual_model_training_seen_strata']['C'+str(c)]=all_metrics(data,store.labels,active,task,count==nseen,generic_type_ids=store.generic_type_ids)
    result['actual_training_molecule_count']=len(seen)
    result['stratum_interpretation']='Fixed protocol cohorts support paired comparisons; single-task training may see fewer molecules. Generalization claims must also inspect actual-model strata.'
    result['unobserved_task_metrics']='Null/NA when a cohort has no observed labels for that task; absence of labels is not zero error.'
    result['ontology_support_policy']='All frozen labels retained in primary type macro-F1; train-active and train-active/cohort-supported subsets are secondary diagnostics.'
    return result


def export_predictions(path,data,store,task):
    ids=store.data['mol_ids'];labels=np.asarray(store.labels)
    with gzip.open(path,'wt',encoding='utf-8',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['row_id','drug_a','drug_b','retained_type_ids','type_head_trained','severity_raw_class',
                         'P_Minor','P_Moderate','P_Major','max_severity_probability','reliability_rule'])
        for i,row in enumerate(data['row_index']):
            values=data['severity_probability'][i]
            sev=int(data['severity_prediction'][i]);name=['Minor','Moderate','Major'][sev] if sev>=0 else 'Not_trained'
            retained=data['type_prediction'][i].astype(bool).copy()
            if ids[data['pair_a'][i]]>ids[data['pair_b'][i]]:
                retained[np.asarray(store.data.get('symmetric_type_mask',np.zeros(len(labels),bool)),bool)]=False
            writer.writerow([int(row),ids[data['pair_a'][i]],ids[data['pair_b'][i]],
                             ';'.join(str(x) for x in labels[retained]),task in {'joint','type'},
                             name,*[float(x) if np.isfinite(x) else '' for x in values],
                             float(values.max()) if np.isfinite(values).all() else '', 'raw_grade_retained_no_hard_abstention'])


def finish_run(args):
    out=new_directory(args.output);began=time.monotonic()
    status={'status':'starting','evaluation_executed':False,'training_executed':False,'started_at_utc':utc_now()}
    save_json(out/'status.json',status);previous=signal.signal(signal.SIGTERM,interrupted)
    try:
        device,hardware=configure_runtime(args.device,args.threads,args.memory_fraction,args.seed,args.work_duty)
        fm=verify_features(args.prepared,args.split,args.features)
        state=read_json(args.run_dir/'status.json')
        if state.get('status')!='completed_training':raise ValueError('Source run is not a completed training run')
        path=args.run_dir/'best.pt'
        if sha256(path)!=state.get('selected_checkpoint_sha256'):raise ValueError('Selected checkpoint changed')
        ckpt=torch.load(path,map_location='cpu',weights_only=True)
        if ckpt.get('source_code_hashes')!=code_hashes():
            raise ValueError('Evaluation requires a checkpoint trained with this frozen source package')
        if ckpt['feature_manifest_sha256']!=sha256(args.features/'manifest.json') or ckpt['split_manifest_sha256']!=sha256(args.split/'manifest.json'):
            raise ValueError('Checkpoint/feature/split identity mismatch')
        store=FeatureStore(args.features/'features.npz');task=ckpt['train_args']['task'];active=ckpt['training_statistics']['type_train_active']
        if not {'type_label_mask_bits','symmetric_type_mask'}.issubset(store.data):
            raise ValueError('Evaluation requires v2 per-label direction/symmetry masks')
        if ckpt['label_ids']!=store.labels:raise ValueError('Label order mismatch')
        model=PairModel(**ckpt['model_config']).to(device);model.load_state_dict(ckpt['model_state'],strict=True)
        architecture=ckpt['model_config']['architecture']
        selected_history=[row for row in ckpt.get('history',[]) if row['epoch_index']==ckpt['epoch']]
        selected_losses={part:{key:selected_history[0][part].get(key) for key in
                              ['type_loss','severity_loss','normalized_nll','selection_loss']}
                         for part in ['train','valid']} if selected_history else None
        runtime={'hardware':hardware,'environment':environment(),'source_code_hashes':code_hashes(),
                 'source_run':str(args.run_dir),'selected_checkpoint_sha256':sha256(path),'feature_manifest_sha256':ckpt['feature_manifest_sha256'],
                 'split_manifest_sha256':ckpt['split_manifest_sha256'],'task':task,'architecture':architecture,
                 'training_seed':int(ckpt['train_args']['seed']),
                 'parameter_count':sum(p.numel() for p in model.parameters()),'selected_epoch':int(ckpt['epoch'])+1,
                 'selected_epoch_losses':selected_losses,
                 'training_metric_note':'Training epoch metrics aggregate online pre-update predictions with training-mode dropout; they are not a fixed-checkpoint training-set evaluation.',
                 'model_config':ckpt['model_config'],
                 'training_hyperparameters':{key:ckpt['train_args'][key] for key in ['epochs','patience','batch_size','lr','weight_decay','dropout','mlp_dropout','type_pos_weight','severity_weight']},
                 'type_train_active':active,'untrained_type_ids':[x for x,a in zip(store.labels,active) if not a],
                 'label_ids':store.labels,'stages':[],'fitted_on_test':False,'new_training_executed':False,
                 'split_scheme':read_json(args.split/'manifest.json').get('scheme',args.split.name)}
        save_json(out/'runtime.json',runtime)
        for partition in ['calibration','valid','test']:
            start=time.monotonic();rows=np.load(args.split/(partition+'.npy'),allow_pickle=False)
            raw=predict(model,store,rows,architecture,device,args.batch_size,args.work_duty,task)
            status.update(status='evaluating',evaluation_executed=True,partition=partition);save_json(out/'status.json',status)
            if partition=='calibration':
                calibration_seed=int(read_json(args.split/'manifest.json')['seed'])
                calibration=fit_calibration(raw,active,task,calibration_seed)
                calibration.update(checkpoint_sha256=sha256(path),split_manifest_sha256=ckpt['split_manifest_sha256'],
                                   calibration_indices_sha256=sha256(args.split/'calibration.npy'),label_ids=store.labels,
                                   sampling_seed=calibration_seed,sampling_seed_shared_across_model_initializations=True)
                save_json(out/'calibration.json',calibration)
            data=apply_calibration(raw,calibration)
            np.savez_compressed(out/(partition+'_predictions.npz'),**data)
            if partition=='test':
                metrics=evaluation_reports(data,store,args.split,task,active)
                export_predictions(out/'test_predictions.csv.gz',data,store,task)
                semantic_counts=export_semantic_predictions(out,data,store,task)
                if semantic_counts is not None:metrics['semantic_prediction_counts']=semantic_counts
            else:metrics={'all':all_metrics(data,store.labels,active,task,generic_type_ids=store.generic_type_ids)}
            metrics.update(partition=partition,calibration_fit_on_this_partition=partition=='calibration',
                           validation_used_for_checkpoint_selection=partition=='valid',not_an_external_clinical_validation=True)
            save_json(out/(partition+'_metrics.json'),metrics)
            runtime['stages'].append({'partition':partition,'rows':len(rows),'seconds':time.monotonic()-start,
                                      'predictions_sha256':sha256(out/(partition+'_predictions.npz'))})
            save_json(out/'runtime.json',runtime)
        runtime.update(total_seconds=time.monotonic()-began,peak_allocated_bytes=torch.cuda.max_memory_allocated(0) if device.type=='cuda' else 0)
        save_json(out/'runtime.json',runtime)
        status.update(status='completed_evaluation',evaluation_executed=True,training_executed=False,finished_at_utc=utc_now(),
                      test_metrics_sha256=sha256(out/'test_metrics.json'),calibration_sha256=sha256(out/'calibration.json'))
        save_json(out/'status.json',status);return runtime
    except BaseException as exc:
        status.update(status='failed',error_type=type(exc).__name__,error=str(exc),finished_at_utc=utc_now())
        save_json(out/'status.json',status);(out/'traceback.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
    finally:signal.signal(signal.SIGTERM,previous)




ENSEMBLE_MANIFEST_SCHEMA = 'deepddix.ensemble_manifest.v2'


def required_ensemble_files(task):

    if task not in {'joint', 'type', 'severity'}:
        raise ValueError('Unsupported ensemble task: ' + str(task))
    names = {'calibration.json', 'test_predictions.csv.gz'}
    for partition in ('calibration', 'valid', 'test'):
        names.update({partition + '_predictions.npz', partition + '_metrics.json'})
    if task in {'joint', 'type'}:
        names.update({'test_semantic_events.csv.gz', 'test_semantic_event_counts.json'})
    return tuple(sorted(names))


def _required_output_path(directory, name):
    path = directory / name
    if (not path.resolve().is_relative_to(directory.resolve())
            or not path.is_file() or path.stat().st_size == 0):
        raise ValueError('Completed ensemble required output missing or empty: ' + name)
    return path


def verify_completed_ensemble(directory, expected_task=None):

    directory = Path(directory)
    manifest = read_json(directory / 'ensemble_manifest.json')
    if (manifest.get('schema_version') != ENSEMBLE_MANIFEST_SCHEMA
            or not isinstance(manifest.get('files'), dict)):
        raise ValueError('Legacy or unsupported ensemble manifest lacks the complete frozen output hashes; '
                         'refuse reuse without original integrity evidence')
    if manifest.get('status') != 'completed_ensemble':
        raise ValueError('Existing ensemble is not marked completed_ensemble')
    task = manifest.get('reference', {}).get('task')
    if expected_task is not None and task != expected_task:
        raise ValueError('Existing ensemble task differs from the declared configuration')
    required = set(required_ensemble_files(task))
    files = manifest['files']
    if set(files) != required:
        raise ValueError('Ensemble frozen output inventory is incomplete or unexpected; missing: '
                         + ', '.join(sorted(required - set(files))) + '; unexpected: '
                         + ', '.join(sorted(set(files) - required)))
    for name in sorted(required):
        path = _required_output_path(directory, name)
        if sha256(path) != files[name]:
            raise ValueError('Completed ensemble required output hash changed: ' + name)
    for field, name in [('test_metrics_sha256', 'test_metrics.json'), ('calibration_sha256', 'calibration.json')]:
        if manifest.get(field) != files[name]:
            raise ValueError('Ensemble manifest output hash fields disagree: ' + name)
    return manifest


def combine(members,partition,task):
    identity=None;total_type=total_severity=sq_type=sq_severity=None;raw=None
    fields=['row_index','pair_a','pair_b','y_type','type_mask','y_severity','severity_mask']
    for folder in members:
        with np.load(folder/(partition+'_predictions.npz'),allow_pickle=False) as d:
            current={key:d[key].copy() for key in fields}
            current['type_label_mask']=d['type_label_mask'].copy() if 'type_label_mask' in d else np.broadcast_to(d['type_mask'][:,None],d['y_type'].shape).copy()
            if identity is None:identity=current;raw=current
            elif any(not np.array_equal(current[key],identity[key]) for key in current):
                raise ValueError('Ensemble row/truth identity mismatch in '+partition)
            if task in {'joint','type'}:
                p=expit(d['type_logits'].astype(np.float64))
                total_type=p.copy() if total_type is None else total_type+p
                sq_type=p*p if sq_type is None else sq_type+p*p
            if task in {'joint','severity'}:
                z=d['severity_logits'].astype(np.float64);p=np.exp(z-logsumexp(z,axis=1)[:,None])
                total_severity=p.copy() if total_severity is None else total_severity+p
                sq_severity=p*p if sq_severity is None else sq_severity+p*p
    n=len(raw['row_index']);k=raw['y_type'].shape[1];m=len(members)
    raw['type_logits']=np.full((n,k),np.nan,np.float32);raw['severity_logits']=np.full((n,3),np.nan,np.float32)
    if total_type is not None:
        mean=total_type/m;raw['type_logits']=logit(np.clip(mean,1e-7,1-1e-7)).astype(np.float32)
        raw['type_between_seed_sd']=np.sqrt(np.maximum(0,sq_type/m-mean*mean)).astype(np.float32)
    if total_severity is not None:
        mean=total_severity/m;raw['severity_logits']=np.log(np.clip(mean,1e-7,1)).astype(np.float32)
        raw['severity_between_seed_sd']=np.sqrt(np.maximum(0,sq_severity/m-mean*mean)).astype(np.float32)
    return raw


def ensemble_run(args):
    if len(args.members)<2:raise ValueError('At least two predeclared seed members required')
    if len(set(p.resolve() for p in args.members))!=len(args.members):raise ValueError('Duplicate ensemble member')
    verify_features(args.prepared,args.split,args.features)
    records=[];reference=None
    for member in args.members:
        state=read_json(member/'status.json');runtime=read_json(member/'runtime.json')
        if state['status']!='completed_evaluation':raise ValueError('Ensemble member not fully evaluated')
        if runtime.get('source_code_hashes')!=code_hashes():
            raise ValueError('Ensemble member evaluation belongs to another frozen source package')
        if state['test_metrics_sha256']!=sha256(member/'test_metrics.json') or state['calibration_sha256']!=sha256(member/'calibration.json'):
            raise ValueError('Member result changed')
        if runtime['split_manifest_sha256']!=sha256(args.split/'manifest.json') or runtime['feature_manifest_sha256']!=sha256(args.features/'manifest.json'):
            raise ValueError('Member source identity mismatch')
        signature={key:runtime[key] for key in ['task','architecture','model_config','training_hyperparameters','label_ids','type_train_active','feature_manifest_sha256','split_manifest_sha256']}
        if reference is None:reference=signature
        elif signature!=reference:raise ValueError('Ensemble requires matching task, architecture, ontology and data')
        for stage in runtime['stages']:
            if stage['predictions_sha256']!=sha256(member/(stage['partition']+'_predictions.npz')):raise ValueError('Member predictions changed')
        records.append({'path':str(member),'checkpoint_sha256':runtime['selected_checkpoint_sha256'],
                        'training_seed':int(runtime['training_seed']),
                        'parameter_count':int(runtime['parameter_count']),
                        'selected_epoch':int(runtime['selected_epoch'])})
    if len({r['checkpoint_sha256'] for r in records})!=len(records):raise ValueError('Duplicate trained checkpoint')
    if len({r['training_seed'] for r in records})!=len(records):raise ValueError('Duplicate training seed')
    store=FeatureStore(args.features/'features.npz')
    if reference['label_ids']!=store.labels:raise ValueError('Ensemble ontology does not match feature cache')
    out=new_directory(args.output);began=time.monotonic()
    task=reference['task'];active=reference['type_train_active']
    for partition in ['calibration','valid','test']:
        raw=combine(args.members,partition,task)
        rows=np.load(args.split/(partition+'.npy'),allow_pickle=False)
        y,tm,sev,sm=store.targets(rows)
        expected={'row_index':rows,'pair_a':store.data['pair_a'][rows],'pair_b':store.data['pair_b'][rows],
                  'y_type':y.astype(np.uint8),'type_mask':tm,'y_severity':sev,'severity_mask':sm,
                  'type_label_mask':store.label_mask(rows)}
        if any(not np.array_equal(raw[key],value) for key,value in expected.items()):
            raise ValueError('Ensemble cohort or truth does not match frozen split/features: '+partition)
        if 'type_between_seed_sd' in raw:
            raw['type_between_seed_sd'][:,~np.asarray(active,bool)]=np.nan
        if partition=='calibration':
            calibration=fit_calibration(raw,active,task,args.seed)
            calibration.update(ensemble_rule='equal arithmetic mean of raw member probabilities, then ensemble calibration',members=records,
                               member_selection='predeclared seeds; no test-performance selection',label_ids=store.labels,
                               sampling_seed=int(args.seed))
            save_json(out/'calibration.json',calibration)
        data=apply_calibration(raw,calibration);np.savez_compressed(out/(partition+'_predictions.npz'),**data)
        metrics=evaluation_reports(data,store,args.split,task,active) if partition=='test' else {'all':all_metrics(data,store.labels,active,task,generic_type_ids=store.generic_type_ids)}
        metrics.update(partition=partition,calibration_fit_on_this_partition=partition=='calibration',
                       validation_used_for_checkpoint_selection=partition=='valid',ensemble_members=len(args.members))
        if partition=='test':
            export_predictions(out/'test_predictions.csv.gz',data,store,task)
            semantic_counts=export_semantic_predictions(out,data,store,task)
            if semantic_counts is not None:metrics['semantic_prediction_counts']=semantic_counts
        save_json(out/(partition+'_metrics.json'),metrics)
    files = {name: sha256(_required_output_path(out, name)) for name in required_ensemble_files(task)}
    save_json(out/'ensemble_manifest.json',{'schema_version':ENSEMBLE_MANIFEST_SCHEMA,
              'status':'completed_ensemble','created_at_utc':utc_now(),'members':records,
              'reference':reference,'total_seconds':time.monotonic()-began,'weights':'uniform',
              'calibration_sampling_seed':int(args.seed),'between_seed_sd_ddof':0,
              'seed_dispersion_is_not_a_confidence_interval':True,'new_neural_training_executed':False,
              'parameter_count_per_member':records[0]['parameter_count'],
              'ensemble_parameter_count':sum(member['parameter_count'] for member in records),
              'type_support_policy':'Full frozen ontology primary; train-active/cohort-supported subsets secondary; untrained labels never predict positive.',
              'test_metrics_sha256':files['test_metrics.json'],'calibration_sha256':files['calibration.json'],
              'files':files})
    return out




def expected_jobs(plan):
    expected = {'id':'mlp_separate_joint_softmax','architecture':'mlp_separate','task':'joint','severity_head':'softmax'}
    if plan.get('configurations') != [expected] or plan.get('deployment_policy') != 'selected_joint' or plan.get('seeds') != [42,43,44]:
        raise ValueError('This release supports the fixed three-seed DeepDDI-X configuration only')
    seeds = plan['seeds']
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError('A fixed ensemble requires at least two distinct declared seeds')
    seen = set()
    for config in plan['configurations']:
        cid = config['id']
        if not re.fullmatch(r'[a-z][a-z0-9_]{1,100}', cid) or cid in seen:
            raise ValueError('Unsafe or duplicate configuration ID')
        seen.add(cid)
        settings = dict(plan.get('defaults', {}))
        settings.update({k: v for k, v in config.items() if k not in {'id', 'role', 'stage'}})
        for seed in seeds:
            yield {'id': cid + '__seed' + str(seed), 'configuration': cid,
                   'seed': seed, 'settings': {**settings, 'seed': seed}}


@contextmanager
def project_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.finalization.lock').open('a+') as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another process owns this finalization directory') from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _fresh_staging(destination):
    stage = destination.with_name(destination.name + '.incomplete')
    if stage.exists():
        stage.rename(stage.with_name(stage.name + '.interrupted.' + str(time.time_ns())))
    stage.parent.mkdir(parents=True, exist_ok=True)
    return stage


def _write_atomic_npz(path, **arrays):
    temporary = path.with_name(path.name + '.writing')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def verify_completed_jobs(root, plan, plan_path):
    root = Path(root)
    prepared, split, features = input_paths(root, plan)
    fm = verify_features(prepared, split, features)
    if split.name != 'pair':
        raise ValueError('This release supports the pair protocol only')
    source_hashes = code_hashes()
    if len(plan.get('seeds',[])) < 2:
        raise ValueError('Finalization requires at least two declared seed members')
    records = []
    for job in expected_jobs(plan):
        folder = root / 'jobs' / job['id']
        state = read_json(folder / 'status.json')
        identity = read_json(folder / 'checkpoint_identity.json')
        if state.get('status') != 'completed_training':
            raise ValueError('Training job is not complete: ' + job['id'])
        if state.get('test_used') or state.get('calibration_used'):
            raise ValueError('Training job accessed a held-out evaluation partition')
        if identity.get('source_code_hashes') != source_hashes:
            raise ValueError('Training source package changed: ' + job['id'])
        if identity.get('split_manifest_sha256') != sha256(split / 'manifest.json'):
            raise ValueError('Training split differs: ' + job['id'])
        if identity.get('feature_manifest_sha256') != sha256(features / 'manifest.json'):
            raise ValueError('Training features differ: ' + job['id'])
        for key, value in job['settings'].items():
            if identity.get('frozen_args', {}).get(key) != value:
                raise ValueError('Training setting differs for ' + job['id'] + ': ' + key)
        checkpoint = folder / 'best.pt'
        checkpoint_hash = sha256(checkpoint)
        if checkpoint_hash != state.get('selected_checkpoint_sha256'):
            raise ValueError('Selected checkpoint changed: ' + job['id'])
        records.append({**job, 'checkpoint_sha256': checkpoint_hash})
    return fm, records, {
        'plan_sha256': sha256(plan_path), 'source_code_hashes': source_hashes,
        'split_manifest_sha256': sha256(split / 'manifest.json'),
        'feature_manifest_sha256': sha256(features / 'manifest.json'),
        'checkpoints': {r['id']: r['checkpoint_sha256'] for r in records}}


def _load_model(root, record, fm, device, plan=None):
    _, split, features = input_paths(root, plan)
    checkpoint = torch.load(root / 'jobs' / record['id'] / 'best.pt', map_location='cpu', weights_only=True)
    if checkpoint['source_code_hashes'] != code_hashes():
        raise ValueError('Selected checkpoint source identity differs')
    if checkpoint['feature_manifest_sha256'] != sha256(features / 'manifest.json') or checkpoint['split_manifest_sha256'] != sha256(split / 'manifest.json'):
        raise ValueError('Selected checkpoint input identity differs')
    if checkpoint['label_ids'] != fm['label_ids']:
        raise ValueError('Checkpoint label order differs')
    if checkpoint['model_config']['architecture'] != record['settings']['architecture']:
        raise ValueError('Checkpoint architecture differs from declared plan')
    if checkpoint['model_config'].get('severity_head', 'softmax') != record['settings'].get('severity_head', 'softmax'):
        raise ValueError('Checkpoint severity head differs from declared plan')
    if checkpoint['train_args']['task'] != record['settings']['task'] or checkpoint['train_args']['seed'] != record['seed']:
        raise ValueError('Checkpoint task or seed differs from declared plan')
    if split.name != 'cold' and record['settings']['task'] in {'type', 'joint'} and not all(checkpoint['training_statistics']['type_train_active']):
        raise ValueError('A retained type was not trained; fixed-scope protocol failed')
    model = PairModel(**checkpoint['model_config']).to(device)
    model.load_state_dict(checkpoint['model_state'], strict=True)
    return model, checkpoint


def raw_selection_metrics(data, task, n_labels, *, active=None, require_coverage=True):

    metrics = {'type_macro_F1': None, 'severity_macro_F1': None,
               'joint_mean_macro_F1': None, 'type_probability_threshold': .5,
               'type_macro_denominator': n_labels}
    if task in {'type', 'joint'}:
        observed = data['type_label_mask'].astype(bool) & data['type_mask'][:, None]
        truth = data['y_type'].astype(bool) & observed
        active = np.ones(n_labels, bool) if active is None else np.asarray(active, bool)
        if active.shape != (n_labels,):
            raise ValueError('Training-active type mask differs from the frozen ontology')
        predicted = (data['type_logits'] >= 0) & observed & active[None, :]
        tp = (truth & predicted).sum(0)
        fp = (~truth & predicted & observed).sum(0)
        fn = (truth & ~predicted).sum(0)
        support = truth.sum(0)
        if require_coverage and (np.any(support == 0) or not active.all()):
            raise ValueError('Validation lacks a retained type positive; coverage contract failed')
        denominator = 2 * tp + fp + fn
        values = np.divide(2 * tp, denominator, out=np.zeros(n_labels, float), where=denominator > 0)
        metrics['type_macro_F1'] = float(values.mean()) if observed.any() else None
        supported = active & (support > 0)
        eligible = observed & active[None, :]
        z = data['type_logits'][eligible].astype(float)
        y = data['y_type'][eligible].astype(float)
        metrics.update(type_train_active_count=int(active.sum()), type_supported_count=int((support > 0).sum()),
                       type_macro_F1_train_active_supported=float(values[supported].mean()) if supported.any() else None,
                       type_macro_F1_train_active_supported_denominator=int(supported.sum()),
                       type_NLL_active_observed_slots=float(np.mean(np.logaddexp(0., z) - y*z)) if len(z) else None)
    if task in {'severity', 'joint'}:
        use = data['severity_mask'].astype(bool)
        truth = data['y_severity'][use]
        predicted = data['severity_logits'][use].argmax(1)
        cm = np.bincount(3 * truth + predicted, minlength=9).reshape(3, 3)
        if require_coverage and np.any(cm.sum(1) == 0):
            raise ValueError('Validation lacks a severity class')
        denominator = cm.sum(1) + cm.sum(0)
        values = np.divide(2 * np.diag(cm), denominator, out=np.zeros(3, float), where=denominator > 0)
        metrics['severity_macro_F1'] = float(values.mean()) if len(truth) else None
        logits = data['severity_logits'][use].astype(float)
        probability = np.exp(logits - logsumexp(logits, axis=1)[:, None])
        auxiliary = severity_metrics(truth, probability)
        for key in ['accuracy', 'mean_absolute_grade_error', 'quadratic_weighted_kappa',
                    'two_grade_error_rate', 'two_grade_error_count', 'raw_Major_recall', 'raw_Minor_recall', 'NLL']:
            metrics['severity_' + key] = auxiliary.get(key)
        metrics['severity_observed_rows'] = len(truth)
    if task == 'joint' and metrics['type_macro_F1'] is not None and metrics['severity_macro_F1'] is not None:
        metrics['joint_mean_macro_F1'] = (metrics['type_macro_F1'] + metrics['severity_macro_F1']) / 2
    return metrics


def freeze_selection(args, plan, fm, records, identity, progress):
    from .deepddix import deployment_route
    root = args.root
    _, split, features = input_paths(root, plan)
    out = root / 'finalization'
    path = out / 'model_selection.json'
    if path.is_file():
        result = read_json(path)
        if result['input_identity'] != identity:
            raise ValueError('Frozen model selection identity changed; do not select again after testing')
        return result

    if any((out / name).exists() for name in ['evaluations', 'ensembles']) or (root / 'final_model_bundle').exists():
        raise ValueError('Evaluation artifacts exist before a frozen model selection snapshot')
    store = FeatureStore(features / 'features.npz')
    rows = np.load(split / 'valid.npy', allow_pickle=False)
    device, _ = configure_runtime(args.device, args.threads, args.memory_fraction, 17, args.work_duty)
    members_by_config = {}
    member_details = {}
    for number, record in enumerate(records):
        progress('validation_prediction', completed=number, total=len(records), current_job=record['id'])
        directory = out / 'validation_members' / record['id']
        directory.mkdir(parents=True, exist_ok=True)
        marker = directory / 'manifest.json'
        prediction = directory / 'valid_predictions.npz'
        expected = {'checkpoint_sha256': record['checkpoint_sha256'],
                    'feature_manifest_sha256': identity['feature_manifest_sha256'],
                    'split_manifest_sha256': identity['split_manifest_sha256'],
                    'source_code_hashes': identity['source_code_hashes']}
        if marker.is_file():
            old = read_json(marker)
            if old['input_identity'] != expected or sha256(prediction) != old['predictions_sha256']:
                raise ValueError('Cached validation prediction changed')
            details = old['model_details']
        else:
            model, checkpoint = _load_model(root, record, fm, device, plan)
            raw = predict(model, store, rows, record['settings']['architecture'], device,
                          args.batch_size, args.work_duty, record['settings']['task'])
            details = {'parameter_count': sum(p.numel() for p in model.parameters()),
                       'type_train_active': checkpoint['training_statistics']['type_train_active'],
                       'selected_epoch': int(checkpoint['epoch']) + 1, 'seed': record['seed']}
            _write_atomic_npz(prediction, **raw)
            save_json(marker, {'input_identity': expected, 'predictions_sha256': sha256(prediction),
                               'partition': 'valid', 'calibration_used': False, 'test_used': False,
                               'model_details': details})
            del model, checkpoint, raw
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        members_by_config.setdefault(record['configuration'], []).append(directory)
        member_details.setdefault(record['configuration'], []).append(details)
    candidates = []
    for config in plan['configurations']:
        raw = combine(members_by_config[config['id']], 'valid', config['task'])
        details = member_details[config['id']]
        active = details[0]['type_train_active']
        if any(x['type_train_active'] != active or x['parameter_count'] != details[0]['parameter_count'] for x in details):
            raise ValueError('Ensemble member support or parameter counts differ within a configuration')
        metrics = raw_selection_metrics(raw, config['task'], len(fm['label_ids']),
                                       active=active, require_coverage=True)
        candidates.append({'configuration_id': config['id'], 'task': config['task'],
                           'architecture': config['architecture'], 'severity_head': config.get('severity_head', 'softmax'),
                           'parameter_count_per_member': details[0]['parameter_count'],
                           'ensemble_parameter_count': sum(x['parameter_count'] for x in details),
                           'selected_epochs': {str(item['seed']): item['selected_epoch'] for item in details},
                           **metrics})
        del raw
    if len(candidates) != 1 or any(candidates[0][k] is None for k in ('type_macro_F1','severity_macro_F1','joint_mean_macro_F1')):
        raise ValueError('Incomplete validation metrics for the fixed DeepDDI-X model')
    selected = dict.fromkeys(('type','severity','joint'), candidates[0]['configuration_id'])
    result = {'schema_version': 'deepddix.frozen_model_selection.v1', 'created_at_utc': utc_now(),
              'input_identity': identity, 'selected': selected, 'candidates': candidates,
              'seeds': plan['seeds'], 'selection_partition': 'valid', 'calibration_used': False,
              'test_used': False, 'ties': 'configuration_id_lexicographic',
              'ensemble_rule': 'equal mean of raw seed probabilities',
              'type_macro_F1_denominator': len(fm['label_ids']),
              'type_classification_threshold': .5,
              'selection_is_frozen_before_calibration_and_test': True}
    if 'deployment_policy' in plan:
        result['deployment_policy'] = plan['deployment_policy']
        result['deployment_selected'] = deployment_route(selected, plan['deployment_policy'])
    save_json(path, result)
    progress('selection_frozen', completed=len(records), total=len(records), selected=selected)
    return result


def _verify_evaluation(directory, record, identity, selection_hash):
    state = read_json(directory / 'status.json')
    runtime = read_json(directory / 'runtime.json')
    marker = read_json(directory / 'finalization_identity.json')
    expected = {'selection_sha256': selection_hash, 'checkpoint_sha256': record['checkpoint_sha256'],
                'feature_manifest_sha256': identity['feature_manifest_sha256'],
                'split_manifest_sha256': identity['split_manifest_sha256']}
    if marker != expected or state.get('status') != 'completed_evaluation':
        raise ValueError('Existing evaluation identity or status differs: ' + record['id'])
    if runtime['selected_checkpoint_sha256'] != record['checkpoint_sha256']:
        raise ValueError('Existing evaluation used another checkpoint')
    for field, name in [('test_metrics_sha256', 'test_metrics.json'), ('calibration_sha256', 'calibration.json')]:
        if sha256(directory / name) != state[field]:
            raise ValueError('Existing evaluation result changed: ' + name)
    for stage in runtime['stages']:
        if sha256(directory / (stage['partition'] + '_predictions.npz')) != stage['predictions_sha256']:
            raise ValueError('Existing evaluation predictions changed')


def _verify_ensemble(directory, config, seeds, checkpoint_hashes, selection_hash):
    manifest = verify_completed_ensemble(directory, expected_task=config['task'])
    if read_json(directory / 'selection_binding.json').get('selection_sha256') != selection_hash:
        raise ValueError('Existing ensemble has another frozen selection')
    expected = [(seed, checkpoint_hashes[config['id'] + '__seed' + str(seed)]) for seed in seeds]
    actual = [(member['training_seed'], member['checkpoint_sha256']) for member in manifest['members']]
    if actual != expected:
        raise ValueError('Existing ensemble members differ')
    return manifest


def evaluate_declared(args, plan, records, identity, selection_hash, progress):
    root = args.root
    prepared, split, features = input_paths(root, plan)
    out = root / 'finalization'
    for number, record in enumerate(records):
        progress('member_evaluation', completed=number, total=len(records), current_job=record['id'])
        target = out / 'evaluations' / record['id']
        if target.exists():
            _verify_evaluation(target, record, identity, selection_hash)
            continue
        stage = _fresh_staging(target)
        finish_run(SimpleNamespace(run_dir=root / 'jobs' / record['id'], prepared=prepared,
                   split=split, features=features, output=stage,
                   device=args.device, threads=args.threads, memory_fraction=args.memory_fraction,
                   work_duty=args.work_duty, batch_size=args.batch_size, seed=17))
        save_json(stage / 'finalization_identity.json', {'selection_sha256': selection_hash,
                  'checkpoint_sha256': record['checkpoint_sha256'],
                  'feature_manifest_sha256': identity['feature_manifest_sha256'],
                  'split_manifest_sha256': identity['split_manifest_sha256']})
        stage.rename(target)
    for number, config in enumerate(plan['configurations']):
        progress('ensemble_evaluation', completed=number, total=len(plan['configurations']),
                 current_configuration=config['id'])
        members = [out / 'evaluations' / (config['id'] + '__seed' + str(seed)) for seed in plan['seeds']]
        target = out / 'ensembles' / config['id']
        if target.exists():
            _verify_ensemble(target, config, plan['seeds'], identity['checkpoints'], selection_hash)
            continue
        stage = _fresh_staging(target)
        ensemble_run(SimpleNamespace(members=members, prepared=prepared, split=split,
                                    features=features, output=stage, seed=int(read_json(split / 'manifest.json')['seed'])))
        save_json(stage / 'selection_binding.json', {'selection_sha256': selection_hash})
        stage.rename(target)


def _metric_row(cid, unit, seed, metrics):
    values = metrics['all']
    ty, se = values.get('type', {}), values.get('severity', {})
    return {'configuration_id': cid, 'unit': unit, 'seed': seed,
            'type_macro_F1': ty.get('macro_F1_primary', ty.get('macro_F1_all_ontology')),
            'type_macro_denominator': ty.get('n_ontology_labels'), 'type_micro_F1': ty.get('micro_F1'),
            'type_train_active_labels': ty.get('n_train_active_labels'),
            'type_macro_F1_train_active_supported': ty.get('macro_F1_train_active_supported'),
            'type_train_active_supported_denominator': ty.get('macro_F1_train_active_supported_denominator'),
            'type_macro_AP': ty.get('macro_AP_evaluable'), 'type_NLL': ty.get('NLL_annotation_active_labels'),
            'type_Brier': ty.get('Brier_annotation_active_labels'),
            'severity_macro_F1': se.get('macro_F1'), 'severity_accuracy': se.get('accuracy'),
            'severity_Major_recall': se.get('raw_Major_recall'), 'severity_NLL': se.get('NLL'),
            'severity_Minor_recall': se.get('raw_Minor_recall'),
            'severity_Brier': se.get('Brier_sum_over_classes'), 'severity_ECE': se.get('ECE_15_equal_width_bins'),
            'severity_mean_absolute_grade_error': se.get('mean_absolute_grade_error'),
            'severity_two_grade_error_rate': se.get('two_grade_error_rate'),
            'severity_two_grade_error_count': se.get('two_grade_error_count'),
            'cohort_rows': values.get('cohort_rows'), 'type_observed_rows': ty.get('n_rows'),
            'severity_observed_rows': se.get('n_rows'),
            'severity_quadratic_weighted_kappa': se.get('quadratic_weighted_kappa')}


def summarize(root, plan, selection):
    from .deepddix import deployment_route
    out = root / 'finalization'
    rows = []
    strata_rows = []
    for config in plan['configurations']:
        cid = config['id']
        for unit, seed in [('seed', seed) for seed in plan['seeds']] + [('ensemble', '')]:
            directory = out / 'evaluations' / (cid + '__seed' + str(seed)) if unit == 'seed' else out / 'ensembles' / cid
            metrics = read_json(directory / 'test_metrics.json')
            metadata = read_json(directory / ('runtime.json' if unit == 'seed' else 'ensemble_manifest.json'))
            row = _metric_row(cid, unit, seed, metrics)
            losses = metadata.get('selected_epoch_losses') or {}
            row.update(severity_head=config.get('severity_head', 'softmax'),
                       parameter_count_per_member=metadata.get('parameter_count') if unit == 'seed' else metadata.get('parameter_count_per_member'),
                       ensemble_parameter_count=metadata.get('parameter_count') if unit == 'seed' else metadata.get('ensemble_parameter_count'),
                       selected_epoch=metadata.get('selected_epoch') if unit == 'seed' else None,
                       selected_epoch_online_train_type_loss=losses.get('train', {}).get('type_loss'),
                       selected_epoch_online_train_severity_loss=losses.get('train', {}).get('severity_loss'),
                       selected_epoch_valid_type_loss=losses.get('valid', {}).get('type_loss'),
                       selected_epoch_valid_severity_loss=losses.get('valid', {}).get('severity_loss'))
            rows.append(row)
            for scope in ['protocol_fixed_strata', 'actual_model_training_seen_strata']:
                for stratum, values in metrics.get(scope, {}).items():
                    strata_rows.append({'stratum_scope': scope, 'stratum': stratum,
                                        **_metric_row(cid, unit, seed, {'all': values})})
    with (out / 'model_comparison.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dispersion = {}
    for config in plan['configurations']:
        subset = [row for row in rows if row['configuration_id'] == config['id'] and row['unit'] == 'seed']
        dispersion[config['id']] = {}
        for key in list(rows[0])[3:]:
            values = [row[key] for row in subset if isinstance(row[key], (int, float)) and not isinstance(row[key], bool)]
            if values:
                dispersion[config['id']][key] = {'mean': float(np.mean(values)),
                    'sample_standard_deviation': float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    'n_seeds': len(values)}
    if strata_rows:
        with (out / 'cohort_comparison.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(strata_rows[0]))
            writer.writeheader()
            writer.writerows(strata_rows)
    result = {'selected_by_validation': selection['selected'], 'rows': rows, 'seed_dispersion': dispersion,
              'stratum_rows': strata_rows, 'raw_validation_candidates': selection['candidates'],
              'training_loss_note': 'Selected-epoch train losses are online training-mode aggregates; ensemble train loss is undefined and left null.',
              'parameter_count_used_for_selection': False,
              'selection_sha256': sha256(out / 'model_selection.json'), 'test_performance_used_for_selection': False,
              'type_macro_denominator': selection['type_macro_F1_denominator'],
              'seed_standard_deviation_is_not_a_confidence_interval': True,
              'severity_predictions_cover_all_eligible_pairs_without_abstention': True}
    if 'deployment_policy' in plan:
        result.update(deployment_policy=plan['deployment_policy'],
                      deployment_selected=deployment_route(selection['selected'], plan['deployment_policy']))
    save_json(out / 'model_comparison.json', result)
    return result


def export_bundle(root, plan, fm, selection):
    from .deepddix import FINGERPRINT, deployment_route, verify_bundle
    out = root / 'finalization'
    prepared, split, features = input_paths(root, plan)
    target = root / 'final_model_bundle'
    selection_hash = sha256(out / 'model_selection.json')
    policy = plan.get('deployment_policy', 'per_task')
    route = deployment_route(selection['selected'], policy)
    if any(cid is None for cid in route.values()):
        raise ValueError('A combined deployment bundle needs declared type and severity models')
    if 'deployment_policy' in plan and (
        selection.get('deployment_policy') != policy or selection.get('deployment_selected') != route
    ):
        raise ValueError('Deployment route differs from the frozen validation selection')


    for config in plan['configurations']:
        _verify_ensemble(out / 'ensembles' / config['id'], config, plan['seeds'],
                         selection['input_identity']['checkpoints'], selection_hash)
    if target.exists():
        manifest = verify_bundle(target)
        if manifest['selection_sha256'] != selection_hash:
            raise ValueError('Existing bundle belongs to another selection')
        if manifest.get('deployment_policy', 'per_task') != policy:
            raise ValueError('Existing bundle uses a different deployment policy')
        return target
    stage = _fresh_staging(target)
    stage.mkdir()
    (stage / 'weights').mkdir()
    (stage / 'calibrators').mkdir()
    selected_configs = sorted(set(route.values()))
    models = {}
    for cid in selected_configs:
        members = []
        for seed in plan['seeds']:
            job_id = cid + '__seed' + str(seed)
            source = root / 'jobs' / job_id / 'best.pt'
            checkpoint = torch.load(source, map_location='cpu', weights_only=True)
            filename = 'weights/' + job_id + '.pt'
            source_hash = sha256(source)
            torch.save({'model_config': checkpoint['model_config'], 'model_state': checkpoint['model_state'],
                        'label_ids': checkpoint['label_ids'], 'task': checkpoint['train_args']['task'],
                        'seed': seed, 'source_checkpoint_sha256': source_hash}, stage / filename)
            members.append({'seed': seed, 'file': filename, 'source_checkpoint_sha256': source_hash})
        calibration_file = 'calibrators/' + cid + '.json'
        ensemble = out / 'ensembles' / cid
        if (read_json(ensemble / 'selection_binding.json')['selection_sha256'] != selection_hash
                or read_json(ensemble / 'ensemble_manifest.json')['calibration_sha256'] != sha256(ensemble / 'calibration.json')):
            raise ValueError('Ensemble calibration does not match the frozen selection: ' + cid)
        shutil.copy2(ensemble / 'calibration.json', stage / calibration_file)
        models[cid] = {'members': members, 'calibration_file': calibration_file}
    for name in ['label_ontology.tsv', 'type_semantics.json']:
        shutil.copy2(prepared / name, stage / name)
    with np.load(features / 'pca_fit.npz', allow_pickle=False) as pca, np.load(features / 'features.npz', allow_pickle=False) as feature:
        if 'reference_morgan_bits_packed' in pca:
            reference_bits = pca['reference_morgan_bits_packed']
        else:
            reference_bits = feature['morgan_bits_packed'][pca['reference_molecule_indices']]
        np.savez_compressed(stage / 'molecular_transform.npz',
                            reference_morgan_bits_packed=reference_bits,
                            components=pca['components'], mean=pca['mean'],
                            label_ids=feature['label_ids'], symmetric_type_mask=feature['symmetric_type_mask'])
    approved_reference = fm.get('approved_reference_protocol')
    if approved_reference is not None:
        for name in [REFERENCE_FILE, AUDIT_FILE]:
            shutil.copy2(features / name, stage / name)
    shutil.copy2(out / 'model_selection.json', stage / 'model_selection.json')
    manifest = {'schema_version': 'deepddix.private_inference_bundle.v1', 'created_at_utc': utc_now(),
                'selection_sha256': selection_hash, 'selected': selection['selected'], 'models': models,
                'label_ids': fm['label_ids'], 'pca_dim': fm['pca_dim'], 'pca_reference_count': fm['pca_reference_count'],
                'atom_dim': fm['atom_dim'],
                'bond_dim': fm['bond_dim'], 'models_selected_on': 'valid',
                'source_feature_manifest_sha256': sha256(features / 'manifest.json'),
                'source_split_manifest_sha256': sha256(split / 'manifest.json'),
                'split_subdir': split.name,
                'model_source_sha256': sha256(Path(__file__).with_name('models.py')),
                'feature_environment': fm.get('environment'), 'export_environment': environment(),
                'source_code_hashes': code_hashes(), 'severity_class_order': ['Minor', 'Moderate', 'Major'],
                'structure_policy': 'RDKit canonical isomeric SMILES; no salt stripping, neutralization, tautomer merging, or stereo removal',
                'fingerprint': FINGERPRINT,
                'calibration_rule': 'equal mean of raw member probabilities followed by the fitted ensemble calibrator',
                'severity_abstention': False, 'both_input_drugs_require_valid_smiles': True,
                'distribution_status': 'Private research inference bundle; publication or redistribution authorization is not asserted',
                'files': {p.relative_to(stage).as_posix(): sha256(p) for p in sorted(stage.rglob('*')) if p.is_file()}}
    if 'deployment_policy' in plan:
        manifest.update(deployment_policy=policy, deployment_selected=route)
    if approved_reference is not None:
        manifest['approved_reference_protocol'] = approved_reference
    save_json(stage / 'manifest.json', manifest)
    verify_bundle(stage)
    stage.rename(target)
    return target


def finalize(args):
    from .deepddix import deployment_route
    args.root = args.root.expanduser().resolve()
    args.plan = args.plan.expanduser().resolve()
    out = args.root / 'finalization'
    began = time.monotonic()
    with project_lock(out):
        def progress(stage, **fields):
            record = {'status': 'running', 'stage': stage, 'updated_at_utc': utc_now(),
                      'attempt_elapsed_seconds': time.monotonic() - began,
                      'scope': 'Postprocessing only; completed stages are reused; no neural retraining', **fields}
            save_json(out / 'progress.json', record)
            print('FINALIZATION_STAGE=' + stage + ' ' + json.dumps(fields), flush=True)
        try:
            progress('verify_completed_training')
            plan = read_json(args.plan)
            if read_json(args.root / 'experiment_plan.json') != plan:
                raise ValueError('Requested plan differs from frozen training plan')
            fm, records, identity = verify_completed_jobs(args.root, plan, args.plan)
            if args.stage == 'bundle' and not (out / 'model_selection.json').is_file():
                raise ValueError('Bundle export requires an existing frozen model selection')
            selection = freeze_selection(args, plan, fm, records, identity, progress)
            if args.stage == 'select':
                progress('selection_complete', status='complete', selected=selection['selected'])
                return selection
            if args.stage == 'all':
                evaluate_declared(args, plan, records, identity, sha256(out / 'model_selection.json'), progress)
                progress('summarizing_test_results')
                summarize(args.root, plan, selection)
            progress('exporting_private_inference_bundle')
            bundle = export_bundle(args.root, plan, fm, selection)
            route = deployment_route(selection['selected'], plan.get('deployment_policy', 'per_task'))
            progress('complete', status='complete', selected=selection['selected'], deployment_selected=route, bundle=str(bundle))
            return {'selected': selection['selected'], 'deployment_selected': route, 'bundle': str(bundle)}
        except BaseException as exc:
            progress('interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                     error_type=type(exc).__name__, error=str(exc))
            raise
