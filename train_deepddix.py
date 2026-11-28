from __future__ import annotations
import argparse
import os
from pathlib import Path
from types import SimpleNamespace
import shutil


def configurations():
    return [{'id':'mlp_separate_joint_softmax','architecture':'mlp_separate','task':'joint','severity_head':'softmax'}]


def main(argv=None):
    p=argparse.ArgumentParser(description='Train and evaluate locally generated DeepDDI-X model inputs.')
    p.add_argument('--root',type=Path,default=Path('runs/main'))
    p.add_argument('--prepared-run',type=Path,help='Reuse the locally generated prepared data in a separate run')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--gpu',help='CUDA GPU index in the existing visibility mask')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--epochs',type=int,default=60,help='Use 60 for the paper protocol; shorter runs are software tests only')
    p.add_argument('--memory-fraction',type=float,default=.30)
    p.add_argument('--work-duty',type=float,default=.70)
    a=p.parse_args(argv)
    if a.device=='cuda':
        if a.gpu is None: p.error('Choose a GPU with --gpu')
        allowed=os.environ.get('CUDA_VISIBLE_DEVICES')
        if allowed is not None:
            items=allowed.split(',')
            if a.gpu.isdigit() and int(a.gpu)<len(items): a.gpu=items[int(a.gpu)]
            elif a.gpu not in items: p.error('GPU is outside the existing visibility mask')
        os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
    elif a.gpu is not None:p.error('--gpu requires --device cuda')
    from deepddix import training, evaluation
    from deepddix.utils import read_json, save_json, verify_features
    root=a.root.resolve()
    if a.prepared_run is not None:
        src=a.prepared_run.resolve()
        if src==root or root.is_relative_to(src) or src.is_relative_to(root):p.error('Use a separate run directory')
        verify_features(src/'prepared',src/'splits/pair',src/'features/pair')
        if not root.exists():
            root.mkdir(parents=True,mode=0o700)
            for part in ('prepared','splits','features'):shutil.copytree(src/part,root/part)
    fm=verify_features(root/'prepared',root/'splits/pair',root/'features/pair')
    plan={'schema_version':'deepddix.local_plan.v1','seeds':[42,43,44],
          'data_protocol':{'split_subdir':'pair','minimum_distinct_positive_pair_groups_per_type':10},
          'defaults':{'epochs':a.epochs,'patience':8,'batch_size':256,'hidden':128,'depth':3,'lr':.001,
                      'weight_decay':.0001,'dropout':.1,'type_pos_weight':'sqrt','severity_weight':1.,
                      'mlp_width':1024,'mlp_layers':4,'mlp_dropout':.3,'dense_encoder_width':256,
                      'dense_encoder_dim':128,'checkpoint_rule':'macro_f1'},
          'configurations':configurations(),'deployment_policy':'selected_joint',
          'scope':'Fixed main-model reproduction',
          'paper_training_budget':a.epochs==60}
    plan_path=root/'experiment_plan.json'
    if plan_path.exists() and read_json(plan_path)!=plan:raise ValueError('Run already uses a different plan')
    if not plan_path.exists():save_json(plan_path,plan)
    for job in evaluation.expected_jobs(plan):
        dest=root/'jobs'/job['id']; settings=job['settings']
        state=dest/'status.json'
        if state.is_file() and read_json(state)['status']=='completed_training':continue
        options=['--prepared',str(root/'prepared'),'--split',str(root/'splits/pair'),'--features',str(root/'features/pair'),
                 '--output',str(dest),'--device',a.device,'--threads',str(a.threads),'--memory-fraction',str(a.memory_fraction),'--work-duty',str(a.work_duty)]
        for key,value in settings.items(): options.extend(['--'+key.replace('_','-'),str(value)])
        if (dest/'last.pt').is_file():options.append('--resume-in-place')
        print('TRAINING='+job['id'],flush=True)
        training.run(training.parser().parse_args(options))
    result=evaluation.finalize(SimpleNamespace(root=root,plan=plan_path,stage='all',device=a.device,threads=a.threads,
                          memory_fraction=a.memory_fraction,work_duty=a.work_duty,batch_size=256))
    print('MODEL_BUNDLE='+str(result['bundle']),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
