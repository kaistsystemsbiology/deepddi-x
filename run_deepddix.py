import argparse
import csv
import json
from pathlib import Path


def main(argv=None):
    p=argparse.ArgumentParser(description='Predict interaction types and severity with a locally trained DeepDDI-X.')
    p.add_argument('-i','--input',type=Path,default=Path('ddi_input.txt'))
    p.add_argument('-o','--output',type=Path,default=Path('output'))
    p.add_argument('--bundle',type=Path,default=Path('runs/main/final_model_bundle'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--gpu')
    p.add_argument('--threads',type=int,default=2)
    a=p.parse_args(argv)
    from deepddix.deepddix import predict_smiles, configure_inference_gpu
    if a.device=='cuda':configure_inference_gpu(a.gpu,.3)
    elif a.gpu is not None:p.error('--gpu requires --device cuda')
    if a.output.exists():raise FileExistsError('Use a new output directory')
    with a.input.open(encoding='utf-8-sig',newline='') as f:
        first=f.readline();f.seek(0)
        reader=csv.DictReader(f,delimiter='\t' if '\t' in first else ',')
        if not {'smiles_a','smiles_b'}.issubset(reader.fieldnames or []):p.error('Input requires smiles_a and smiles_b')
        pairs=list(reader)
    if not pairs:p.error('Input contains no pairs')
    result=predict_smiles(a.bundle,pairs,device=a.device,threads=a.threads)
    a.output.mkdir(parents=True,mode=0o700)
    (a.output/'predictions.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (a.output/'interaction_types.tsv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['pair','type_id','probability','source_drug','affected_drug','sentence'])
        for row in result:
            for event in row['type_events']:
                w.writerow([row['input_index'],*[event[k] for k in ('type_id','probability','source_drug','affected_drug','sentence')]])
    with (a.output/'severity.tsv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['pair','severity','Minor','Moderate','Major'])
        for row in result:w.writerow([row['input_index'],row['severity'],*[row['severity_probabilities'][k] for k in ('Minor','Moderate','Major')]])
    print('PREDICTIONS_SAVED='+str(a.output),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
