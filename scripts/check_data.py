"""Check release data files; optionally run the native loader and a random-weight forward."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()

def main():
    manifest=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf8'))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',nargs='+',choices=manifest['datasets'],default=manifest['datasets'])
    parser.add_argument('--forward',action='store_true')
    args=parser.parse_args()
    for asset in manifest['assets']:
        if asset['dataset'] not in set(args.dataset)|{'shared'}:
            continue
        for entry in asset['files']:
            path=ROOT/entry['path']
            if not path.is_file() or sha256(path)!=entry['sha256']:
                raise ValueError('Missing or changed data file: '+entry['path'])
        print(asset['dataset']+': checksums OK',flush=True)
    if args.forward:
        import subprocess
        for ds in args.dataset:
            subprocess.run([sys.executable,__file__,'--internal-forward',ds],check=True)

def forward(ds):
    os.chdir(ROOT)
    import torch
    from utils import load_config
    from dataloader import load_dataset,collate_curves
    from config import get_architecture
    from model import build_model
    torch.set_num_threads(2)
    cfg=load_config('configs/soar.yaml')
    bundle=load_dataset(cfg,ds)
    batch=collate_curves(bundle.records[:2])
    model=build_model(get_architecture(ds),batch,abm_config=cfg['model']['drug_topology']['abm']).eval()
    with torch.inference_mode():
        prediction=model(batch)
    assert prediction.shape==batch.response.shape and torch.isfinite(prediction[batch.mask]).all()
    print(json.dumps({'dataset':ds,'curves':len(bundle.records),'prediction_shape':list(prediction.shape),'finite':True,'weights':'random initialization; no performance evaluation'}),flush=True)

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--internal-forward':
        forward(sys.argv[2])
    else:
        main()
