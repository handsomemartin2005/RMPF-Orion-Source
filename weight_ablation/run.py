"""Prepare, smoke-test, and run five position-weight variants with Aurora.

Every condition starts from the same seed, uses the same examples and modalities,
and changes only the weights multiplying per-sample training losses.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from core import VARIANTS, position_weights, fit_window_trend, soft_weights

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DATA = ROOT/'teamB/outputs/run_teamB_jiaozuo_20260228_184032/processed'
DATA = Path(os.environ.get('RMPF_PROCESSED_DIR') or DEFAULT_DATA)
CLOUD_DIR = Path(os.environ.get('AURORA_CLOUD_IMG_DIR') or ROOT/'dataset/cloud_img')
TARGETS = ('y_agri','y_resident','y_proxy_industry')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['AURORA_FLOW_LOSS_WEIGHT']='0'
os.environ['AURORA_DISABLE_EMBED_EXPORT']='1'
sys.path.insert(0,str(ROOT/'teamC_aurora'))


def dump(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
    tmp.replace(path)


def prepare(out,K=30,H=7):
    out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_parquet(DATA/'y_wide.parquet').sort_values('date')
    raw['date']=pd.to_datetime(raw['date'])
    # Common observed calendar for all three sectors, without filled targets.
    raw=raw.loc[raw.date >= '2023-07-01'].reset_index(drop=True)
    if raw.date.duplicated().any() or not raw.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Expected unique, continuous daily calendar')
    y=raw[list(TARGETS)].to_numpy(float)
    n=len(raw); train_end=int(.70*n); val_end=int(.85*n)
    mean=np.nanmean(y[:train_end],axis=0); scale=np.nanstd(y[:train_end],axis=0)
    scale=np.where(scale>1e-8,scale,1.)
    z=(y-mean)/scale
    origins=[]; splits=[]; residuals=[]
    for t in range(K,n-H+1):
        if not np.isfinite(z[t-K:t+H]).all():
            continue
        split = 'train' if t+H<=train_end else 'validation' if t>=train_end and t+H<=val_end else 'test' if t>=val_end else None
        if split is None:
            continue  # no target horizon crosses a partition boundary
        residuals.append(np.stack([np.abs(z[t-K:t,j]-fit_window_trend(z[t-K:t,j])) for j in range(3)]))
        origins.append(t); splits.append(split)
    residuals=np.stack(residuals)
    train=np.array(splits)=='train'
    weights={}; thresholds={}
    for variant in VARIANTS:
        score=(residuals*position_weights(variant,K)[None,None,:]).sum(axis=(1,2))
        w,tau=soft_weights(score,train)
        if variant=='none': w=np.ones_like(w)
        weights[variant]=w; thresholds[variant]=tau
        pd.DataFrame({'origin':raw.date.iloc[origins].to_numpy(),'split':splits,
                      'score':score,'weight':w}).to_csv(out/f'weights_{variant}.csv',index=False)
    np.savez_compressed(out/'prepared.npz',values=z.astype('float32'),raw=y,origins=origins,
                        splits=splits,mean=mean,scale=scale,dates=raw.date.dt.strftime('%Y-%m-%d').to_numpy(dtype=str),
                        **{'w_'+k:v.astype('float32') for k,v in weights.items()})
    weather=pd.read_parquet(DATA/'weather_daily.parquet')
    if 'date' in weather:
        weather['date']=pd.to_datetime(weather.date); weather=weather.set_index('date')
    cols=[c for c in weather.select_dtypes(include=np.number).columns][:8]
    image_paths={}
    for p in sorted(CLOUD_DIR.rglob('*')):
        if p.suffix.lower() not in ('.jpg','.jpeg','.png'): continue
        m=re.search(r'(20\d{6})',p.name)
        if m: image_paths[m[1]]=str(p)
    # Historical weather and cloud only; never use forecast-day observations.
    texts={}; imgs=[]; weather_count=0
    for t in origins:
        date=raw.date.iloc[t-1]; key=date.strftime('%Y%m%d')
        parts=[]
        if date in weather.index:
            row=weather.loc[date]
            if isinstance(row,pd.DataFrame): raise ValueError('Duplicate weather dates')
            parts=[f'{c}={float(row[c]):.3f}' for c in cols if pd.notna(row[c])]
        weather_count+=bool(parts)
        for target in TARGETS:
            texts.setdefault(target,[]).append(f'region=Jiaozuo; history_end={key}; target={target}; weather: '+', '.join(parts))
        imgs.append(image_paths.get(key,''))
    dump(out/'context.json',{'texts':texts,'images':imgs})
    protocol={'source':str(DATA),'source_sha256':hashlib.sha256((DATA/'y_wide.parquet').read_bytes()).hexdigest(),
      'K':K,'H':H,'targets':TARGETS,'variants':VARIANTS,'common_calendar_start':str(raw.date.iloc[0].date()),
      'calendar_end':str(raw.date.iloc[-1].date()),'train_end':str(raw.date.iloc[train_end-1].date()),
      'validation_end':str(raw.date.iloc[val_end-1].date()),'counts':pd.Series(splits).value_counts().to_dict(),
      'thresholds':thresholds,'quantile':.9,'trend':'source-equivalent L1 derivative penalty, fitted independently on each historical window',
      'score_channels':'sum of three standardized sector residual scores',
      'normalization':'training calendar only; no interpolation; finite common windows only',
      'loss':'mean(weight*(per_sample_reconstruction_MSE+per_sample_forecast_MSE)); flow disabled in ALL arms',
      'inference':'trained deterministic linear head; no flow sampling',
      'context':'last historical day only; no robust_weight in text; same context across arms',
      'weather_windows':int(weather_count),'image_windows':int(sum(bool(p) for p in imgs)),
      'selection':'lowest unweighted validation MAE; test only after checkpoint selection',
      'metric':'original units; primary first-step MAE; RMSE/MAPE and pooled horizon secondary',
      'initialization':'original local Aurora config from scratch; frozen BERT/ViT initialized as source does; no pretrained-weight claim',
      'notes':'Fresh causal controlled experiment, not a reproduction of historic whole-series-fit metrics.'}
    dump(out/'protocol.json',protocol)
    print(json.dumps(protocol,ensure_ascii=False),flush=True)


class Windows(Dataset):
    def __init__(self,folder,target,variant,split):
        from aurora.ts_generation_mixin import TSGenerationMixin
        self.data=np.load(folder/'prepared.npz',allow_pickle=False)
        self.protocol=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
        ctx=json.loads((folder/'context.json').read_text(encoding='utf-8'))
        self.rows=np.flatnonzero(self.data['splits']==split)
        self.target=TARGETS.index(target); self.variant=variant
        self.images=ctx['images']
        self.tokens=TSGenerationMixin.tokenizer(ctx['texts'][target],padding='max_length',truncation=True,max_length=125,return_tensors='pt')
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        j=int(self.rows[i]); t=int(self.data['origins'][j]); k=self.protocol['K']; h=self.protocol['H']
        image_path=self.images[j]
        if image_path:
            with Image.open(image_path) as im: img=im.convert('RGB')
        else: img=Image.new('RGB',(224,224),'white')
        return {'input_ids':torch.from_numpy(self.data['values'][t-k:t,self.target].copy()),
          'labels':torch.from_numpy(self.data['values'][t:t+h,self.target].copy()),
          'robust_weight':torch.tensor(float(self.data['w_'+self.variant][j])),
          'vision_ids':img,'text_input_ids':self.tokens['input_ids'][j],
          'text_attention_mask':self.tokens['attention_mask'][j],
          'text_token_type_ids':self.tokens['token_type_ids'][j]}


def metrics(y,p):
    error=p-y; nz=np.abs(y)>1e-8
    return {'mae':float(np.abs(error).mean()),'rmse':float(np.sqrt((error**2).mean())),
            'mape':float(100*np.mean(np.abs(error[nz]/y[nz]))) if nz.any() else None,
            'mape_valid_count':int(nz.sum()),'count':int(y.size)}


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def move(batch,device):
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}


def evaluate(model,loader,device):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for batch in loader:
            batch=move(batch,device); labels=batch.pop('labels'); batch.pop('robust_weight')
            pred=model(**batch,max_output_length=labels.shape[1],prediction_head='linear').logits[:,0]
            ys.append(labels.cpu().numpy()); ps.append(pred.float().cpu().numpy())
    return np.concatenate(ys),np.concatenate(ps)


def train_job(args,target,variant,seed):
    from aurora.configuration_aurora import AuroraConfig
    from aurora.modeling_aurora import AuroraForPrediction
    from trainer.hf_trainer import aurora_multimodal_collator
    job=args.output/f'{target}__{variant}__seed{seed}'
    job.mkdir(parents=True,exist_ok=True)
    if (job/'result.json').exists():
        existing=json.loads((job/'result.json').read_text())
        if existing['epochs_budget']!=args.epochs or existing['max_batches']!=args.max_batches:
            raise ValueError('Existing results use a different budget; choose a new output folder')
        return
    seed_all(seed)
    device=torch.device(args.device)
    train=Windows(args.prepared,target,variant,'train')
    val=Windows(args.prepared,target,variant,'validation')
    test=Windows(args.prepared,target,variant,'test')
    loader=lambda d,shuffle: DataLoader(d,batch_size=args.batch_size,shuffle=shuffle,
        drop_last=shuffle,collate_fn=aurora_multimodal_collator,num_workers=0,
        generator=torch.Generator().manual_seed(seed))
    train_loader=loader(train,True); val_loader=loader(val,False); test_loader=loader(test,False)
    cfg=AuroraConfig.from_json_file(str(ROOT/'teamC_aurora/aurora/config.json'))
    model=AuroraForPrediction(cfg)
    initial_hash=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        initial_hash.update(name.encode())
        initial_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    initial_digest=initial_hash.hexdigest()
    initial_path=args.output/f'initial_seed{seed}.json'
    if initial_path.exists():
        if json.loads(initial_path.read_text())['sha256']!=initial_digest:
            raise RuntimeError('Initial model parameters differ between paired conditions')
    else:
        dump(initial_path,{'seed':seed,'sha256':initial_digest})
    model=model.to(device)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr,weight_decay=.01,betas=(.9,.95))
    best=float('inf'); history=[]; start=time.time()
    dump(job/'status.json',{'status':'running','target':target,'variant':variant,'seed':seed,'pid':os.getpid()})
    try:
        for epoch in range(args.epochs):
            model.train(); total=0.; steps=0
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                batch=move(batch,device)
                loss=model(**batch).loss
                if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
                loss.backward()
                grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError('Non-finite gradient norm; result cannot be used')
                optimizer.step(); total+=float(loss.detach()); steps+=1
                if args.max_batches and steps>=args.max_batches: break
            y,p=evaluate(model,val_loader,device)
            metric=metrics(y[:,0]*val.data['scale'][val.target]+val.data['mean'][val.target],
                           p[:,0]*val.data['scale'][val.target]+val.data['mean'][val.target])
            if metric['mae']<best:
                best=metric['mae']; best_epoch=epoch+1
                # Frozen encoders are seed-determined; save trainable weights and all buffers.
                keys={k for k,v in model.named_parameters() if v.requires_grad}|{k for k,v in model.named_buffers()}
                torch.save({k:v.detach().cpu() for k,v in model.state_dict().items() if k in keys},job/'best_trainable.pt')
            row={'epoch':epoch+1,'loss':total/steps,'val_mae':metric['mae'],'seconds':time.time()-start}
            history.append(row); pd.DataFrame(history).to_csv(job/'history.csv',index=False)
            dump(job/'status.json',{'status':'running',**row,'pid':os.getpid()})
            print(f'{target}/{variant}/{seed}: {row}',flush=True)
        model.load_state_dict(torch.load(job/'best_trainable.pt',map_location=device,weights_only=True),strict=False)
        y,p=evaluate(model,test_loader,device)
        scale=test.data['scale'][test.target]; mean=test.data['mean'][test.target]
        y=y*scale+mean; p=p*scale+mean
        rows=[]
        for index,j in enumerate(test.rows):
            origin=int(test.data['origins'][j])
            for h in range(y.shape[1]):
                rows.append({'origin':test.data['dates'][origin],'date':test.data['dates'][origin+h],
                    'horizon':h+1,'y_true':float(y[index,h]),'y_pred':float(p[index,h])})
        pd.DataFrame(rows).to_csv(job/'test_predictions.csv',index=False)
        result={'status':'complete','target':target,'variant':variant,'seed':seed,'epochs_budget':args.epochs,
          'max_batches':args.max_batches,'smoke_only':bool(args.max_batches),'best_epoch':best_epoch,
          'validation_mae':best,'test_first_step':metrics(y[:,0],p[:,0]),'test_all_horizons':metrics(y,p),
          'seconds':time.time()-start,'batch_size':args.batch_size,'lr':args.lr,'device':str(device),
          'initial_model_sha256':initial_digest,
          'test_origin_sha256':hashlib.sha256(test.data['origins'][test.rows].tobytes()).hexdigest()}
        dump(job/'result.json',result); dump(job/'status.json',result)
    except Exception as exc:
        dump(job/'status.json',{'status':'failed','error':repr(exc),'pid':os.getpid()})
        raise
    finally:
        del model,optimizer
        if torch.cuda.is_available(): torch.cuda.empty_cache()


def summarize(out):
    rows=[]
    for path in out.glob('*/result.json'):
        r=json.loads(path.read_text())
        rows.append({k:r[k] for k in ('target','variant','seed','validation_mae','smoke_only')} | r['test_first_step'])
    if rows:
        df=pd.DataFrame(rows); df.to_csv(out/'results.csv',index=False)
        df.groupby(['target','variant'])[['mae','rmse','mape','validation_mae']].agg(['mean','std','count']).to_csv(out/'summary.csv')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['prepare','run','summarize'])
    ap.add_argument('--prepared',type=Path,default=HERE/'prepared')
    ap.add_argument('--output',type=Path,default=HERE/'results')
    ap.add_argument('--targets',nargs='+',choices=TARGETS,default=list(TARGETS))
    ap.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    ap.add_argument('--seeds',nargs='+',type=int,default=[5252,5253,5254])
    ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--lr',type=float,default=2e-5)
    ap.add_argument('--max-batches',type=int,default=0,help='Nonzero means smoke test, never formal evidence')
    ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=ap.parse_args()
    if args.mode=='prepare': prepare(args.prepared); return
    if args.mode=='summarize': summarize(args.output); return
    args.output.mkdir(parents=True,exist_ok=True)
    manifest={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    manifest['jobs']=len(args.targets)*len(args.variants)*len(args.seeds)
    manifest['source_hashes']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [Path(__file__),HERE/'core.py',ROOT/'teamC_aurora/aurora/modeling_aurora.py',ROOT/'teamC_aurora/aurora/weighted_point_loss.py']}
    manifest['data_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [args.prepared/'prepared.npz',args.prepared/'context.json',args.prepared/'protocol.json']}
    manifest['runtime']={'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    manifest_path=args.output/'run_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:
        raise ValueError('Run manifest changed; choose a new output directory')
    dump(manifest_path,manifest)
    dump(args.output/'status.json',{'status':'running','jobs':manifest['jobs'],'pid':os.getpid()})
    for seed in args.seeds:
        for target in args.targets:
            for variant in args.variants:
                train_job(args,target,variant,seed)
                summarize(args.output)
    dump(args.output/'status.json',{'status':'complete','jobs':manifest['jobs'],'smoke_only':bool(args.max_batches)})

if __name__=='__main__': main()
