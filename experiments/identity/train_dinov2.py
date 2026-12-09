"""Frozen DINOv2 pilot, all identities, original held-out split."""
import argparse, hashlib, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import build_image_cache, set_seed, DEVICE

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--per-class',type=int,default=32)
    p.add_argument('--val-per-class',type=int,default=8,help='0 uses all validation images')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--size',type=int,default=112)
    p.add_argument('--epochs',type=int,default=30)
    args=p.parse_args(); assert args.size%14==0
    set_seed(42)
    labeled,mapping=load_labeled_images(); y=labeled.label.to_numpy(dtype=np.int64)
    tr,va=train_test_split(np.arange(len(y)),test_size=.15,random_state=42,stratify=y)
    rng=np.random.default_rng(123)
    def sample(indices,n):
        if n==0:return indices
        return np.concatenate([rng.permutation(indices[y[indices]==c])[:n] for c in range(len(mapping))])
    tr,va=sample(tr,args.per_class),sample(va,args.val_per_class)
    indices=np.concatenate([tr,va]); print(f'Train={len(tr)} Val={len(va)} Classes={len(mapping)}',flush=True)
    digest=hashlib.sha256('\n'.join(labeled.iloc[indices].image.astype(str)).encode()).hexdigest()[:16]
    os.makedirs('artifacts/cache',exist_ok=True)
    path=f'artifacts/cache/dino_s14_raw_{args.size}_{digest}.npz'
    if os.path.exists(path):
        with np.load(path) as f: features=f['features']; assert np.array_equal(f['indices'],indices)
        print('Loaded',path)
    else:
        images=build_image_cache(labeled)
        backbone=torch.hub.load('facebookresearch/dinov2','dinov2_vits14',trust_repo=True).to(DEVICE).eval()
        mean=torch.tensor([.485,.456,.406],device=DEVICE)[None,:,None,None]
        std=torch.tensor([.229,.224,.225],device=DEVICE)[None,:,None,None]
        chunks=[]
        with torch.inference_mode():
            for s in range(0,len(indices),args.batch_size):
                x=torch.from_numpy(images[indices[s:s+args.batch_size],0:1]).to(DEVICE).float()/255
                x=F.interpolate(x,size=(args.size,args.size),mode='bicubic',align_corners=False,antialias=True).clamp(0,1).repeat(1,3,1,1)
                x=(x-mean)/std
                with torch.autocast(device_type=DEVICE.type,enabled=DEVICE.type=='cuda'):
                    out=backbone.forward_features(x)
                    z=torch.cat([out['x_norm_clstoken'],out['x_norm_patchtokens'].mean(1)],dim=1)
                chunks.append(z.float().cpu().numpy())
                if s%(args.batch_size*50)==0: print(f'Extracted {min(s+args.batch_size,len(indices))}/{len(indices)}',flush=True)
        features=np.concatenate(chunks); np.savez(path,features=features,indices=indices)
        del backbone,images
        if DEVICE.type=='cuda':torch.cuda.empty_cache()
    # Standardize using training features only.
    x=torch.from_numpy(features).float(); mu=x[:len(tr)].mean(0); sd=x[:len(tr)].std(0).clamp_min(.01); x=(x-mu)/sd
    targets=torch.from_numpy(y[indices]); xt,yt=x[:len(tr)],targets[:len(tr)]; xv,yv=x[len(tr):],targets[len(tr):]
    train=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xt,yt),batch_size=256,shuffle=True)
    val=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xv,yv),batch_size=512)
    model=nn.Sequential(nn.Linear(x.shape[1],512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.2),nn.Linear(512,len(mapping))).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs)
    best=float('inf'); stale=0
    for epoch in range(1,args.epochs+1):
        model.train()
        for a,b in train:
            a,b=a.to(DEVICE),b.to(DEVICE); opt.zero_grad(); loss=F.cross_entropy(model(a),b); loss.backward(); opt.step()
        model.eval(); loss=correct=top5=n=0
        with torch.inference_mode():
            for a,b in val:
                a,b=a.to(DEVICE),b.to(DEVICE); z=model(a); loss+=F.cross_entropy(z,b,reduction='sum').item(); correct+=(z.argmax(1)==b).sum().item(); top5+=(z.topk(5,dim=1).indices==b[:,None]).any(1).sum().item(); n+=len(b)
        improved=loss/n<best
        if improved:
            best=loss/n; stale=0
            torch.save(dict(model_state_dict=model.state_dict(),mean=mu,std=sd,id_to_class=mapping,size=args.size,feature_type='cls_plus_mean_patch',val_accuracy=correct/n,val_top5=top5/n,val_loss=best,epoch=epoch,train_per_class=args.per_class,val_per_class=args.val_per_class),f'models/checkpoints/pokemon_dino_{args.per_class}_{args.val_per_class}_{args.size}.pth')
        else:stale+=1
        print(f'Epoch {epoch}: NLL={loss/n:.4f} acc={correct/n:.2%} top5={top5/n:.2%}'+(' *' if improved else ''),flush=True)
        sched.step()
        if stale>=5:break
    print('Finished. Existing CNN checkpoints unchanged.')
if __name__=='__main__':main()

