"""Independent student training from scratch, preserving original splits."""
import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import (PokemonClassifierV2, PokemonDataset, build_image_cache, augment_batch, evaluate, set_seed, DEVICE, USE_AMP)
from experiments.hybrid.pseudo_labeling.export_pseudo_labels import eligible_rows

class MixedDataset(Dataset):
    def __init__(self,images,labels,indices,extra,pseudo):
        self.images,self.labels,self.indices,self.extra=images,labels,indices,extra
        self.p_labels=pseudo.label.to_numpy(dtype=np.int64)
        self.conf=pseudo.confidence.to_numpy(dtype=np.float32)
    def __len__(self): return len(self.indices)+len(self.extra)
    def __getitem__(self,i):
        if i<len(self.indices):
            j=self.indices[i]; return torch.from_numpy(self.images[j]),int(self.labels[j]),np.float32(1),False
        j=i-len(self.indices)
        return torch.from_numpy(self.extra[j]),int(self.p_labels[j]),np.float32(.7*self.conf[j]),True

@torch.no_grad()
def stronger(x,pseudo):
    x=augment_batch(x)
    # Mild extra noise and contrast, more frequently on pseudo-labeled examples.
    mask=(torch.rand(len(x),device=x.device)<torch.where(pseudo,.65,.35))[:,None,None,None]
    noise=torch.randn((len(x),1,32,32),device=x.device)*.045
    contrast=.85+.30*torch.rand((len(x),1,1,1),device=x.device)
    return torch.where(mask,(x*contrast+noise).clamp(-1,1),x)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--epochs',type=int,default=60); parser.add_argument('--batch-size',type=int,default=128); parser.add_argument('--lr',type=float,default=1e-3); parser.add_argument('--threshold',type=float,default=.95); args=parser.parse_args()
    set_seed(123)
    if USE_AMP: torch.backends.cudnn.benchmark = False
    labeled,mapping=load_labeled_images(); labels=labeled.label.to_numpy(dtype=np.int64)
    tr,va=train_test_split(np.arange(len(labels)),test_size=.15,random_state=42,stratify=labels)
    pseudo=pd.read_csv('artifacts/pseudo_labels/pseudo_labels_v3.csv'); assert pseudo.image.is_unique
    with np.load('artifacts/pseudo_labels/pseudo_images_v3.npz',allow_pickle=False) as cache:
        assert np.array_equal(cache['paths'],pseudo.image.to_numpy(dtype=str))
        keep=pseudo.confidence.to_numpy()>=args.threshold
        extra=cache['images'][keep]
    pseudo=pseudo.loc[keep].reset_index(drop=True)
    assert len(pseudo)>0
    _,eligible=eligible_rows()
    assert set(pseudo.image)<=set(eligible)
    assert not set(pseudo.image)&set(labeled.image)
    assert np.array_equal(pseudo.id.map(mapping).to_numpy(),pseudo.label.to_numpy())
    images=build_image_cache(labeled)
    train=DataLoader(MixedDataset(images,labels,tr,extra,pseudo),batch_size=args.batch_size,shuffle=True,num_workers=0,pin_memory=USE_AMP)
    val=DataLoader(PokemonDataset(images,labels,va),batch_size=args.batch_size,shuffle=False,num_workers=0,pin_memory=USE_AMP)
    model=PokemonClassifierV2(len(mapping)).to(DEVICE)
    ck=torch.load('models/checkpoints/pokemon_classifier_v2.pth',map_location='cpu',weights_only=False); assert ck['id_to_class']==mapping
    del ck
    model.encoder[-1].p = 0.4
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=5e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=1e-5)
    scaler=torch.amp.GradScaler(DEVICE.type,enabled=USE_AMP)
    best=float("inf"); acc=top5=0.; stale=0; best_epoch=0
    print(f'True train: {len(tr)} | Pseudo: {len(pseudo)} | Val: {len(va)}')
    print('Training independent V4 from random initialization',flush=True)
    for epoch in range(1,args.epochs+1):
        model.train(); total=correct=n=0
        for step,(x,y,w,p) in enumerate(train,1):
            x=x.to(DEVICE,non_blocking=True).float()/127.5-1; y=y.to(DEVICE); w=w.to(DEVICE); p=p.to(DEVICE)
            x=stronger(x,p); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type,enabled=USE_AMP):
                logits=model(x); losses=F.cross_entropy(logits,y,reduction='none',label_smoothing=.05); loss=(losses*w).sum()/w.sum()
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),5); scaler.step(opt); scaler.update()
            total+=loss.item()*len(y); correct+=(logits.argmax(1)==y).sum().item(); n+=len(y)
            if step%500==0: print(f'  Step {step}/{len(train)} loss={total/n:.4f}',flush=True)
        vl,va_acc,vt=evaluate(model,val); improved=vl<best
        if improved:
            best,acc,top5,best_epoch=vl,va_acc,vt,epoch; stale=0
            torch.save(dict(model_state_dict=model.state_dict(),id_to_class=mapping,num_classes=len(mapping),val_loss=vl,val_accuracy=va_acc,val_top5=vt,epoch=epoch,input_channels=5,architecture='residual_v2',pseudo_count=len(pseudo)), 'models/checkpoints/pokemon_classifier_v4.pth.tmp')
            os.replace('models/checkpoints/pokemon_classifier_v4.pth.tmp','models/checkpoints/pokemon_classifier_v4.pth')
        else: stale+=1
        print(f'Epoch {epoch}/{args.epochs} | Train loss={total/n:.4f} acc={correct/n:.2%} | Val loss={vl:.4f} acc={va_acc:.2%} top5={vt:.2%}'+(' *' if improved else ''),flush=True)
        scheduler.step()
        if stale>=12: break
    print(f'Best epoch={best_epoch} | Best={acc:.2%} | Top5={top5:.2%}')
    print('Saved models/checkpoints/pokemon_classifier_v4.pth' if best_epoch else 'No improvement in validation loss; no new checkpoint saved.')

if __name__=='__main__': main()
