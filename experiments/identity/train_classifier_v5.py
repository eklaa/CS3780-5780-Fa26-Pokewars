"""V4 fine-tuning with progressive rotation consistency; original identity split."""
import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import (PokemonClassifierV2, PokemonDataset, build_image_cache, evaluate, set_seed, DEVICE, USE_AMP)

@torch.no_grad()
def transformed(x, max_angle):
    n = len(x)
    def rand(): return torch.rand(n, device=x.device)
    # Mix mild and wider rotations; never reconstruct or median-filter again.
    limit = torch.where(rand() < .5, 45., float(max_angle))
    angle = (2*rand()-1)*limit*torch.pi/180
    scale = .95 + .15*rand()
    c, s = angle.cos()/scale, angle.sin()/scale
    theta = torch.zeros(n,2,3,device=x.device,dtype=x.dtype)
    theta[:,0,0],theta[:,0,1] = c,-s
    theta[:,1,0],theta[:,1,1] = s,c
    theta[:,:,2] = (torch.rand(n,2,device=x.device)-.5)*.10
    border = torch.cat([x[:,:,0,:],x[:,:,-1,:],x[:,:,:,0],x[:,:,:,-1]],dim=2)
    bg = border.median(dim=2).values[:,:,None,None]
    grid = F.affine_grid(theta,x.shape,align_corners=False)
    z = F.grid_sample(x-bg,grid,align_corners=False)+bg
    noise = torch.randn(n,1,32,32,device=x.device)*.02
    return (z+noise*(rand()<.25)[:,None,None,None]).clamp(-1,1)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--consistency',type=float,default=.25)
    p.add_argument('--patience',type=int,default=3)
    args=p.parse_args()
    set_seed(456)
    if USE_AMP: torch.backends.cudnn.benchmark=False
    labeled,mapping=load_labeled_images(); labels=labeled.label.to_numpy(dtype=np.int64)
    tr,va=train_test_split(np.arange(len(labels)),test_size=.15,random_state=42,stratify=labels)
    images=build_image_cache(labeled)
    train=DataLoader(PokemonDataset(images,labels,tr),batch_size=args.batch_size,shuffle=True,num_workers=0,pin_memory=USE_AMP)
    val=DataLoader(PokemonDataset(images,labels,va),batch_size=args.batch_size,shuffle=False,num_workers=0,pin_memory=USE_AMP)
    model=PokemonClassifierV2(len(mapping)).to(DEVICE)
    ck=torch.load('models/checkpoints/pokemon_classifier_v4.pth',map_location='cpu',weights_only=False)
    assert ck['id_to_class']==mapping
    model.load_state_dict(ck['model_state_dict']); del ck
    model.encoder[-1].p=.4
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=5e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=args.lr*.1)
    scaler=torch.amp.GradScaler(DEVICE.type,enabled=USE_AMP)
    with torch.no_grad(): best,acc,top5=evaluate(model,val)
    print(f'V4 baseline: loss={best:.4f} acc={acc:.2%} top5={top5:.2%}',flush=True)
    print(f'Train={len(tr)} Val={len(va)}; true labels only',flush=True)
    stale=best_epoch=0
    for epoch in range(1,args.epochs+1):
        angle=min(180,45*((epoch-1)//2+1))
        model.train(); total=ce_total=kl_total=0.; correct=n=0
        for step,(x,y) in enumerate(train,1):
            x=x.to(DEVICE,non_blocking=True).float()/127.5-1; y=y.to(DEVICE,non_blocking=True)
            z=transformed(x,angle); opt.zero_grad(set_to_none=True)
            # Sequential backward passes avoid holding two activation graphs in 4GB VRAM.
            with torch.autocast(device_type=DEVICE.type,enabled=USE_AMP):
                raw=model(x); ce1=F.cross_entropy(raw,y,label_smoothing=.05)
            teacher=raw.detach().float().softmax(1)
            scaler.scale(.5*ce1).backward()
            del raw
            with torch.autocast(device_type=DEVICE.type,enabled=USE_AMP):
                rotated=model(z); ce2=F.cross_entropy(rotated,y,label_smoothing=.05)
            kl=F.kl_div(rotated.float().log_softmax(1),teacher,reduction='batchmean')
            scaler.scale(.5*ce2+args.consistency*kl).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            scaler.step(opt); scaler.update()
            ce=.5*(ce1.item()+ce2.item()); k=kl.item(); b=len(y)
            total+=(ce+args.consistency*k)*b; ce_total+=ce*b; kl_total+=k*b
            correct+=(rotated.argmax(1)==y).sum().item(); n+=b
            if step%500==0: print(f'  Step {step}/{len(train)} loss={total/n:.4f} KL={kl_total/n:.4f}',flush=True)
        with torch.no_grad(): vl,va_acc,vt=evaluate(model,val)
        improved=vl<best
        if improved:
            best,acc,top5,best_epoch=vl,va_acc,vt,epoch; stale=0
            torch.save(dict(model_state_dict=model.state_dict(),id_to_class=mapping,num_classes=len(mapping),val_loss=vl,val_accuracy=va_acc,val_top5=vt,epoch=epoch,input_channels=5,architecture='residual_v2',max_rotation=angle,consistency=args.consistency),'models/checkpoints/pokemon_classifier_v5.pth.tmp')
            os.replace('models/checkpoints/pokemon_classifier_v5.pth.tmp','models/checkpoints/pokemon_classifier_v5.pth')
        else: stale+=1
        print(f'Epoch {epoch}/{args.epochs} | angle={angle} | CE={ce_total/n:.4f} KL={kl_total/n:.4f} rotated acc={correct/n:.2%} | Val loss={vl:.4f} acc={va_acc:.2%} top5={vt:.2%}'+(' *' if improved else ''),flush=True)
        sched.step()
        if stale>=args.patience and epoch>=6: break
    print(f'Best epoch={best_epoch} loss={best:.4f} acc={acc:.2%} top5={top5:.2%}')
    print('Saved models/checkpoints/pokemon_classifier_v5.pth' if best_epoch else 'No improvement over V4 validation loss; no new checkpoint saved.')
if __name__=='__main__': main()
