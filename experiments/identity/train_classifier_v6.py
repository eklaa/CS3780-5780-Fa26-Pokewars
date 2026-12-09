"""Native-resolution CNN-transformer identity classifier."""
import argparse, os, math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import PokemonDataset, build_image_cache, augment_batch, evaluate, set_seed, DEVICE, USE_AMP

class PokemonClassifierV6(nn.Module):
    def __init__(self, num_classes=1025):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(5,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.GELU(),nn.Conv2d(64,96,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(96),nn.GELU(),nn.Conv2d(96,192,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(192),nn.GELU())
        self.pos=nn.Parameter(torch.zeros(1,64,192))
        nn.init.trunc_normal_(self.pos,std=.02)
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(192,6,384,dropout=.1,activation='gelu',batch_first=True,norm_first=True) for _ in range(6)])
        self.norm=nn.LayerNorm(192)
        self.head=nn.Sequential(nn.Linear(384,384),nn.LayerNorm(384),nn.GELU(),nn.Dropout(.25),nn.Linear(384,num_classes))
    def forward(self,x):
        x=self.stem(x).flatten(2).transpose(1,2)
        x=x+self.pos.to(x.dtype)
        for block in self.blocks: x=block(x)
        x=self.norm(x)
        return self.head(torch.cat([x.mean(1),x.amax(1)],dim=1))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=30); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--lr',type=float,default=.001); p.add_argument('--patience',type=int,default=7); args=p.parse_args()
    set_seed(456)
    labeled,mapping=load_labeled_images(); labels=labeled.label.to_numpy(dtype=np.int64)
    tr,va=train_test_split(np.arange(len(labels)),test_size=.15,random_state=42,stratify=labels)
    images=build_image_cache(labeled)
    train=DataLoader(PokemonDataset(images,labels,tr),batch_size=args.batch_size,shuffle=True,num_workers=0,pin_memory=USE_AMP)
    val=DataLoader(PokemonDataset(images,labels,va),batch_size=args.batch_size,shuffle=False,num_workers=0,pin_memory=USE_AMP)
    model=PokemonClassifierV6(len(mapping)).to(DEVICE)
    print(f'Train={len(tr)} Val={len(va)} Parameters={sum(p.numel() for p in model.parameters()):,}',flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    scaler=torch.amp.GradScaler(DEVICE.type,enabled=USE_AMP)
    best=float('inf'); stale=0; best_epoch=0
    for epoch in range(1,args.epochs+1):
        model.train(); total=correct=n=0
        for step,(x,y) in enumerate(train,1):
            progress=(epoch-1)+(step-1)/len(train)
            factor=max(.05,progress/2) if progress<2 else .05+.95*(1+math.cos(math.pi*min(1,(progress-2)/max(1,args.epochs-2))))/2
            for g in opt.param_groups: g['lr']=args.lr*factor
            x=x.to(DEVICE,non_blocking=True).float()/127.5-1; y=y.to(DEVICE,non_blocking=True)
            with torch.no_grad(): x=augment_batch(x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type,enabled=USE_AMP):
                logits=model(x); loss=F.cross_entropy(logits,y,label_smoothing=.05)
            scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),1.); scaler.step(opt); scaler.update()
            total+=loss.item()*len(y); correct+=(logits.argmax(1)==y).sum().item(); n+=len(y)
            if step%500==0: print(f'  Step {step}/{len(train)} loss={total/n:.4f} acc={correct/n:.2%}',flush=True)
        vl,acc,top5=evaluate(model,val); improved=vl<best
        if improved:
            best=vl; best_epoch=epoch; stale=0
            torch.save(dict(model_state_dict=model.state_dict(),id_to_class=mapping,num_classes=len(mapping),val_loss=vl,val_accuracy=acc,val_top5=top5,epoch=epoch,input_channels=5,architecture='cnn_transformer_v6'),'models/checkpoints/pokemon_classifier_v6.pth.tmp'); os.replace('models/checkpoints/pokemon_classifier_v6.pth.tmp','models/checkpoints/pokemon_classifier_v6.pth')
        else: stale+=1
        print(f'Epoch {epoch}/{args.epochs} | Train loss={total/n:.4f} acc={correct/n:.2%} | Val loss={vl:.4f} acc={acc:.2%} top5={top5:.2%}'+(' *' if improved else ''),flush=True)
        if stale>=args.patience: break
    print(f'Best epoch={best_epoch} loss={best:.4f}; existing V2-V5 checkpoints unchanged.')
if __name__=='__main__': main()
