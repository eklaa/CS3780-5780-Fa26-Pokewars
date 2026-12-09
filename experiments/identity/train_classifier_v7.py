"""V4 supervised contrastive fine-tuning, using disjoint real-image positives."""
import argparse, os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import PokemonClassifierV2, PokemonDataset, build_image_cache, evaluate, set_seed, DEVICE, USE_AMP, augment_batch

class GroupBatches:
    def __init__(self, labels, indices, classes, shots, seed=789):
        self.groups=[np.flatnonzero(labels[indices]==c) for c in np.unique(labels[indices])]
        self.classes=classes; self.shots=shots; self.rng=np.random.default_rng(seed)
    def __len__(self):
        return sum(len(g)//self.shots for g in self.groups)//self.classes
    def __iter__(self):
        queues=[list(self.rng.permutation(g)[:len(g)//self.shots*self.shots].reshape(-1,self.shots)) for g in self.groups]
        active=[i for i,q in enumerate(queues) if q]
        while len(active)>=self.classes:
            chosen=self.rng.choice(active,self.classes,replace=False)
            batch=np.concatenate([queues[i].pop() for i in chosen]); self.rng.shuffle(batch)
            active=[i for i in active if queues[i]]
            yield batch.tolist()

def supcon(z,y,t):
    z=F.normalize(z.float(),dim=1); logits=z@z.T/t
    eye=torch.eye(len(y),device=y.device,dtype=torch.bool)
    pos=(y[:,None]==y[None,:]) & ~eye
    logden=torch.logsumexp(logits.masked_fill(eye,float('-inf')),dim=1)
    return (logden-(logits*pos).sum(1)/pos.sum(1).clamp_min(1)).mean()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=8); p.add_argument('--classes',type=int,default=16); p.add_argument('--shots',type=int,default=4); p.add_argument('--lr',type=float,default=1e-4); p.add_argument('--weight',type=float,default=.15); p.add_argument('--temperature',type=float,default=.1); p.add_argument('--patience',type=int,default=3); a=p.parse_args()
    assert a.shots>=2 and a.classes>=2 and a.temperature>0
    set_seed(789)
    labeled,mapping=load_labeled_images(); labels=labeled.label.to_numpy(dtype=np.int64)
    tr,va=train_test_split(np.arange(len(labels)),test_size=.15,random_state=42,stratify=labels)
    images=build_image_cache(labeled)
    sampler=GroupBatches(labels,tr,a.classes,a.shots)
    train=DataLoader(PokemonDataset(images,labels,tr),batch_sampler=sampler,num_workers=0,pin_memory=USE_AMP)
    val=DataLoader(PokemonDataset(images,labels,va),batch_size=a.classes*a.shots,num_workers=0,pin_memory=USE_AMP)
    model=PokemonClassifierV2(len(mapping)).to(DEVICE)
    ck=torch.load('models/checkpoints/pokemon_classifier_v4.pth',map_location='cpu',weights_only=False); assert ck['id_to_class']==mapping; model.load_state_dict(ck['model_state_dict']); del ck
    model.encoder[-1].p=.4
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=5e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=a.lr*.1)
    scaler=torch.amp.GradScaler(DEVICE.type,enabled=USE_AMP)
    with torch.no_grad(): base=evaluate(model,val)
    print('V4 baseline loss/acc/top5:',base,flush=True)
    best=float('inf'); stale=0
    for epoch in range(1,a.epochs+1):
        model.train(); n=correct=0; ce_sum=sc_sum=0.
        for step,(x,y) in enumerate(train,1):
            x=x.to(DEVICE).float()/127.5-1; y=y.to(DEVICE)
            if step%2==0: x=augment_batch(x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type,enabled=USE_AMP):
                z=model.encoder[:-1](model.pool(model.features(model.stem(x))))
                logits=model.classifier(model.encoder[-1](z)); ce=F.cross_entropy(logits,y,label_smoothing=.05)
            sc=supcon(z,y,a.temperature); loss=ce+a.weight*sc
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); scaler.step(opt); scaler.update()
            b=len(y); n+=b; correct+=(logits.argmax(1)==y).sum().item(); ce_sum+=ce.item()*b; sc_sum+=sc.item()*b
            if step%500==0: print(f'Step {step}/~{len(train)} CE={ce_sum/n:.4f} SupCon={sc_sum/n:.4f}',flush=True)
        with torch.no_grad(): vl,acc,top5=evaluate(model,val)
        print(f'Epoch {epoch}: train acc={correct/n:.2%} CE={ce_sum/n:.4f} SupCon={sc_sum/n:.4f} val loss={vl:.4f} acc={acc:.2%} top5={top5:.2%}',flush=True)
        if vl<best:
            best=vl; stale=0
            torch.save(dict(model_state_dict=model.state_dict(),id_to_class=mapping,num_classes=len(mapping),val_loss=vl,val_accuracy=acc,val_top5=top5,epoch=epoch,input_channels=5,architecture='residual_v2',contrastive_weight=a.weight),'models/checkpoints/pokemon_classifier_v7.pth.tmp'); os.replace('models/checkpoints/pokemon_classifier_v7.pth.tmp','models/checkpoints/pokemon_classifier_v7.pth')
        else: stale+=1
        sched.step()
        if stale>=a.patience: break
    print('Saved best V7 epoch independently of V4; compare retrieval and battle RMSE before use.')
if __name__=='__main__': main()

