"""Train a V6 student on training-only ensemble soft targets; preserve all old checkpoints."""
import argparse, os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from experiments.hybrid import combined_model_v4 as ens
from experiments.hybrid import combined_model_v2 as base
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import build_image_cache, PokemonDataset, evaluate, augment_batch, set_seed, DEVICE, USE_AMP
from experiments.identity.train_classifier_v6 import PokemonClassifierV6

class DistillData(Dataset):
    def __init__(self, images, labels, indices, targets):
        self.data=PokemonDataset(images,labels,indices); self.targets=targets
    def __len__(self): return len(self.data)
    def __getitem__(self,i):
        x,y=self.data[i]; return x,y,self.targets[i]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=24); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--lr',type=float,default=2e-4); p.add_argument('--patience',type=int,default=6); p.add_argument('--teacher-tta',action='store_true'); a=p.parse_args()
    set_seed(2027); base.IMAGE_BATCH_SIZE=a.batch_size
    labeled,mapping=load_labeled_images(); labels=labeled.label.to_numpy(dtype=np.int64)
    tr,va=train_test_split(np.arange(len(labels)),test_size=.15,random_state=42,stratify=labels)
    paths=labeled.iloc[tr].image.tolist(); names=['v2','v3','v4','v5','v6','battle']; ens.FILES['v7']='models/checkpoints/pokemon_classifier_v7.pth'
    if os.path.exists(ens.FILES['v7']): names.append('v7')
    print('Teacher models:',names,'Training images:',len(tr),flush=True)
    arr=ens.collect(paths,mapping,names,a.teacher_tta)
    targets=np.empty((len(tr),len(mapping)),dtype=np.float16)
    with torch.no_grad():
        for start in range(0,len(tr),256):
            ix=np.arange(start,min(start+256,len(tr))); targets[ix]=ens.batch(arr,ix,1.5).mean(1).cpu().numpy()
    del arr; torch.cuda.empty_cache()
    images=build_image_cache(labeled)
    train=DataLoader(DistillData(images,labels,tr,targets),batch_size=a.batch_size,shuffle=True,num_workers=0,pin_memory=USE_AMP)
    val=DataLoader(PokemonDataset(images,labels,va),batch_size=a.batch_size,num_workers=0,pin_memory=USE_AMP)
    model=PokemonClassifierV6(len(mapping)).to(DEVICE); ck=torch.load('models/checkpoints/pokemon_classifier_v6.pth',map_location='cpu',weights_only=False); assert ck['id_to_class']==mapping; model.load_state_dict(ck['model_state_dict']); del ck
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=5e-4); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=a.lr*.1); scaler=torch.amp.GradScaler(DEVICE.type,enabled=USE_AMP)
    print('V6 baseline:',evaluate(model,val),flush=True); best=float('inf'); stale=0
    for epoch in range(1,a.epochs+1):
        model.train(); total=correct=0; running=0.
        for step,(x,y,q) in enumerate(train,1):
            x=x.to(DEVICE).float()/127.5-1; y=y.to(DEVICE); q=q.to(DEVICE).float(); q=q/q.sum(1,keepdim=True).clamp_min(1e-12)
            if step%2==0: x=augment_batch(x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type,enabled=USE_AMP): logits=model(x)
            logits=logits.float(); ce=F.cross_entropy(logits,y,label_smoothing=.02); kd=F.kl_div(F.log_softmax(logits/1.5,dim=1),q,reduction='batchmean')*1.5**2; loss=.6*ce+.4*kd
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); scaler.step(opt); scaler.update()
            total+=len(y); correct+=(logits.argmax(1)==y).sum().item(); running+=loss.item()*len(y)
            if step%500==0: print(f'Epoch {epoch} step {step}/{len(train)} loss={running/total:.4f}',flush=True)
        vl,acc,top=evaluate(model,val); print(f'Epoch {epoch}: train={correct/total:.2%} val loss={vl:.4f} acc={acc:.2%} top5={top:.2%}',flush=True)
        if vl<best:
            best=vl; stale=0; torch.save(dict(model_state_dict=model.state_dict(),id_to_class=mapping,num_classes=len(mapping),val_loss=vl,val_accuracy=acc,val_top5=top,epoch=epoch,input_channels=5,architecture='cnn_transformer',teachers=names),'models/checkpoints/pokemon_classifier_v8.pth.tmp'); os.replace('models/checkpoints/pokemon_classifier_v8.pth.tmp','models/checkpoints/pokemon_classifier_v8.pth')
        else: stale+=1
        sched.step()
        if stale>=a.patience: break
    print('Saved V8 independently; evaluate before adding to ensemble.',flush=True)
if __name__=='__main__': main()
