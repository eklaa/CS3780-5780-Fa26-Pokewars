"""Independent pretrained ConvNeXt-Tiny with training-only pseudo-labels.
Requires the original train_resnet50.py alongside this file.
"""
import argparse, copy, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from experiments.identity.train_resnet50 import evaluate
import torch.nn as nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from experiments.identity.train_classifier_v2 import load_labeled_images, build_image_cache, PokemonDataset, set_seed
from experiments.hybrid.train_regression import split_data

MODEL_PATH = 'models/checkpoints/pokemon_classifier_convnext.pth'

class PokemonConvNeXt(nn.Module):
    def __init__(self, num_classes, pretrained=True, size=96):
        super().__init__()
        self.size=size
        self.model=convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        self.model.classifier[2]=nn.Linear(self.model.classifier[2].in_features,num_classes)
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
    def forward(self,x):
        x=x[:,:3].float()/255.
        if self.training:
            n=len(x)
            angle=(torch.rand(n,device=x.device)*20-10)*np.pi/180
            scale=.9+.2*torch.rand(n,device=x.device)
            theta=torch.zeros(n,2,3,device=x.device)
            theta[:,0,0]=theta[:,1,1]=angle.cos()*scale
            theta[:,0,1]=-angle.sin()*scale
            theta[:,1,0]=angle.sin()*scale
            theta[:,:,2]=(torch.rand(n,2,device=x.device)-.5)*.20
            x=F.grid_sample(x,F.affine_grid(theta,x.shape,align_corners=False),padding_mode='border',align_corners=False)
            x=(x+torch.randn_like(x[:,:1])*.02).clamp(0,1)
        x=F.interpolate(x,size=(self.size,self.size),mode='bilinear',align_corners=False)
        return self.model(((x-self.mean)/self.std).contiguous(memory_format=torch.channels_last))

class MixedDataset(Dataset):
    def __init__(self, images, labels, indices, extra, pseudo):
        self.images, self.labels, self.indices, self.extra = images, labels, indices, extra
        self.pl = pseudo.label.to_numpy(dtype=np.int64)
        self.pw = .7*pseudo.confidence.to_numpy(dtype=np.float32)
    def __len__(self):
        return len(self.indices)+len(self.extra)
    def __getitem__(self, i):
        if i < len(self.indices):
            j = self.indices[i]
            return torch.from_numpy(self.images[j]), int(self.labels[j]), np.float32(1)
        j = i-len(self.indices)
        return torch.from_numpy(self.extra[j]), int(self.pl[j]), self.pw[j]

@torch.no_grad()
def update_ema(ema, model, decay):
    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1-decay)

@torch.no_grad()
def sync_buffers(ema, model):
    for a,b in zip(ema.buffers(),model.buffers()):
        a.copy_(b)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--size',type=int,default=96)
    p.add_argument('--lr',type=float,default=.0005)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--threshold',type=float,default=.95)
    args=p.parse_args()
    set_seed(456)
    torch.backends.cudnn.benchmark=True
    torch.set_float32_matmul_precision('high')
    device=torch.device('cuda')
    labeled,mapping=load_labeled_images()
    labels=labeled.label.to_numpy(dtype=np.int64)
    tr,va=train_test_split(np.arange(len(labels)),test_size=.15,random_state=42,stratify=labels)
    pseudo=pd.read_csv('artifacts/pseudo_labels/pseudo_labels_v3.csv')
    assert pseudo.image.is_unique
    with np.load('artifacts/pseudo_labels/pseudo_images_v3.npz',allow_pickle=False) as cache:
        assert np.array_equal(cache['paths'],pseudo.image.to_numpy(dtype=str))
        keep=pseudo.confidence.to_numpy()>=args.threshold
        extra=cache['images'][keep]
    pseudo=pseudo.loc[keep].reset_index(drop=True)
    assert len(pseudo)>0 and extra.dtype==np.uint8
    assert np.array_equal(pseudo.id.map(mapping).to_numpy(),pseudo.label.to_numpy())
    assert not set(pseudo.image)&set(labeled.image)
    train_rows,val_rows=split_data(pd.read_csv('data/train.csv'))
    eligible=train_rows[train_rows[['pokemon_id1','pokemon_id2']].isna().all(axis=1)]
    assert set(pseudo.image)<=set(eligible.noisy_image1)|set(eligible.noisy_image2)
    assert not set(pseudo.image)&(set(val_rows.noisy_image1)|set(val_rows.noisy_image2))
    del train_rows,val_rows,eligible
    images=build_image_cache(labeled)
    assert images.dtype==np.uint8 and images.shape[1:]==extra.shape[1:]
    kw=dict(batch_size=args.batch_size,num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0)
    train=DataLoader(MixedDataset(images,labels,tr,extra,pseudo),shuffle=True,**kw)
    val=DataLoader(PokemonDataset(images,labels,va),shuffle=False,**kw)
    print(f'True train: {len(tr)} | Pseudo: {len(pseudo)} | Val: {len(va)}',flush=True)
    model=PokemonConvNeXt(len(mapping),pretrained=True,size=args.size).to(device,memory_format=torch.channels_last)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.05)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=args.lr,epochs=args.epochs,steps_per_epoch=len(train),pct_start=.1,div_factor=10,final_div_factor=100)
    scaler=torch.amp.GradScaler('cuda')
    best=float('inf'); global_step=0
    for epoch in range(1,args.epochs+1):
        start=time.time(); model.train(); total=correct=0; loss_sum=0.
        for step,(x,y,w) in enumerate(train,1):
            x,y,w=(z.to(device,non_blocking=True) for z in (x,y,w))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                logits=model(x)
                losses=F.cross_entropy(logits,y,reduction='none',label_smoothing=.05)
                loss=(losses*w).sum()/w.sum()
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            scaler.step(opt); scaler.update(); sched.step()
            global_step+=1
            update_ema(ema,model,min(.999,(1+global_step)/(10+global_step)))
            total+=len(y); correct+=(logits.argmax(1)==y).sum().item(); loss_sum+=loss.item()*len(y)
            if step%100==0:
                print(f'Epoch {epoch} | Step {step}/{len(train)} | Loss {loss_sum/total:.4f} | Acc {correct/total:.2%} | {total/(time.time()-start):.0f} img/s',flush=True)
        sync_buffers(ema,model)
        vl,acc,top5=evaluate(ema,val)
        saved=''
        if vl<best:
            best=vl
            torch.save(dict(model_state_dict=ema.state_dict(),id_to_class=mapping,epoch=epoch,val_loss=vl,val_accuracy=acc,val_top5=top5,architecture='convnext_tiny_pretrained',size=args.size,input_channels=3,pseudo_count=len(pseudo)),MODEL_PATH+'.tmp')
            os.replace(MODEL_PATH+'.tmp',MODEL_PATH); saved=' [SAVED]'
        print(f'Epoch {epoch}/{args.epochs} | Train Loss {loss_sum/total:.4f} | Train Acc {correct/total:.2%} | Val Loss {vl:.4f} | Val Acc {acc:.2%} | Top5 {top5:.2%} | Time {(time.time()-start)/60:.1f} min{saved}',flush=True)

if __name__=='__main__': main()



