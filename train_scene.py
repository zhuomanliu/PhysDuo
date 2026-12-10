#!/usr/bin/env python3
"""Full-scene MOVi contact training with deployed guarded regeneration forward.

Hard CCD, retry selection and acceptance are detached. Pair hard gates use STE;
the rigid residual guard uses a frozen-alpha surrogate Jacobian. Self parameters
are frozen, but gradients traverse Self inputs between rollout steps. Variable
scene sizes/contact counts use explicit synchronized gradient reduction.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import random
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader
from physduo.config import build_pair, build_self, load_config
from physduo.data import TrajectoryDataset
from physduo.contact_physics import ContactGeometry, material_pose, solid_depths
from physduo.scene_multitoi import _regenerate_pair_updates
from train_pair import _differentiable_self_step


class SceneDataset(TrajectoryDataset):
    def __init__(self, root, scenes, test, cfg, self_cfg, objects, horizon=8):
        d=cfg['data']; m=cfg['model']
        super().__init__(root, 'scene', scene_list=scenes, test_scene_list=test,
                         points=m['points'], history=self_cfg['model']['history'],
                         strides=tuple(d['strides']), raw_dt=d['raw_dt'],
                         world_scale=d['world_scale'], reference_dt=self_cfg['model']['reference_dt'],
                         point_sampling=d['point_sampling'], point_seed=d['point_seed'])
        self.rollout_steps=horizon
        pc=cfg['training']['closed_loop']['physics']
        self.geometry=ContactGeometry(objects,world_scale=d['world_scale'],points=m['points'],
            point_seed=d['point_seed'],point_sampling=d['point_sampling'],samples=pc['samples'],
            max_faces=pc['max_faces'],max_components=pc['max_components'],independent_precontact=True)

    def __getitem__(self, key):
        index,stride,seed=key
        rng=np.random.default_rng(seed)
        scene,paths=self.samples[index]
        loaded=[self.geometry._load(p) for p in paths]
        length=min(len(x[1]) for x in loaded)
        valid=np.arange(stride,length-self.rollout_steps*stride)
        # Scene sampling stays uniform. Retain 75% collision-biased temporal
        # windows with the original pre/contact/post proportions (25/50/25).
        if rng.random()<.75:
            clouds=[x[1] for x in loaded]
            minima=[x.min(1) for x in clouds]; maxima=[x.max(1) for x in clouds]
            events=[]
            for i,j in itertools.combinations(range(len(paths)),2):
                gap=np.maximum(np.maximum(minima[i]-maxima[j],minima[j]-maxima[i]),0)
                near=np.linalg.norm(gap,axis=-1)<=.03*self.world_scale
                onsets=np.flatnonzero(near & ~np.r_[False,near[:-1]])
                events.extend(onsets.tolist())
            if events:
                peak=int(rng.choice(events)); phase=rng.choice(3,p=[.25,.5,.25]); radius=2*stride
                mask=(valid<peak-radius) if phase==0 else ((abs(valid-peak)<=radius) if phase==1 else (valid>peak+radius))
                if mask.any():valid=valid[mask]
        target=int(rng.choice(valid))
        items=[self._load_object(p,stride,target) for p in paths]
        out={k:torch.stack([x[k] for x in items]) for k in items[0]}
        out['future_targets']=out['future_targets'].transpose(0,1)
        out['geometry']={k:torch.stack([x[2][k] for x in loaded]) for k in loaded[0][2]}
        out.update(scene=scene,stride=stride,dt=torch.tensor(self.raw_dt*stride),target_index=target)
        return out


class SceneSampler:
    def __init__(self,n,steps,batch,rank,world,seed,start=0,strides=(1,5,10)):
        self.strides = strides
        self.n,self.steps,self.batch,self.rank,self.world,self.seed,self.start=n,steps,batch,rank,world,seed,start
    def __iter__(self):
        rng=random.Random(self.seed+self.rank)
        for step in range(self.steps):
            for stride in self.strides:
                for b in range(self.batch):
                    item=(rng.randrange(self.n),stride,rng.randrange(2**32))
                    if step>=self.start:yield item


def scene_loss(pair,self_model,item,cfg,device,horizon):
    tensor={k:v.unsqueeze(0).to(device) for k,v in item.items() if torch.is_tensor(v)}
    geom={k:v.unsqueeze(0).to(device) for k,v in item['geometry'].items()}
    hist=tensor['history']; omega=tensor['omega']; scale=cfg['data']['world_scale']
    targets=tensor['future_targets']; dt=tensor['dt']; pc=cfg['training']['closed_loop']['physics']
    total=hist.new_zeros(()); stats={k:0. for k in ('position','rotation','penetration','passes','calls','retries','accepted_retries')}
    for t in range(horizon):
        start=hist[:,:,-1]
        free,fw=_differentiable_self_step(self_model,hist,omega,tensor['physical'],dt,tensor['force'],tensor['drag_point'],4)
        report={}
        # Geometry and acceptance are computed in FP32, with the same hard
        # forward as the published evaluation. Differentiation is piecewise.
        with torch.autocast(device_type=device.type,enabled=False):
            pred,omega=_regenerate_pair_updates(pair,start.float(),free.float(),fw.float(),tensor['physical'],tensor['mass'],dt,True,geom,3,.001,1.5,report)
            gt=targets[:,t].float()
            pos=F.smooth_l1_loss(pred/scale,gt/scale,beta=.02)
            transform,_=material_pose(pred,geom)
            with torch.no_grad():gt_transform,_=material_pose(gt,geom)
            rot=F.smooth_l1_loss(transform,gt_transform,beta=.02)
            # End-of-frame penetration over all pairs, checkpointed to keep
            # memory bounded; targets allow GT's geometric contact tolerance.
            pen=pred.new_zeros(())
            from torch.utils.checkpoint import checkpoint
            for i,j in itertools.combinations(range(pred.shape[1]),2):
                ids=torch.tensor([i,j],device=device)
                pg={k:v.index_select(1,ids) for k,v in geom.items()}
                with torch.no_grad():gd=solid_depths(gt.index_select(1,ids),pg)
                def depth_loss(state, geometry=pg, target_depth=gd):
                    excess=((solid_depths(state,geometry)-target_depth)/scale-.001).clamp_min(0)/.01
                    return .5*(excess.square().mean()+excess.square().amax())
                pen=pen+checkpoint(depth_loss,pred.index_select(1,ids),use_reentrant=False)
            pen=pen/max(pred.shape[1]*(pred.shape[1]-1)//2,1)
            # Whole-scene pose supervision; no isolated-pair impulse targets
            # that could attribute a third object's collision to this pair.
            total=total+(pos+.035*rot+pc['penetration_weight']*pen)/horizon
        for k,v in [('position',pos),('rotation',rot),('penetration',pen)]:stats[k]+=float(v.detach())/horizon
        passes=report['multi_toi_passes']; stats['passes']+=len(passes)/horizon
        stats['calls']+=sum(len(p['pairs']) for p in passes)
        stats['retries']+=max(len(passes)-1,0)
        stats['accepted_retries']+=sum(sum(p['accepted_by_batch']) for p in passes[1:])
        hist=torch.cat((hist[:,:,1:],pred[:,:,None]),2)
    return total,stats


def parse_args(argv=None):
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('--config', default=str(Path(__file__).resolve().parent / 'configs' / 'movi.yaml'))
    config_args, _ = config_parser.parse_known_args(argv)
    recipe = load_config(config_args.config)
    p = argparse.ArgumentParser(parents=[config_parser])
    p.add_argument('--strides', nargs='+', type=int)
    p.add_argument('--adam-beta1', type=float)
    p.add_argument('--adam-beta2', type=float)
    p.add_argument('--weight-decay', type=float)
    p.add_argument('--warmup-steps', type=int)
    p.add_argument('--data',required=True);p.add_argument('--objects',default=str(Path(__file__).resolve().parent / 'datasets' / 'objects'))
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--self-checkpoint', help='freeze pretrained Self and initialize a new contact model')
    source.add_argument('--checkpoint', help='initialize both models from a paired checkpoint')
    p.add_argument('--output', required=True)
    p.add_argument('--test-scenes',default='datasets/splits/movi.txt')
    p.add_argument('--steps',type=int);p.add_argument('--save-every',type=int,default=1000)
    p.add_argument('--batch-size',type=int,help='Scenes per GPU per stride, accumulated one scene at a time')
    p.add_argument('--workers',type=int,default=2);p.add_argument('--lr',type=float)
    p.add_argument('--horizon',type=int,choices=[4,8]);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--resume');p.add_argument('--log-every',type=int,default=1)
    keys = {'steps', 'batch_size', 'lr', 'adam_beta1', 'adam_beta2', 'weight_decay',
            'warmup_steps', 'horizon', 'strides'}
    if set(recipe) != keys:
        p.error(f"Unexpected or missing MOVi config keys: {sorted(set(recipe) ^ keys)}")
    p.set_defaults(**recipe)
    args = p.parse_args(argv)
    if not args.strides or min(args.strides) < 1 or len(set(args.strides)) != len(args.strides):
        p.error('strides must be distinct positive integers')
    if args.batch_size < 1 or args.steps < 1 or args.warmup_steps < 0 or args.horizon not in (4, 8):
        p.error('invalid training batch, step count, warmup or horizon')
    return args


def main():
    a = parse_args()
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    torch.set_num_threads(1);torch.cuda.set_device(local);device=torch.device('cuda',local)
    if world>1:dist.init_process_group('nccl')
    torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    if a.self_checkpoint:
        configs = Path(__file__).resolve().parent / 'configs'
        cfg = load_config(configs / 'pair.yaml')
        # A closed hard gate and a zero-initialized correction head together
        # block scene-loss gradients. Start candidate contacts just above threshold.
        cfg['model']['gate_initial_probability'] = 0.51
        payload = torch.load(a.self_checkpoint, map_location='cpu', weights_only=True)
        scfg = payload['config'] if 'config' in payload else load_config(configs / 'self.yaml')
        self_weights = payload['model']
        pair = build_pair(cfg).to(device)
    else:
        payload = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
        cfg, scfg = payload['config'], payload['self_config']
        self_weights = payload['self_model']
        pair = build_pair(cfg).to(device)
        pair.load_state_dict(payload['model'], strict=True)
    pair.train()
    self_model = build_self(scfg).to(device)
    self_model.load_state_dict(self_weights, strict=True)
    self_model.eval().requires_grad_(False)
    del payload, self_weights
    params=[x for x in pair.parameters() if x.requires_grad]
    opt=torch.optim.AdamW(params,lr=a.lr,betas=(a.adam_beta1,a.adam_beta2),weight_decay=a.weight_decay)
    cfg['data']['strides'] = list(a.strides)
    cfg['training'].update(batch_size=a.batch_size, gradient_accumulation_steps=len(a.strides),
                           adam_beta1=a.adam_beta1, adam_beta2=a.adam_beta2, weight_decay=a.weight_decay,
                           warmup_steps=a.warmup_steps)
    cfg['training']['steps']=a.steps
    cfg['training']['checkpoint_every']=a.save_every
    cfg['training']['keep_last_checkpoints']=0
    cfg['training']['learning_rate']=a.lr
    torch.cuda.manual_seed(a.seed+rank)
    start=0
    if a.resume:
        # Resume only trusted checkpoints produced by this trainer; optimizer LR may contain NumPy scalars.
        resume=torch.load(a.resume,map_location='cpu',weights_only=False);pair.load_state_dict(resume['model']);opt.load_state_dict(resume['optimizer']);start=resume['step']
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    # Fixed split by whole scenes; test never participates in training.
    all_scenes=sorted({x.stem.rsplit('_',1)[0] for x in Path(a.data).glob('*.h5')},key=int)
    test=set(Path(a.test_scenes).read_text().split());assert test<=set(all_scenes)
    rest=[s for s in all_scenes if s not in test];random.Random(0).shuffle(rest)
    train,valid=rest[:-100],rest[-100:]
    if rank==0:
        (out/'train_scenes.txt').write_text('\n'.join(train)+'\n');(out/'validation_scenes.txt').write_text('\n'.join(valid)+'\n')
        (out/'run.json').write_text(json.dumps(dict(vars(a),world_size=world,train_scenes=len(train),validation_scenes=len(valid),test_scenes=len(test),effective_scene_batch=world*a.batch_size*len(a.strides),gradient='hard gate STE; frozen-alpha guard surrogate; hard mask/acceptance detached',sampling='uniform scenes; 75% AABB-onset biased time windows; 25/50/25 phases',objective='world point smooth-L1 + .035 material rotation + inherited penetration weight',self_frozen=True),indent=2))
    if world>1:dist.barrier()
    ds=SceneDataset(a.data,out/'train_scenes.txt',a.test_scenes,cfg,scfg,a.objects,a.horizon)
    sampler=SceneSampler(len(ds),a.steps,a.batch_size,rank,world,a.seed,start,a.strides)
    loader=iter(DataLoader(ds,batch_size=None,sampler=sampler,num_workers=a.workers,persistent_workers=a.workers>0))
    if rank==0:print(f'SCENE training world={world} scenes={len(ds)} batch_per_gpu={a.batch_size} effective={world*a.batch_size*len(a.strides)} horizon={a.horizon} max_passes=3',flush=True)
    begun=time.time()
    for step in range(start+1,a.steps+1):
        begin=time.time();opt.zero_grad(set_to_none=True);metrics={};loss_value=0
        for stride in a.strides:
            for b in range(a.batch_size):
                item=next(loader);assert item['stride']==stride
                with torch.autocast('cuda',dtype=torch.bfloat16):loss,stats=scene_loss(pair,self_model,item,cfg,device,a.horizon)
                if not torch.isfinite(loss):raise RuntimeError(f'nonfinite loss scene={item["scene"]} stride={stride}')
                # All-empty contact scenes have no Pair graph, yet must contribute
                # zero gradients to the same global scene-normalized batch.
                if loss.requires_grad:(loss/(len(a.strides)*a.batch_size)).backward()
                loss_value+=float(loss.detach())/(len(a.strides)*a.batch_size)
                for k,v in stats.items():metrics[k]=metrics.get(k,0)+v/(len(a.strides)*a.batch_size)
                del loss
        grads=[x.grad if x.grad is not None else torch.zeros_like(x) for x in params]
        flat=torch.cat([x.reshape(-1) for x in grads])
        if world>1:dist.all_reduce(flat);flat/=world
        if not torch.isfinite(flat).all():raise RuntimeError('nonfinite scene gradient')
        offset=0
        for x in params:
            x.grad=flat[offset:offset+x.numel()].view_as(x).clone();offset+=x.numel()
        norm=torch.nn.utils.clip_grad_norm_(params,1.)
        lr=a.lr*min(step/max(a.warmup_steps,1),1)*.5*(1+np.cos(np.pi*max(step-a.warmup_steps,0)/max(a.steps-a.warmup_steps,1)))
        for g in opt.param_groups:g['lr']=lr
        opt.step()
        values=torch.tensor([loss_value,*metrics.values()],device=device)
        if world>1:dist.all_reduce(values);values/=world
        if rank==0:
            record=dict(step=step,loss=float(values[0]),**dict(zip(metrics,values[1:].tolist())),grad_norm=float(norm),lr=lr,seconds=time.time()-begin,elapsed=time.time()-begun,max_memory_gb=torch.cuda.max_memory_allocated()/1e9)
            with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            if step%a.log_every==0:print(json.dumps(record),flush=True)
            if step%a.save_every==0 or step==a.steps:
                dest=out/f'pair_step_{step:06d}.pt';tmp=dest.with_suffix('.tmp')
                torch.save(dict(model=pair.state_dict(),self_model=self_model.state_dict(),config=cfg,self_config=scfg,optimizer=opt.state_dict(),step=step,scene_training=vars(a)),tmp);tmp.replace(dest)
                print(f'checkpoint={dest}',flush=True)
        if world>1:dist.barrier()
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
