from types import SimpleNamespace as NS
from pathlib import Path
import importlib.util
import math
import torch
import numpy as np
from verl import DataProto
from es_opd.actor import compute_distribution, distribution_from_logits, distillation_sum
from webshop_online_props.trainer import OnlineWebshopTrainer as New
base=Path('/gemini/space/fdh/AgentRLOPD')
spec=importlib.util.spec_from_file_location('webshop_online_props.original_teacher',base/'webshop_online_props/trainer.py')
original=importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
original.math=math
class Actor:
    use_fused_kernels=use_ulysses_sp=False
    actor_module=torch.nn.Identity()
    def _forward_micro_batch(self,micro,temperature,calculate_entropy,distribution_config):
        prompt=micro['input_ids'].sum(-1)[:,None]
        labels=micro['responses']
        logits=torch.sin((prompt+labels).float()[:,:,None] + torch.arange(17)/3)
        lp=logits.log_softmax(-1)
        return lp.sum(-1) if calculate_entropy else None,lp.gather(-1,(labels%17).unsqueeze(-1)).squeeze(-1),distribution_from_logits(logits,micro,distribution_config['topk'])
class Group:
    world_size=4
    def __init__(self):self.rows=[]
    def compute_es_distribution(self, data):
        self.rows.append(len(data))
        assert len(data)%self.world_size==0
        data.meta_info['temperature']=1.
        return DataProto.concat([compute_distribution(Actor(),x) for x in data.chunk(4)])
def sample(gates):
    n=len(gates)
    seq=torch.arange(n*14).view(n,14)%11
    mask=torch.ones_like(seq)
    mask[0,-1]=0
    response=mask[:,-4:].clone()
    response[1,1]=0
    return DataProto.from_dict(tensors=dict(input_ids=seq,attention_mask=mask,responses=seq[:,-4:],response_mask=response,old_log_probs=torch.zeros(n,4)),non_tensors=dict(props_gate=np.array(gates),es_padding=np.arange(n)==n-1,props_hint=np.array(['hint'+str(i) for i in range(n)])))
for gates in ([.125,1,0,0,.125,0,0,1],[0]*8,[.125]+[0]*7,[1]*8):
    a,b=sample(gates),sample(gates)
    t=NS(tokenizer=NS(pad_token_id=0,encode=lambda t,add_special_tokens: [1,ord(t[-3])%11]),props_cfg=NS(max_hint_tokens=8,distill_coef=.1),config=NS(data=NS(max_prompt_length=32)),actor_rollout_wg=Group(),es_cfg={'topk':3,'forward_micro_batch_size':1},es_schedule=NS(),global_steps=42)
    old,_=original.OnlineWebshopTrainer._get_training_teacher_log_probs(t,a)
    t.actor_rollout_wg=Group()
    new,_=New._get_training_teacher_log_probs(t,b)
    weights=a.batch['es_weights']
    assert torch.equal(old,new)
    for k in ['es_support','es_teacher_logp']:
        assert torch.equal(a.batch[k][weights>0],b.batch[k][weights>0])
    students=torch.randn(*a.batch['es_teacher_logp'].shape).log_softmax(-1).detach().requires_grad_()
    values=[]
    for x in [a,b]:
        loss,_=distillation_sum(students,x.batch,'fkl')
        values.append((loss,torch.autograd.grad(loss,students)[0]))
    assert all(torch.equal(x,y) for x,y in zip(*values))
    active=int(weights.any(-1).sum())
    assert t.actor_rollout_wg.rows==([4*math.ceil(active/4)] if active else [])
    print('verified',active,'active turns, RPC rows',t.actor_rollout_wg.rows)
