"""Compare the WebShop update paths on identical recorded turns, then restore the checkpoint."""
import hashlib
import importlib.util
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from verl import DataProto
from verl.utils.metric import reduce_metrics
from verl.utils.model import compute_position_id_with_mask
from webshop_online_props.skills import mixed_advantage, opsd_gate
from webshop_online_props.trainer import OnlineWebshopTrainer


def replay_batch(trainer, archived):
    c = archived/'checkpoints'
    examples = []
    for folder in sorted((c/'props_rollouts/iteration_0036').iterdir()):
        skills = json.loads((c/'props/online_skills/iteration_0036'/(folder.name+'.json')).read_text())['skills']
        hint = '\n'.join('- '+s for s in skills)
        arms = [[json.loads(f.read_text()) for f in sorted(folder.glob('*_'+arm+'_*.json'))]
                for arm in ('base','guided')]
        assert [len(arm) for arm in arms] == [4,4]
        successes = [sum(e['success'] for e in arm) for arm in arms]
        gate = opsd_gate(*successes, hint, trainer.props_cfg.opsd_tie_weight)
        penalties = trainer.config.actor_rollout_ref.actor.invalid_action_penalty_coef/10
        rewards = [[float(e['success'])-penalties*sum(not t['format_valid'] for t in e['turns'])
                    for e in arm] for arm in arms]
        guided_coef = float(trainer.props_cfg.guided_coef)
        for i, arm in enumerate(arms):
            for ep,rew in zip(arm,rewards[i],strict=True):
                turns=[t for t in ep['turns'] if t['response_ids']]
                advantage=mixed_advantage(rew,np.mean(rewards[i]),np.mean(rewards),trainer.props_cfg.group_mix)
                for turn in turns:
                    factor=1/(16*4*len(turns))
                    examples.append((turn['prompt_ids'],turn['response_ids'],hint if not i else '',
                        factor*gate if not i else 0.,factor*(guided_coef if i else 1.)/(1+guided_coef),advantage))
    rng=np.random.RandomState(7)
    order=sorted(range(len(examples)),key=lambda i:len(examples[i][0])+len(examples[i][1]))
    chosen=order[-16:]+rng.choice(order[:-16],112,replace=False).tolist()
    rng.shuffle(chosen)
    rows=[examples[i] for i in chosen]
    p,r=trainer.config.data.max_prompt_length,trainer.config.data.max_response_length
    ids=torch.full((len(rows),p+r),trainer.tokenizer.pad_token_id,dtype=torch.long)
    mask=torch.zeros_like(ids)
    for i,(prompt,response,*_) in enumerate(rows):
        assert 0<len(prompt)<=p and 0<len(response)<=r
        ids[i,p-len(prompt):p]=torch.tensor(prompt)
        ids[i,p:p+len(response)]=torch.tensor(response)
        mask[i,p-len(prompt):p+len(response)]=1
    data=DataProto.from_dict(tensors=dict(input_ids=ids,responses=ids[:,p:],attention_mask=mask,
        position_ids=compute_position_id_with_mask(mask),loss_mask=mask.clone(),response_mask=mask[:,p:].clone()),
        non_tensors=dict(es_padding=np.zeros(len(rows),bool),props_hint=np.array([x[2] for x in rows]),
                         props_gate=np.array([x[3] for x in rows]),props_factor=np.array([x[4] for x in rows]),
                         props_adv=np.array([x[5] for x in rows])))
    trainer._balance_batch(data,metrics={})
    data.meta_info['global_token_num']=data.batch['attention_mask'].sum(-1).tolist()
    data.meta_info['multi_turn']=True
    return data


def measured(operation,wg):
    peak=[0.]*4
    wg.probe_memory(True)
    monitor=subprocess.Popen(["nvidia-smi","--query-gpu=index,memory.used",
                              "--format=csv,noheader,nounits","-lms","100"],
                             stdout=subprocess.PIPE,text=True,bufsize=1)
    def poll():
        for line in monitor.stdout:
            if "," in line:
                rank,mib=line.strip().split(",")
                peak[int(rank)]=max(peak[int(rank)],float(mib)/1024)
    thread=threading.Thread(target=poll,daemon=True)
    thread.start()
    before=time.perf_counter()
    try:result=operation()
    finally:
        seconds=time.perf_counter()-before
        monitor.terminate()
        monitor.wait(timeout=5)
        thread.join()
    if min(peak)<=0: raise RuntimeError("Missing GPU memory samples")
    memory=wg.probe_memory(False)
    return result,dict(seconds=seconds,device_gib=peak,allocated_gib=max(x[0] for x in memory))


def run(t,fit):
    attempt=Path(os.environ['PROPS_RUN'])/'attempts'/os.environ['PROPS_ATTEMPT']
    output=attempt/'replay_benchmark.json'
    assert (attempt/'prior_eval_panel.json').read_bytes()==(attempt.parents[1]/'eval_panel.json').read_bytes()
    t.global_steps=0
    t._load_checkpoint()
    data=replay_batch(t,attempt/'superseded')
    print('Replay benchmark: loaded 128 recorded turns, max length',max(data.meta_info['global_token_num']),flush=True)
    wg=t.actor_rollout_wg
    old=wg.compute_log_prob(data)
    old.batch.pop('entropys')
    data=data.union(old)
    data=data.union(t.ref_policy_wg.compute_ref_log_prob(data))
    t._after_advantages(data,{})
    source=Path('/gemini/space/fdh/AgentRLOPD/webshop_online_props/trainer.py')
    spec=importlib.util.spec_from_file_location('webshop_online_props.legacy_trainer',source)
    legacy=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    methods=[legacy.OnlineWebshopTrainer._get_training_teacher_log_probs,OnlineWebshopTrainer._get_training_teacher_log_probs]
    report={'turns':len(data),'max_tokens':max(data.meta_info['global_token_num']),
        'input_sha256':hashlib.sha256(data.batch['input_ids'].numpy().tobytes()).hexdigest(),'variants':{}}
    def save():
        tmp=output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,indent=2)+'\n')
        tmp.replace(output)
    saved=None
    initial_model=None
    initial_lp=None
    results={}
    probe_inputs=data.select(batch_keys=['input_ids','responses','attention_mask','position_ids'],non_tensor_batch_keys=[])[:16]
    checkpoint=str(Path(t.config.trainer.resume_from_path)/'actor')
    for name,micro,prefetch in [('baseline',1,False),('repeat',1,False),('optimized1',1,True),('optimized2',2,True)]:
        print('Replay benchmark:',name,flush=True)
        if name!='baseline': wg.load_checkpoint(checkpoint,del_local_after_load=False)
        wg.set_replay_batching(micro,prefetch)
        state = list(wg.probe_state())
        before = wg.compute_log_prob(probe_inputs).batch["old_log_probs"]
        if initial_lp is None:
            initial_model, initial_lp = state, before.clone()
        pre_diff = (initial_lp - before).abs().mean().item()
        print("Replay start-state", name, state == initial_model, pre_diff,flush=True)
        batch=DataProto(batch=data.batch.clone(),non_tensor_batch=data.non_tensor_batch.copy(),meta_info=dict(data.meta_info))
        (lp,_),teacher_stats=measured(lambda:methods[int(prefetch)](t,batch),wg)
        batch.batch['teacher_log_probs']=lp
        active=batch.batch['es_weights']>0
        targets=(lp[active],batch.batch['es_support'][active],batch.batch['es_teacher_logp'][active])
        if saved is None:saved=targets
        else:
            torch.testing.assert_close(targets[0],saved[0],rtol=2e-5,atol=2e-5)
            torch.testing.assert_close(targets[1],saved[1],rtol=0,atol=0)
            torch.testing.assert_close(targets[2],saved[2],rtol=2e-5,atol=2e-5)
        outcome,actor_stats=measured(lambda:wg.update_actor(batch),wg)
        raw=outcome.meta_info['metrics']
        metrics=reduce_metrics(raw)
        post=wg.compute_log_prob(probe_inputs).batch['old_log_probs'][probe_inputs.batch['attention_mask'][:,-data.batch['responses'].shape[-1]:].bool()]
        assert torch.isfinite(post).all()
        grad=float(metrics['actor/grad_norm'])
        aux=float(metrics['es_opd/aux_loss_per_minibatch'])
        assert np.isfinite(grad) and np.isfinite(aux)
        if name=='baseline': base_post=post; base_grad=grad; base_aux=aux
        if name=='repeat':
            warm_post=post.clone()
            warm_state=state.copy()
            warm_pre=before.clone()
        diff=(post-base_post).abs()
        warm_diff=(post-warm_post).abs() if name!='baseline' else diff
        results[name]={'teacher':teacher_stats,'actor':actor_stats,'active_turns':int(active.any(-1).sum()),
            'start_state_matches': state == initial_model, 'before_mean_abs_diff': pre_diff,
            'start_digest':state,'matches_repeat_state':name=='baseline' or state==warm_state,
            'before_diff_vs_repeat':0. if name=='baseline' else float((before-warm_pre).abs().mean()),
            'post_diff_vs_repeat':float(warm_diff.mean()), 'post_max_vs_repeat':float(warm_diff.max()),
            'grad_norm':grad,'aux_loss':aux,'post_logp_mean_abs_diff':float(diff.mean()),
            'post_logp_max_abs_diff':float(diff.max()),'buffer_mib':float(metrics.get('actor/prefetch_buffer_mib',0))}
        report['variants'][name]=results[name]
        print('Replay result:',name,json.dumps(results[name]),flush=True)
        save()
        del batch,targets,outcome
    reference=results['repeat']
    # Production never inherits a benchmark optimizer step. Make the same
    # loader restore and verify the initial model and optimizer before training.
    def consistent(v):
        return (v['start_state_matches'] and v['before_mean_abs_diff']<=1e-5 and
                abs(v['grad_norm']-base_grad)<=max(1e-5,abs(base_grad)*.03) and
                abs(v['aux_loss']-base_aux)<=max(2e-5,abs(base_aux)*.03) and
                v['post_logp_mean_abs_diff']<=.01)
    one,two=results['optimized1'],results['optimized2']
    reference_stable=consistent(reference)
    def matches_warm_baseline(v):
        return (v['matches_repeat_state'] and v['before_diff_vs_repeat']<=1e-5 and
                abs(v['grad_norm']-reference['grad_norm'])<=max(1e-5,abs(reference['grad_norm'])*.03) and
                abs(v['aux_loss']-reference['aux_loss'])<=max(2e-5,abs(reference['aux_loss'])*.03) and
                v['post_diff_vs_repeat']<=.01)
    stage=matches_warm_baseline(one)
    chosen=2 if (stage and matches_warm_baseline(two) and max(two['actor']['device_gib'])<=36 and
                 two['actor']['seconds']<.97*one['actor']['seconds']) else 1
    report['selected_microbatch']=chosen
    report['selected_prefetch']=stage
    report['repeat_within_tolerance']=reference_stable
    report['optimized1_matches_warm_baseline']=stage
    report['optimized2_matches_warm_baseline']=matches_warm_baseline(two)
    save()
    # Preserve the last assignment on the driver and in all actor workers.
    wg.set_replay_batching(chosen,stage)
    t.config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=chosen
    t.config.actor_rollout_ref.actor.prefetch_minibatches=stage
    OmegaConf.save(t.config,attempt/'resolved.yaml',resolve=True)
    print('Replay finished; production choice',chosen,stage,flush=True)
    # Run with newly created workers after the probe to discard all test state.
    return None
