"""Scientific controls only; randomized tensors are never study results."""
import numpy as np
import pytest
import torch

from analysis.alfworld_mechanism.weights import difference, reconstruct
from analysis.alfworld_mechanism.inference import patch_last, rollback, sequence_logp, coarse_fkl_descent
from analysis.alfworld_mechanism.report import linear_cka


def tiny_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(17)
    cfg=Qwen3Config(vocab_size=151,hidden_size=32,intermediate_size=48,num_hidden_layers=3,num_attention_heads=4,
        num_key_value_heads=2,head_dim=8,max_position_embeddings=256,tie_word_embeddings=True)
    return Qwen3ForCausalLM(cfg).eval()


def test_fp32_delta_not_lost_to_bfloat16():
    a=torch.ones(7,3);b=a+1e-5
    assert torch.equal(a.bfloat16(),b.bfloat16())
    merged,record=reconstruct([{'x':b},{'x':b.clone()}],'x',tuple(b.shape))
    assert difference(a,merged)['update_energy']>0
    assert torch.equal(merged,b)
    with pytest.raises(ValueError,match='Inconsistent'):
        reconstruct([{'x':b},{'x':a}],'x',tuple(b.shape))
    with pytest.raises(ValueError,match='Unannotated'):
        reconstruct([{'x':b[:3]}],'x',tuple(b.shape))


def test_causal_continuation_scores_match_full_logits():
    model=tiny_model();prefix=[2,4,9,13];continuation=[7,8,11]
    value=sequence_logp(model,prefix,continuation)
    with torch.no_grad():
        logits=model(torch.tensor([prefix+continuation[:-1]]),use_cache=False).logits
        expected=logits[0,len(prefix)-1:len(prefix)+len(continuation)-1].log_softmax(-1)
        expected=expected[torch.arange(3),continuation].sum()
    assert value['sum_logp']==pytest.approx(float(expected),abs=1e-6)


def test_self_patch_and_rollback_restore_exact_function():
    model=tiny_model();x=torch.tensor([[2,4,8,11,13]])
    layer=model.model.layers[1];cache={}
    def hook(_m,_i,o):
        h=o[0] if isinstance(o,tuple) else o;cache['last']=h[0,2].detach().clone()
    handle=layer.register_forward_hook(hook)
    with torch.no_grad():before=model(x,use_cache=False).logits.clone()
    handle.remove()
    with patch_last(layer,2,cache['last']):
        with torch.no_grad():same=model(x,use_cache=False).logits
    assert torch.equal(before,same)
    with patch_last(layer,2,torch.zeros_like(cache['last'])):
        with torch.no_grad():changed=model(x,use_cache=False).logits
    assert not torch.equal(before,changed)
    original={k:v.detach().clone() for k,v in layer.mlp.named_parameters()}
    with pytest.raises(RuntimeError,match='intentional'):
        with rollback(layer.mlp,{k:torch.zeros_like(v) for k,v in original.items()}):raise RuntimeError('intentional')
    assert all(torch.equal(v,original[k]) for k,v in layer.mlp.named_parameters())
    with torch.no_grad():after=model(x,use_cache=False).logits
    assert torch.equal(before,after)


def test_coarse_fkl_derivative_for_head_and_tail():
    from es_opd.core import project_topk_tail
    torch.manual_seed(19);p=torch.randn(17,requires_grad=True);q=torch.randn(17)
    support=q.topk(5).indices[None]
    pl=project_topk_tail(p[None],support);ql=project_topk_tail(q[None],support)
    loss=(ql.exp()*(ql-pl)).sum();loss.backward()
    measured=coarse_fkl_descent(p.detach(),q,list(range(17)),k=5)
    for i in range(17):
        assert measured['watches'][str(i)]['negative_logit_derivative']==pytest.approx(-float(p.grad[i]),abs=1e-7)


def test_cka_invariant_to_orthogonal_basis_and_translation():
    rng=np.random.default_rng(20);x=rng.normal(size=(12,8));q=np.linalg.qr(rng.normal(size=(8,8)))[0]
    assert linear_cka(x,x@q+3)==pytest.approx(1.,abs=1e-12)


def test_end_to_end_probe_artifacts_and_diagnostic_backward(tmp_path,monkeypatch):
    from analysis.alfworld_mechanism import inference as inf
    from analysis.alfworld_mechanism.common import read
    model=tiny_model();model.requires_grad_(False)
    class TinyTokenizer:
        def encode(self,text,add_special_tokens=False):return [1+ord(c)%140 for c in text]
        def decode(self,ids,skip_special_tokens=False):return str(ids)
        def apply_chat_template(self,messages,**kwargs):return self.encode(messages[0]['content'])
    tok=TinyTokenizer();monkeypatch.setattr(inf,'watch_ids',lambda _tok:[1,3,5])
    monkeypatch.setattr(inf,'exact_skills',lambda game:'Grab When Seen. Secure Exact Target First.')
    pair=dict(id=0,game='test',candidates=['open box 1','put apple 1 in/on box 1'],subgoal='Place held apple 1 in box 1.',
        states={s:dict(observation='The box is '+s,admissible_actions=['open box 1'] if s=='closed' else ['put apple 1 in/on box 1']) for s in ('closed','open')})
    base={'1.mlp':{k:.9*v.detach().clone() for k,v in model.model.layers[1].mlp.named_parameters()}}
    original={k:v.detach().clone() for k,v in model.state_dict().items()}
    inf.run_probes(model,tok,'HD',[pair],tmp_path,[dict(layer=1,module='mlp',role='weight_top')],base)
    inf.parameter_gradients(model,tok,[pair],tmp_path)
    inf.skill_language_probes(model,tok,[pair],tmp_path)
    assert len(read(tmp_path/'probes.json'))==6
    assert read(tmp_path/'parameter_gradient_norms.json')['rows'][0]['groups']
    assert all(torch.equal(v,original[k]) for k,v in model.state_dict().items())
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())


@pytest.mark.parametrize('placement',['move apple 1 to box 1','put apple 1 in/on box 1'])
def test_legal_state_construction_replays_both_states(monkeypatch,placement):
    from analysis.alfworld_mechanism import states
    class Sim:
        def __init__(self):self.open=False;self.held=False;self.closed=False
        def info(self):
            actions=['go to box 1']
            if self.open:
                actions+=['close box 1', placement if self.held else 'take apple 1 from box 1']
            else:actions+=['open box 1']
            return {'admissible_commands':[actions]}
        def step(self,actions):
            a=actions[0]
            if a=='open box 1':self.open=True
            elif a=='close box 1':self.open=False
            elif a=='take apple 1 from box 1':self.held=True
            return ['open' if self.open else 'closed'],[0],[False],self.info()
        def close(self):self.closed=True
    opened=[]
    def op(factory,game,seed):
        env=Sim();opened.append(env);return env,'start',env.info()
    monkeypatch.setattr(states,'open_game',op)
    pair=states.make_pair(None,'example',1000)
    assert pair['states']['closed']['observation']=='closed'
    assert pair['states']['open']['observation']=='open'
    assert pair['candidates'][1]==placement
    assert placement not in pair['states']['closed']['admissible_actions']
    assert placement in pair['states']['open']['admissible_actions']
    assert all(e.closed for e in opened)


def test_placement_selection_is_exact_and_never_invents_legal_commands():
    from analysis.alfworld_mechanism.states import placement_commands
    pool=['move apple 1 to box 1','move apple 11 to box 1','move apple 1 to mailbox 1','move apple 1 to box 11']
    assert placement_commands(pool,'apple 1','box 1')==['move apple 1 to box 1']
    assert placement_commands(pool,'apple 2','box 1')==[]
    assert placement_commands(['put apple 1 into box 1'],'apple 1','box 1')==['put apple 1 into box 1']


def test_pair_failure_keeps_stage_and_actual_command_evidence(monkeypatch):
    from analysis.alfworld_mechanism import states
    class NoObject:
        def info(self):return {'admissible_commands':[['go to box 1','open box 1','close box 1']]}
        def step(self,actions):return ['The box is empty'],[0],[False],self.info()
        def close(self):pass
    def op(*args):
        env=NoObject();return env,'start',env.info()
    monkeypatch.setattr(states,'open_game',op)
    with pytest.raises(states.PairConstructionError) as result:states.make_pair(None,'example',1000)
    assert result.value.attempts[0]['reason']=='no_take_from_this_container'
    assert result.value.attempts[0]['trace']==['go to box 1','open box 1']
