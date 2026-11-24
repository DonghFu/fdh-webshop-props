"""CPU scientific-contract tests; these do NOT claim distributed GPU readiness."""
import math
import pytest
import torch
from es_opd.feedback_space import (action_mean_entropy,matched_observation_feedback,
    relative_soar_weights,observation_belief_revision,supervision_allocation,
    weighted_turn_mean,observation_clipped_loss,build_observation_sequence,matched_replay_prefixes)


def test_paper_entropy_is_length_invariant_and_masks_reasoning():
    h=torch.tensor([[.3,.5,100.,0.],[.3,.5,.3,.5]])
    v,k=action_mean_entropy(h,torch.tensor([[1,1,0,0],[1,1,1,1]]))
    torch.testing.assert_close(v,torch.tensor([.4,.4]));assert k.all()
    w=relative_soar_weights(v,['episode','episode'],k)
    torch.testing.assert_close(w,torch.tensor([.5,.5]))


def test_soar_relative_weight_is_episode_specific_and_safe_at_one_turn():
    x=torch.tensor([1.,3.,100.]);known=torch.ones(3,dtype=torch.bool)
    w=relative_soar_weights(x,['a','a','b'],known)
    assert w[0]>.5>w[1];assert w[2]==.5


def test_f_is_a_matched_residual_not_teacher_student_gap():
    full=torch.tensor([[-1.,-2.],[-3.,-4.]],requires_grad=True)
    null=torch.tensor([[-1.,-2.],[-2.,-3.]],requires_grad=True)
    r=matched_observation_feedback(full,null,torch.ones(2,2),torch.tensor([True,True]),1.)
    assert r['f'][0]==0 and r['f'][1]<0
    assert not r['f'].requires_grad and full.grad is None and null.grad is None


def test_unknown_feedback_is_not_neutral_evidence():
    a=torch.zeros(2,2)
    r=matched_observation_feedback(a,a,torch.tensor([[1,1],[0,0]]),torch.tensor([False,True]),1.)
    assert not r['known'].any()
    gates=supervision_allocation(*[torch.tensor([.4,.4]) for _ in range(2)],r['f'],r['known'],
      torch.ones(2),torch.ones(2),torch.ones(2),torch.ones(2,dtype=torch.bool))
    assert (gates['observation']==0).all()
    assert gates['requires_base_teacher_fallback'].all()


def test_belief_forgetting_is_not_attributed_to_new_observation():
    r=observation_belief_revision(torch.tensor([2.,0.]),torch.tensor([True,True]),scale=1.,gamma=.5)
    assert r['observation_revision'][0]>0
    assert r['observation_revision'][1]==0
    assert r['forgetting_revision'][1]<0
    unknown=observation_belief_revision(torch.tensor([2.,float('nan')]),torch.tensor([True,False]),scale=1.)
    assert unknown['after'][1]==unknown['after'][0] and not unknown['known'][1]


def test_negative_feedback_can_teach_observation_without_negative_lm_loss():
    args=[torch.tensor([.2,.2]),torch.tensor([.8,.8]),torch.tensor([-.7,.7]),torch.tensor([True,True]),
          torch.ones(2),torch.ones(2),torch.ones(2),torch.ones(2,dtype=torch.bool)]
    r=supervision_allocation(*args)
    assert r['observation'][0]>0
    assert r['observation'][1]>0
    assert r['kd'][0]>r['kd'][1]
    assert ((r['kd']+r['observation'])<1).all()


def test_transport_failure_disables_observation_while_true_error_need_not():
    r=supervision_allocation(torch.zeros(2),torch.ones(2),torch.ones(2),torch.ones(2,dtype=torch.bool),
        torch.tensor([0.,1.]),torch.ones(2),torch.ones(2),torch.ones(2,dtype=torch.bool))
    assert r['observation'][0]==0 and r['observation'][1]>0


def test_contradictory_observation_can_expose_a_shared_low_h_low_d_error():
    r=supervision_allocation(torch.zeros(2),torch.zeros(2),torch.tensor([-1.,0.]),
        torch.ones(2,dtype=torch.bool),torch.ones(2),torch.ones(2),torch.ones(2),torch.ones(2,dtype=torch.bool))
    assert r['kd'][0]>0 and r['observation'][0]>0
    assert r['kd'][1]==0 and r['observation'][1]==0


def test_soft_gate_does_not_cancel_in_weight_sum_normalizer_and_padding_is_excluded():
    loss=torch.tensor([[2.,2.],[4.,0.],[100.,100.]],requires_grad=True)
    mask=torch.tensor([[1,1],[1,0],[1,1]])
    real=torch.tensor([True,True,False]);g=torch.tensor([.2,.2,100.],requires_grad=True)
    result=weighted_turn_mean(loss,mask,g,real)
    assert float(result.detach())==pytest.approx(.6)
    result.backward();assert g.grad is None
    assert loss.grad[2].abs().sum()==0 and loss.grad[1,1]==0


def test_observation_clip_uses_only_environment_targets_and_frozen_old_scores():
    x=torch.zeros(1,4,requires_grad=True);old=torch.zeros_like(x,requires_grad=True)
    mask=torch.tensor([[0,0,1,1]]);gate=torch.tensor([.1],requires_grad=True)
    loss=observation_clipped_loss(x,old,mask,gate,torch.tensor([True]));loss.backward()
    assert x.grad[0,:2].abs().sum()==0 and (x.grad[0,2:]<0).all()
    assert old.grad is None and gate.grad is None
    clipped=torch.full((1,4),math.log(1.5),requires_grad=True)
    observation_clipped_loss(clipped,old,mask,gate,torch.tensor([True])).backward()
    assert clipped.grad.abs().sum()==0


def test_zero_observation_budget_is_exact_differentiable_zero():
    x=torch.randn(2,4,requires_grad=True)
    loss=observation_clipped_loss(x,x.detach(),torch.ones_like(x),torch.zeros(2),torch.ones(2,dtype=torch.bool))
    loss.backward();assert loss==0 and x.grad.abs().sum()==0


def test_aux_sequence_preserves_action_ids_and_never_trains_prompt_or_wrapper():
    r=build_observation_sequence([1,2,3],[4,5],[6],[7,8],max_length=8,
                                selected_observation_mask=[True,False])
    assert r.input_ids==(1,2,3,4,5,6,7,8)
    assert r.observation_mask==(False,False,False,False,False,False,True,False)
    with pytest.raises(ValueError,match='budget'):
        build_observation_sequence([1,2,3],[4,5],[6],[7,8],max_length=7)


def test_replay_controls_length_positions_and_causal_history():
    full,null=matched_replay_prefixes([1,2,3],[9,9],[4,5,6],7,[8],forbidden_fill_ids=[0,10])
    assert len(full)==len(null) and full[-3:]==null[-3:]==(1,2,3)
    assert full[:2]==null[:2] and full[5:]==null[5:]
    assert full[2:5]==(4,5,6) and null[2:5]==(7,7,7)
    with pytest.raises(ValueError,match='padding'):
        matched_replay_prefixes([1],[2],[3],0,[],forbidden_fill_ids=[0])


def test_actual_causal_shift_and_loss_gradient_target_previous_position():
    from es_opd.feedback_space import causal_observation_logprobs
    seq=build_observation_sequence([1],[2],[3],[4],max_length=4)
    ids=torch.tensor([seq.input_ids]);mask=torch.tensor([seq.observation_mask])
    logits=torch.zeros(1,4,5,requires_grad=True)
    lp,shifted=causal_observation_logprobs(logits,ids,mask)
    old=lp.detach().clone()
    loss=observation_clipped_loss(lp,old,shifted,torch.ones(1),torch.tensor([True]))
    loss.backward()
    assert logits.grad[0,:2].abs().sum()==0
    assert logits.grad[0,2,4]<0  # Header position predicts the first observation.
    assert logits.grad[0,3].abs().sum()==0


def test_corrupt_unselected_padding_does_not_change_a_real_turn_loss():
    x=torch.tensor([[2.,2.],[float('nan'),float('nan')]],requires_grad=True)
    v=weighted_turn_mean(x,torch.ones_like(x),torch.tensor([.5,float('nan')]),torch.tensor([True,False]))
    assert float(v.detach())==1.;v.backward();assert x.grad[1].abs().sum()==0
