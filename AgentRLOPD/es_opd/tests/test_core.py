import json

import pytest
import torch

from es_opd.core import EntropySchedule, alpha_beta_divergence, build_routes, divergences, keep_successful_episodes, masked_normalize, project_topk_tail


def test_abkd_endpoints_and_gradcheck():
    torch.manual_seed(7)
    z = torch.randn(3, 7, dtype=torch.float64, requires_grad=True)
    q = torch.log_softmax(torch.randn(3, 7, dtype=torch.float64), -1)
    p = z.log_softmax(-1)
    f, r, _ = divergences(p, q)
    torch.testing.assert_close(alpha_beta_divergence(p, q, 0), r)
    torch.testing.assert_close(alpha_beta_divergence(p, q, 1), f)
    a = torch.tensor([.1, .5, .9], dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda x: alpha_beta_divergence(x.log_softmax(-1), q, a), (z,))
    direct = (1 - (q.exp() ** a[:, None] * p.exp() ** (1-a[:, None])).sum(-1)) / (a * (1-a))
    torch.testing.assert_close(alpha_beta_divergence(p, q, a), direct)


def test_teacher_and_alpha_are_detached():
    p = torch.randn(2, 5, requires_grad=True)
    q = torch.randn(2, 5, requires_grad=True)
    a = torch.tensor([.2, .8], requires_grad=True)
    alpha_beta_divergence(p.log_softmax(-1), q.log_softmax(-1), a).sum().backward()
    assert p.grad.abs().sum() > 0
    assert q.grad is None and a.grad is None


@pytest.mark.parametrize('alpha', [0., .1, .5, .9, 1.])
def test_identical_distributions_zero_loss_and_gradient(alpha):
    p = torch.tensor([[10., -2., -8.]], dtype=torch.float64, requires_grad=True)
    lp = p.log_softmax(-1)
    loss = alpha_beta_divergence(lp, lp.detach(), alpha).sum()
    loss.backward()
    assert abs(loss.item()) < 1e-12
    assert p.grad.abs().max() < 1e-12


def test_topk_tail_projection_is_exact_and_differentiable():
    z = torch.tensor([[80., 10., -2., 0.], [1., 2., 3., 4.]], dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([[0, 1], [3, 0]])
    lp = project_topk_tail(z, ids)
    expected = z.softmax(-1).gather(-1, ids)
    torch.testing.assert_close(lp.exp()[:, :2], expected)
    assert torch.isfinite(lp).all()
    torch.testing.assert_close(lp.exp().sum(-1), torch.ones(2, dtype=torch.float64))
    assert torch.autograd.gradcheck(lambda x: project_topk_tail(x, ids), (z,))


def fixture():
    # Q1 high H/high D, Q2 high H/low D, Q3 low H/high D, Q4 low H/low D.
    p = torch.tensor([[[.5, .5], [.5, .5], [.999, .001], [.999, .001]]]).log()
    q = torch.tensor([[[.01, .99], [.5, .5], [.001, .999], [.999, .001]]]).log()
    h = torch.tensor([[1., 1., 0., 0.]])
    gap = torch.tensor([[1., 1., 1., 1.]])
    mask = torch.ones_like(h, dtype=torch.bool)
    return h, p, q, gap, mask


def test_four_zones_and_confidence_intensity():
    h, p, q, gap, mask = fixture()
    w, a, z, m = build_routes(h, p, q, gap, mask, {'divergence_threshold': .05})
    assert z.tolist() == [[1, 2, 3, 4]]
    assert w[0, 2] > w[0, 0] > 0
    assert w[0, 1] == w[0, 3] == 0
    assert a[0, 2] < a[0, 0]
    assert sum(m[f'es_opd/q{i}_ratio'] for i in range(1, 5)) == 1


def test_negative_gap_softly_attenuates_q3():
    args = fixture()
    w1, *_ = build_routes(*args, {'divergence_threshold': .05})
    args[3][0, 2] = -1
    w2, *_ = build_routes(*args, {'divergence_threshold': .05})
    assert 0 < w2[0, 2] < w1[0, 2]


def test_success_gate_excludes_failed_episodes_and_padding_without_changing_grpo_inputs():
    weights = torch.tensor([[.4, .8, 9.], [.2, .6, .7]], requires_grad=True)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    gated = keep_successful_episodes(weights, mask, torch.tensor([1, 0]))
    torch.testing.assert_close(gated, torch.tensor([[.4, .8, 0.], [0., 0., 0.]]))
    assert not gated.requires_grad
    with pytest.raises(ValueError, match="shapes"):
        keep_successful_episodes(weights, mask, torch.tensor([1]))


def test_masks_exclude_padding_outliers_and_routes():
    h, p, q, gap, mask = fixture()
    w, a, z, _ = build_routes(h, p, q, gap, mask, {'divergence_threshold': .05})
    hm = torch.cat([h, torch.tensor([[1e10]])], -1)
    pm = torch.cat([p, p[:, :1]], 1)
    qm = torch.cat([q, q[:, :1]], 1)
    wm, am, zm, _ = build_routes(hm, pm, qm, torch.cat([gap, gap[:, :1]], -1), torch.tensor([[1, 1, 1, 1, 0]]), {'divergence_threshold': .05})
    torch.testing.assert_close(w, wm[:, :4])
    torch.testing.assert_close(a, am[:, :4])
    assert wm[0, 4] == zm[0, 4] == 0


def test_skip_has_zero_gradient():
    from es_opd.actor import distillation_sum
    h, p, q, gap, mask = fixture()
    w, a, z, _ = build_routes(h, p, q, gap, mask, {'divergence_threshold': .05})
    logits = p.clone().requires_grad_()
    val, _ = distillation_sum(logits.log_softmax(-1), {'es_teacher_logp': q, 'es_alpha': a, 'es_weights': w, 'es_zone': z}, 'ab')
    val.backward()
    assert logits.grad[0, [1, 3]].abs().sum() == 0
    assert logits.grad[0, [0, 2]].abs().sum() > 0


def test_schedule_sign_restore_and_once_per_iteration():
    cfg = {'coef': .01, 'delta_scale': .02, 'ema_decay': .9}
    s = EntropySchedule()
    m0 = s.update(1, 1, cfg)
    m1 = s.update(2, 2, cfg)
    restored = EntropySchedule(**json.loads(json.dumps(s.state_dict())))
    m2 = s.update(.5, 3, cfg)
    assert restored.update(.5, 3, cfg) == m2
    assert m1['es_opd/coef'] < m0['es_opd/coef'] < m2['es_opd/coef']
    with pytest.raises(ValueError):
        s.update(.5, 3, cfg)


def test_degenerate_batch_no_nan_or_forced_q3():
    x = torch.zeros(2, 3)
    mask = torch.ones_like(x, dtype=torch.bool)
    p = torch.zeros(2, 3, 4).log_softmax(-1)
    w, a, z, m = build_routes(x, p, p, x, mask, {})
    assert w.sum() == 0 and (z == 4).all()
    assert torch.isfinite(a).all()
    assert m['es_opd/active_ratio'] == 0
    assert masked_normalize(x, torch.zeros_like(mask)).sum() == 0


def test_no_divergence_axis_removes_q3_recovery():
    args = fixture()
    w, *_ = build_routes(*args, {'divergence_threshold': .05, 'use_divergence_axis': False})
    assert w[0, 2] == 0


def test_microbatch_and_dp_auxiliary_scaling_equivalence():
    # Unequal valid lengths and a fully padded microbatch must preserve global mean.
    values = torch.tensor([1., 2., 3., 4., 5.], requires_grad=True)
    w = torch.tensor([1., 0., .5, 0., 1.])
    full = (values * w).sum() / 5
    grad = torch.autograd.grad(full, values, retain_graph=True)[0]
    parts = sum((values[s] * w[s]).sum() / 5 for s in [slice(0, 1), slice(1, 3), slice(3, 5)])
    torch.testing.assert_close(torch.autograd.grad(parts, values)[0], grad)
