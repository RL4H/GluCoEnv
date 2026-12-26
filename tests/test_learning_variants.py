"""Numerical and isolation checks for each training-only variant."""
from copy import deepcopy


import pytest
import torch
from torch.testing import assert_close
from glucoenv.learning.candidates import CrossQSACAgent
from glucoenv.learning.ppo import PPOAgent
from glucoenv.learning.task import normalize_observation
from glucoenv.env.core import setup_sensor
from glucoenv.learning.variants import (MonitoredCrossQ, SimplePolicyAgent, LagrangianAgent, spo_objective,
                    public_costs, projected_dual, penalized_advantages, SENSOR_MIN, SENSOR_MAX)

PPO_KW = dict(obs_shape=(12,2), encoder='mlp', hidden=16, epochs=2, minibatch_size=16)
COST_KW = dict(dual_step=.01, budgets=[.025,.01])


def rollout(agent):
    obs = torch.randn(6, 8, 12, 2).clamp(-1,1)
    following = torch.randn(6, 8, 12, 2).clamp(-1,1)
    done = torch.zeros(6,8,1, dtype=torch.bool)
    done[2,0] = done[4,7] = True
    data = agent.collect(obs.flatten(0,1))
    return dict(obs=obs, next_obs=following, terminated=done, rewards=torch.rand(6,8,1),
                actions=data['action'].view(6,8,1), raw_actions=data['raw_action'].view(6,8,1),
                old_log_probs=data['log_prob'].view(6,8,1), values=data['value'].view(6,8,1),
                next_values=agent.value(following.flatten(0,1)).view(6,8,1))


def assert_identical(t1,t2):
    if isinstance(t1, dict):
        assert t1.keys() == t2.keys()
        for k in t1:
            assert_identical(t1[k], t2[k])
    elif isinstance(t1, (list,tuple)):
        assert len(t1) == len(t2)
        for x,y in zip(t1,t2):
            assert_identical(x,y)
    elif isinstance(t1,torch.Tensor):
        assert_close(t1,t2,rtol=0,atol=0)
    else:
        assert t1==t2


@pytest.mark.parametrize('epsilon', [.1,.2,.3])
def test_spo_derivative_and_boundary(epsilon):
    r = torch.tensor([.31,.94,1.,1.1,1.7],dtype=torch.float64,requires_grad=True)
    adv = torch.tensor([-2.,2.,0.,-1.,.5],dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda x:spo_objective(x,adv,epsilon),r)
    derivative, = torch.autograd.grad(spo_objective(r,adv,epsilon).sum(), r)
    assert_close(derivative, adv - adv.abs() / epsilon * (r - 1))
    assert derivative[0] > 0 and derivative[-1] < 0
    best = (1. + epsilon*adv.sign()).requires_grad_()
    assert_close(torch.autograd.grad(spo_objective(best,adv,epsilon).sum(),best)[0], torch.zeros_like(best))


def test_spo_actor_only():
    torch.manual_seed(715)
    base = PPOAgent(**PPO_KW)
    torch.manual_seed(715)
    spo = SimplePolicyAgent(**PPO_KW,epsilon=.2)
    assert_identical(base.state_dict(),spo.state_dict())
    batch = rollout(base)
    rng = torch.get_rng_state()
    base.update(batch)
    torch.set_rng_state(rng)
    spo.update(batch)
    for key in ('critic','critic_optimizer','config'):
        assert_identical(base.state_dict()[key],spo.state_dict()[key])
    assert not torch.equal(base.actor.mean.weight,spo.actor.mean.weight)


def test_public_cost_definition_and_independent_duals():
    sensor = setup_sensor('GuardianRT', 5, 'cpu', seed=13)
    assert sensor.min().item() == SENSOR_MIN and sensor.max().item() == SENSOR_MAX
    raw = torch.zeros(5,12,2)
    raw[:,-1,0] = torch.tensor([39.,53.99,54.,54.01,600.])
    normalized = normalize_observation(raw,sensor.min(),sensor.max())
    flags = torch.tensor([False,True,True,False,True]).view(-1,1)
    assert public_costs(normalized,flags).tolist() == [[1,0],[1,1],[0,1],[0,0],[0,1]]
    # Perturb all earlier CGM and insulin history, preserving latest CGM.
    normalized[:,:-1,:] = 1.
    normalized[:,-1,1] = -1.
    assert public_costs(normalized,flags).tolist() == [[1,0],[1,1],[0,1],[0,0],[0,1]]
    new,errors = projected_dual(torch.tensor([.001,.01]),torch.tensor([0.,.1]),torch.tensor([.2,.05]),.01)
    assert_close(errors,torch.tensor([-1.,1.]))
    assert_close(new,torch.tensor([0.,.02]))
    new,_ = projected_dual(torch.zeros(2),torch.tensor([1/20480,0.]),torch.zeros(2), .1)
    assert_close(new, torch.tensor([.1,0.]))


def test_lagrangian_gradient():
    rewards = torch.tensor([[1.],[1.],[1.]], dtype=torch.float64)
    costs = torch.tensor([[3.,0.],[0.,4.],[0.,0.]],dtype=torch.float64)
    dual = torch.tensor([.6,.3],dtype=torch.float64)
    adv = penalized_advantages(rewards,costs,dual)
    ratios = torch.ones_like(rewards, requires_grad=True)
    a = LagrangianAgent(**PPO_KW, **COST_KW)
    fun = lambda r:a._actor_objective(r,adv).sum()
    assert torch.autograd.gradcheck(fun, ratios)
    grad, = torch.autograd.grad(fun(ratios),ratios)
    assert_close(grad, (rewards - costs@dual[:,None])/1.9)
    assert grad[0] < 0 and grad[1] < 0 and grad[2] > 0
    assert_close(penalized_advantages(rewards,costs,0*dual),rewards)


def test_zero_dual_preserves_ppo_stream():
    torch.manual_seed(991)
    base = PPOAgent(**PPO_KW)
    batch = rollout(base)
    torch.manual_seed(991)
    lag = LagrangianAgent(**PPO_KW,dual_step=.001,budgets=[1.,1.])
    state = torch.get_rng_state()
    base.update(batch)
    rng = torch.get_rng_state()
    torch.set_rng_state(state)
    lag.update(batch)
    assert_close(lag.dual,torch.zeros(2))
    assert torch.equal(rng,torch.get_rng_state())
    for key in ('actor','critic','actor_optimizer','critic_optimizer'):
        assert_identical(base.state_dict()[key],lag.state_dict()[key])


@pytest.mark.parametrize('cls,variant',[(SimplePolicyAgent,dict(epsilon=.3)),(LagrangianAgent,COST_KW)])
def test_ppo_continuation(cls,variant):
    torch.manual_seed(455)
    agent = cls(**PPO_KW,**variant)
    metrics = agent.update(rollout(agent))
    if cls == LagrangianAgent:
        assert metrics['reset_dual']>0
        assert (agent.cost_values[1].head.weight != 0).any()
    snap = agent.checkpoint_state()
    restored = cls(**PPO_KW,**variant)
    restored.load_checkpoint_state(snap)
    batch = rollout(agent)
    rng = torch.get_rng_state()
    update = agent.update(batch)
    torch.set_rng_state(rng)
    assert_identical(update, restored.update(batch))
    assert_identical(agent.checkpoint_state(),restored.checkpoint_state())
    bad = deepcopy(snap)
    bad['campaign_variant']['source']='changed'
    with pytest.raises(ValueError):
        restored.load_checkpoint_state(bad)


def replay():
    return dict(obs=torch.randn(32,12,2),actions=torch.rand(32,1)*2-1,rewards=torch.randn(32,1),
                next_obs=torch.randn(32,12,2), terminated=torch.rand(32,1)>.8)


@pytest.mark.parametrize('wn',[True,False])
@pytest.mark.parametrize('scale',[.5,1.])
def test_crossq_projection_steps_and_resume(wn,scale):
    torch.manual_seed(752)
    base = CrossQSACAgent(obs_shape=(12,2),hidden=32)
    torch.manual_seed(752)
    args = dict(obs_shape=(12,2),hidden=32,weight_normalization=wn,actor_lr_scale=scale)
    agent = MonitoredCrossQ(**args)
    assert agent.actor_optimizer.param_groups[0]['lr']==.0003*scale
    assert agent.critic_optimizer.param_groups[0]['lr']==agent.alpha_optimizer.param_groups[0]['lr']==.0003
    batch = replay()
    state = torch.get_rng_state()
    base_stats = base.update(batch)
    torch.set_rng_state(state)
    stats = agent.update(batch)
    for key in ('q1','q2','target_q','policy_q_absmax','sample_sat_high','deterministic_sat_low','hidden_norm_sum'):
        assert key in stats and torch.isfinite(stats[key])
    if not wn and scale == 1:
        assert_identical(base.state_dict(),agent.state_dict())
        assert_identical(base_stats, {k:stats[k] for k in base_stats})
    for bq,aq in zip((base.critic.q1,base.critic.q2),(agent.critic.q1,agent.critic.q2)):
        assert_identical(bq[-1].state_dict(),aq[-1].state_dict())
        for i in (1,4):
            expected = bq[i].weight
            if wn:
                expected = expected / expected.norm(dim=1,keepdim=True)
                assert_close(aq[i].weight.norm(dim=1),torch.ones(32))
            assert_close(aq[i].weight,expected)
            assert_close(aq[i].bias,bq[i].bias)
            assert torch.isfinite(aq[i].weight.grad).all() and aq[i].weight.grad.norm() > 0
    copy = MonitoredCrossQ(**args)
    copy.load_checkpoint_state(agent.checkpoint_state())
    state = torch.get_rng_state()
    stats = agent.update(batch)
    torch.set_rng_state(state)
    assert_identical(stats, copy.update(batch))
    assert_identical(agent.checkpoint_state(),copy.checkpoint_state())


def test_cspo_gradient_and_sensitivity():
    from glucoenv.learning.variants import SensitiveAgent, _Advantages, cspo_surrogate
    r = torch.ones(3,1,dtype=torch.float64,requires_grad=True)
    adv = _Advantages(*(v[:,None].double() for v in torch.eye(3)))
    dual = torch.tensor([.1,.2],dtype=torch.float64)
    errors = torch.tensor([-.2,.3],dtype=torch.float64)
    weights = torch.tensor([2.,5.],dtype=torch.float64)
    fun=lambda x:cspo_surrogate(x,adv,dual,errors,weights,.2,.01)
    assert torch.autograd.gradcheck(fun,r)
    grad,=torch.autograd.grad(fun(r),r)
    expected=torch.tensor([1.,-.1,-.2-.01*5*.3],dtype=torch.float64) / (3*1.3)
    assert_close(grad[:,0],expected)
    torch.manual_seed(88)
    agent=SensitiveAgent(**PPO_KW,**COST_KW,coefficient=.01)
    for i in range(3):
        old=agent.sensitivity.clone()
        metrics=agent.update(rollout(agent))
        assert not agent.sensitivity.requires_grad
        for k,key in enumerate(('cgm54','reset')):
            w=(metrics[key+'_cost_grad_sq']+1e-8).reciprocal().clamp(.01,10.)
            assert_close(agent.sensitivity[k],.9*old[k]+.1*w if i else w)
    test_ppo_continuation(SensitiveAgent,dict(COST_KW,coefficient=.01))
