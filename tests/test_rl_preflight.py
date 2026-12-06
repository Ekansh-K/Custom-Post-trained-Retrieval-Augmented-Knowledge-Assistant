import math
import pytest
import torch
from posttrain.rl.rl_preflight import reward_plan
from posttrain.rl.trajectory import clipped_loss


def test_outcome_group_rewards_and_advantages_do_not_add_format_credit():
    def e(em,f1):return {'id':'a','em':em,'f1':f1,'trajectory':{'input_ids':[1,2,3],'action_mask':[0,0,1]}}
    rows=reward_plan([{'id':'a','episodes':[e(1,1),e(0,.8),e(0,0),e(0,.8)]}])
    assert rows[0]['rewards']==[1,0,0,0] and rows[1]['rewards']==[1,.8,0,.8]
    assert abs(sum(rows[0]['advantages']))<1e-7 and rows[1]['advantages'][1]>0
    with pytest.raises(ValueError,match='variable'):reward_plan([{'id':'a','episodes':[e(0,0),e(0,0)]}])


def test_clipped_loss_uses_detached_ordinary_reference_and_observation_mask():
    current=torch.tensor([-.3,-.6],requires_grad=True);old=current.detach().clone();ref=old.clone()
    loss,kl=clipped_loss(current,old,ref,1.2,clip=.2,beta=.01);loss.backward()
    assert kl==0 and torch.allclose(current.grad,torch.tensor([-.6,-.6]))
    new=current.detach()+.05;_,kl=clipped_loss(new,old,ref,1.2,clip=.2,beta=.01)
    assert math.isclose(float(kl),math.exp(-.05)+.05-1,abs_tol=1e-7)
    with pytest.raises(ValueError,match='same sampled tokens'):clipped_loss(current,old[:1],ref,1,clip=.2,beta=.01)


def test_clipping_and_reference_kl_have_the_expected_gradient():
    old=torch.tensor([-1.]);ref=old.clone()
    current=(old+math.log(1.5)).requires_grad_()
    loss,_=clipped_loss(current,old,ref,1.,clip=.2,beta=0.);loss.backward()
    assert current.grad.item()==0
    current=(old+math.log(.5)).requires_grad_()
    loss,_=clipped_loss(current,old,ref,-1.,clip=.2,beta=0.);loss.backward()
    assert current.grad.item()==0
    current=(old+.1).requires_grad_()
    loss,_=clipped_loss(current,old,ref,0.,clip=.2,beta=.01);loss.backward()
    assert math.isclose(current.grad.item(),.01*(1-math.exp(-.1)),abs_tol=1e-8)
    assert ref.grad is None
