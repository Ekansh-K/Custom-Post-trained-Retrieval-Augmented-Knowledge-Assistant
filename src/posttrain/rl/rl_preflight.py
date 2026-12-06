"""Bounded sampled-action GRPO mechanics, with an ordinary-SFT reference."""
import math
import torch
from posttrain.rl.training_preflight import selected_action_scores,gradient_report,action_positions
from posttrain.rl.trajectory import clipped_loss,group_advantages


def reward_plan(groups):
    """Keep question groups separate and use only original outcome rewards."""
    if not groups or len({g['id'] for g in groups})!=len(groups):raise ValueError('Require distinct sampled question groups')
    records=[]
    for group in groups:
        episodes=group['episodes']
        if len(episodes)<2 or any(e['id']!=group['id'] for e in episodes):raise ValueError('Invalid sampled group membership')
        for metric in ['em','f1']:
            values=[e[metric] for e in episodes]
            if not all(math.isfinite(v) and 0<=v<=1 for v in values):raise ValueError('Invalid outcome reward')
            advantages=group_advantages(values)
            if not any(abs(a)>1e-8 for a in advantages):raise ValueError('Mechanics probe requires a variable reward group')
            records.append({'id':group['id'],'metric':metric,'rewards':values,'advantages':advantages})
        for episode in episodes:action_positions(episode['trajectory'])
    return records


def action_values(model,groups):
    """Cache detached probabilities using the same forward mode as the update."""
    rows=[];model.train()
    with torch.enable_grad():
        for group in groups:
            values=[]
            for episode in group['episodes']:
                with torch.autocast('cuda',dtype=torch.float16,enabled=torch.cuda.is_available()):
                    scores,_=selected_action_scores(model,episode['trajectory'])
                if not torch.isfinite(scores).all():raise FloatingPointError('Nonfinite sampled-policy log probabilities')
                values.append(scores.detach().cpu().tolist());del scores
            rows.append({'id':group['id'],'action_logprobs':values})
    return rows


def group_backward(model,groups,old,reference,metric,cfg,optimizer,scaler,*,budget=lambda:None,on_overflow=lambda e:None):
    """Accumulate one group-mean update without retaining eight forward graphs."""
    rewards={(r['id'],r['metric']):r for r in reward_plan(groups)}
    if [r['id'] for r in old]!=[g['id'] for g in groups] or [r['id'] for r in reference]!=[g['id'] for g in groups]:raise ValueError('Cached-policy group order differs')
    rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    overflows=[]
    for attempt in range(cfg['max_amp_retries']+1):
        budget();optimizer.zero_grad(set_to_none=True);torch.set_rng_state(rng)
        if cuda_rng is not None:torch.cuda.set_rng_state_all(cuda_rng)
        model.train();logs=[]
        for gi,group in enumerate(groups):
            for ei,episode in enumerate(group['episodes']):
                budget();trace=episode['trajectory'];adv=rewards[(group['id'],metric)]['advantages'][ei]
                with torch.autocast('cuda',dtype=torch.float16,enabled=torch.cuda.is_available()):
                    current,_=selected_action_scores(model,trace)
                    cached=torch.tensor(old[gi]['action_logprobs'][ei],device=current.device,dtype=current.dtype)
                    ref=torch.tensor(reference[gi]['action_logprobs'][ei],device=current.device,dtype=current.dtype)
                    loss,kl=clipped_loss(current,cached,ref,adv,clip=cfg['clip'],beta=cfg['kl_beta'])
                    weighted=loss/(len(groups)*len(group['episodes']))
                scaler.scale(weighted).backward()
                logs.append({'id':group['id'],'episode':ei,'advantage':adv,'loss':float(loss.detach()),'kl':float(kl),
                  'group_weight':1/(len(groups)*len(group['episodes'])),'current_logprobs':current.detach().cpu().tolist(),
                  'positions':action_positions(trace),'target_tokens':sum(trace['action_mask']),'context_tokens':len(trace['input_ids'])-sum(trace['action_mask'])})
                del current,cached,ref,loss,weighted
        scaler.unscale_(optimizer)
        try:gradients=gradient_report(model)
        except FloatingPointError as error:
            scale=scaler.get_scale();invalid=[n for n,p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            retry=scaler.is_enabled() and attempt<cfg['max_amp_retries'] and scale/2>=cfg['min_amp_scale']
            event={'attempt':attempt+1,'scale':scale,'loss':sum(r['loss']*r['group_weight'] for r in logs),'nonfinite_tensors':invalid,'will_retry':retry}
            overflows.append(event);on_overflow(event)
            if not retry:raise FloatingPointError('RL AMP retry bound exhausted') from error
            scaler.step(optimizer);scaler.update()
            if scaler.get_scale()>=scale:raise FloatingPointError('Overflow did not lower AMP scale')
            continue
        return logs,gradients,overflows
    raise AssertionError('Unreachable retry state')
