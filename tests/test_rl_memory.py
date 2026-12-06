from copy import deepcopy
import pytest
from posttrain.rl.rl_memory import stress_groups
from posttrain.rl.training_preflight import action_positions


def source():
    return [{'id':'x','seeds':[1,2], 'episodes':[{'id':'x','em':int(i==0),'f1':float(i==0),
        'trajectory':{'input_ids':[10,11,20+i,21+i,12], 'action_mask':[0,0,1,1,0]}} for i in range(2)]}]


def test_production_stress_density_and_observation_exclusion():
    groups=source();original=deepcopy(groups)
    p={'prompt_tokens':768,'action_tokens':[512]*3,'observation_tokens':[256]*2,'history_tokens':2816}
    out=stress_groups(groups,p)
    assert groups==original
    for e in out[0]['episodes']:
        t=e['trajectory'];assert len(t['input_ids'])==2816 and sum(t['action_mask'])==1536
        assert len(action_positions(t))==1536 and t['synthetic_memory_only']
        assert not t['source_outcomes_are_task_labels_for_this_history']
        for b in t['blocks']:
            expected=int(b['kind']=='sampled_action_repeat')
            assert set(t['action_mask'][b['start']:b['end']])=={expected}
            assert set(t['input_ids'][b['start']:b['end']])<=({20,21,22} if expected else {10,11,12})


@pytest.mark.parametrize('change',[{'history_tokens':2815},{'action_tokens':[512,512]}, {'prompt_tokens':0}])
def test_invalid_density_cannot_silently_truncate(change):
    p={'prompt_tokens':768,'action_tokens':[512]*3,'observation_tokens':[256]*2,'history_tokens':2816,**change}
    with pytest.raises(ValueError,match='dimensions'):stress_groups(source(),p)
