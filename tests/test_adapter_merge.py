"""Check exact delta averaging and reject incompatible adapter artifacts."""
from copy import deepcopy
import pytest
import torch
from posttrain.rl.adapter_merge import average_lora


def test_average_matches_dense_weight_updates_and_avoids_factor_cross_terms():
    left={'x.lora_A.weight':torch.tensor([[1.,0.]]),'x.lora_B.weight':torch.tensor([[1.],[0.]])}
    right={'x.lora_A.weight':torch.tensor([[0.,1.]]),'x.lora_B.weight':torch.tensor([[0.],[1.]])}
    config={'peft_type':'LORA','bias':'none','r':1,'lora_alpha':2,'lora_dropout':0.,'inference_mode':True}
    merged,cfg=average_lora(left,right,config,config)
    scale=config['lora_alpha']/config['r'];new_scale=cfg['lora_alpha']/cfg['r']
    expected=.5*scale*(left['x.lora_B.weight']@left['x.lora_A.weight']+right['x.lora_B.weight']@right['x.lora_A.weight'])
    actual=new_scale*(merged['x.lora_B.weight']@merged['x.lora_A.weight'])
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    naive=scale*(.5*(left['x.lora_B.weight']+right['x.lora_B.weight']))@(.5*(left['x.lora_A.weight']+right['x.lora_A.weight']))
    assert not torch.equal(naive,expected)
    assert cfg['r']==2 and cfg['lora_alpha']==4 and config['r']==1
    invalid=deepcopy(config);invalid['use_dora']=True
    with pytest.raises(ValueError,match='standard'):average_lora(left,right,invalid,invalid)
    invalid=deepcopy(right);invalid['x.lora_A.weight'][0,0]=float('nan')
    with pytest.raises(ValueError,match='finite'):average_lora(left,invalid,config,config)


def test_rank_concatenation_loads_into_peft_and_matches_a_dense_merged_network(tmp_path):
    from peft import LoraConfig,get_peft_model,PeftModel
    from peft.utils.save_and_load import get_peft_model_state_dict
    from safetensors.torch import save_file
    import json
    torch.manual_seed(42)
    base=torch.nn.Sequential(torch.nn.Linear(5,4,bias=False),torch.nn.Tanh(),torch.nn.Linear(4,3,bias=False))
    dense=deepcopy(base);original=deepcopy(base)
    adapter=get_peft_model(base,LoraConfig(r=2,lora_alpha=4,target_modules=['0','2'],bias='none',lora_dropout=0.))
    with torch.no_grad():
        for name,p in adapter.named_parameters():
            if 'lora_' in name:p.normal_(0,.2)
    left={k:v.detach().clone() for k,v in get_peft_model_state_dict(adapter).items()}
    with torch.no_grad():
        for name,p in adapter.named_parameters():
            if 'lora_' in name:p.normal_(0,.2)
    right={k:v.detach().clone() for k,v in get_peft_model_state_dict(adapter).items()}
    adapter.save_pretrained(tmp_path/'parent',safe_serialization=True)
    config=json.loads((tmp_path/'parent/adapter_config.json').read_text())
    merged,cfg=average_lora(left,right,config,config)
    for name in ['0','2']:
        stem='base_model.model.'+name
        a,b=stem+'.lora_A.weight',stem+'.lora_B.weight'
        with torch.no_grad():
            dense[int(name)].weight.add_((left[b]@left[a]+right[b]@right[a])*.5*(config['lora_alpha']/config['r']))
    directory=tmp_path/'merged';directory.mkdir()
    save_file(merged,directory/'adapter_model.safetensors')
    (directory/'adapter_config.json').write_text(json.dumps(cfg))
    loaded=PeftModel.from_pretrained(original,directory,is_trainable=False)
    x=torch.randn(7,5)
    torch.testing.assert_close(loaded(x),dense(x),rtol=1e-6,atol=1e-7)
    loaded.save_pretrained(tmp_path/'saved',safe_serialization=True)
    # Reload against an unchanged copy of the original base, not the dense merged weights.
    plain=loaded.unload()
    repeated=PeftModel.from_pretrained(plain,tmp_path/'saved',is_trainable=False)
    torch.testing.assert_close(repeated(x),dense(x),rtol=1e-6,atol=1e-7)
