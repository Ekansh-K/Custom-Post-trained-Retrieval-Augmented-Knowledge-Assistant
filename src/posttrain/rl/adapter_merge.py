"""Exact equal-weight averaging of two standard LoRA weight updates."""
from copy import deepcopy

import torch


def average_lora(left, right, left_config, right_config):
    """Concatenate ranks so the effective update is (delta_left+delta_right)/2.

    Keep alpha/r unchanged, concatenate A vertically, and concatenate B/2
    horizontally. This avoids the cross terms from averaging A and B separately.
    The doubled rank is retained, with no SVD approximation or base-weight edit.
    """
    a, b = deepcopy(left_config), deepcopy(right_config)
    for config in (a, b):
        if (config.get('peft_type') != 'LORA' or config.get('bias') != 'none'
                or any(config.get(k) for k in ['use_dora', 'use_rslora', 'use_qalora',
                    'fan_in_fan_out', 'rank_pattern', 'alpha_pattern', 'modules_to_save',
                    'lora_bias', 'target_parameters', 'layer_replication', 'alora_invocation_tokens'])):
            raise ValueError('Only standard, unmodified linear LoRA adapters are supported')
        if config.get('lora_dropout', 0.) != 0. or config['r'] < 1:
            raise ValueError('Merge requires positive rank and zero dropout')
        if 'target_modules' in config:
            config['target_modules'] = sorted(config['target_modules'])
    if a != b or left.keys() != right.keys() or not left:
        raise ValueError('Adapter configurations or tensor keys differ')
    rank = a['r']
    output = {}
    for name, first in left.items():
        second = right[name]
        if (first.shape != second.shape or first.dtype != torch.float32 or second.dtype != torch.float32
                or first.ndim != 2 or not torch.isfinite(first).all() or not torch.isfinite(second).all()):
            raise ValueError('Adapter tensors must be matching finite FP32 matrices')
        if name.endswith('.lora_A.weight'):
            if first.shape[0] != rank:
                raise ValueError('LoRA A rank differs')
            counterpart = name.replace('.lora_A.weight', '.lora_B.weight')
            if counterpart not in left or left[counterpart].shape[1] != rank:
                raise ValueError('LoRA A has no matching B')
            output[name] = torch.cat([first, second], dim=0)
        elif name.endswith('.lora_B.weight'):
            if first.shape[1] != rank or name.replace('.lora_B.weight', '.lora_A.weight') not in left:
                raise ValueError('LoRA B has no matching A')
            output[name] = torch.cat([first * .5, second * .5], dim=1)
        else:
            raise ValueError('Unexpected non-LoRA tensor: ' + name)
    merged_config = deepcopy(left_config)
    merged_config.update(r=2 * rank, lora_alpha=2 * a['lora_alpha'], inference_mode=True)
    return output, merged_config
