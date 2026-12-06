import pytest

from posttrain.sft.dataset import completion_training_row


class Template:
    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        assert kwargs['enable_thinking'] is False
        text = ''.join(f"<{m['role']}>{m['content']}" for m in messages)
        return text + ('<assistant>' if add_generation_prompt else '</assistant>')


def test_response_only_row_matches_generation_prefix():
    example = {'messages': [{'role': 'user', 'content': 'evidence and question'},
                            {'role': 'assistant', 'content': 'Ada'}]}
    row = completion_training_row(example, Template())
    assert row['prompt'] == '<user>evidence and question<assistant>'
    assert row['completion'] == 'Ada</assistant>'
    assert 'evidence' not in row['completion']


def test_incompatible_templates_fail_before_training():
    class Incompatible(Template):
        def apply_chat_template(self, messages, **kwargs):
            return 'different' if kwargs['add_generation_prompt'] else 'prefix drift'

    with pytest.raises(ValueError, match='inference prompt'):
        completion_training_row({'messages': [{'role':'user','content':'Q'},
                                              {'role':'assistant','content':'A'}]}, Incompatible())


def test_actual_trl_collator_masks_prompt_labels():
    pytest.importorskip('trl')
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    collate = DataCollatorForLanguageModeling(pad_token_id=0, completion_only_loss=True)
    batch = collate([{'input_ids': [1, 2, 3, 4], 'completion_mask': [0, 0, 1, 1]}])
    assert batch['labels'].tolist() == [[-100, -100, 3, 4]]


def test_prepared_sft_data_retains_targets_and_collator_ignores_prompt():
    pytest.importorskip('trl')
    from types import SimpleNamespace
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    from posttrain.sft.dataset import verify_completion_labels

    trainer = SimpleNamespace(train_dataset=[{'input_ids': [1, 2, 3, 4],
                                              'completion_mask': [0, 0, 1, 1]}],
                              data_collator=DataCollatorForLanguageModeling(pad_token_id=0, completion_only_loss=True))
    assert verify_completion_labels(trainer)['completion_only']
    trainer.train_dataset[0]['completion_mask'] = [0, 0, 0, 0]
    with pytest.raises(ValueError, match='no completion targets'):
        verify_completion_labels(trainer)
