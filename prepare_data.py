from pathlib import Path

from datasets import Dataset
from pyarrow import json as arrow_json


def to_conversations(batch):
    return {
        'prompt': [
            [{'role': 'user', 'content': f'EN2JA: {english}'}]
            for english in batch['english']
        ],
        'completion': [
            [{'role': 'assistant', 'content': japanese}]
            for japanese in batch['japanese']
        ],
        'chat_template_kwargs': [{'enable_thinking': False}] * len(batch['english']),
    }


def load_training_data(path: Path) -> Dataset:
    dataset = Dataset(arrow_json.read_json(path).select(['english', 'japanese']))
    return dataset.map(
        to_conversations,
        batched=True,
        batch_size=4096,
        remove_columns=dataset.column_names,
        keep_in_memory=True,
    )
