"""
Some code snippets are borrowed from the open-sourced stanford_alpaca (
    https://github.com/tatsu-lab/stanford_alpaca)
"""

import copy
import logging
import pandas as pd
import torch

from enum import Enum
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class DefaultToken(Enum):
    PAD_TOKEN = "[PAD]"
    EOS_TOKEN = "</s>"
    BOS_TOKEN = "<s>"
    UNK_TOKEN = "<unk>"
    IGNORE_INDEX = -100


PROMPT_DICT = {
    "prompt_input": (
        "Below is an instruction that describes a task, "
        "paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Input:"
        "\n{input}\n\n### Response:"),
    "prompt_no_input": (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response:"),
}


def build_supervised_causal_lm_sample(source, target, tokenizer):
    max_length = tokenizer.model_max_length
    source_ids = tokenizer(
        source,
        return_tensors="pt",
        truncation=False,
    ).input_ids[0]
    target_ids = tokenizer(
        target,
        return_tensors="pt",
        truncation=False,
        add_special_tokens=False,
    ).input_ids[0]

    if max_length is not None and max_length > 0 and \
            source_ids.size(0) + target_ids.size(0) > max_length:
        if target_ids.size(0) >= max_length:
            source_keep = 1 if source_ids.size(0) > 0 else 0
            target_keep = max_length - source_keep
            source_ids = source_ids[:source_keep]
            target_ids = target_ids[:target_keep]
        else:
            source_budget = max_length - target_ids.size(0)
            source_ids = source_ids[:source_budget]

    input_ids = torch.cat((source_ids, target_ids), dim=0)
    labels = torch.full_like(input_ids, DefaultToken.IGNORE_INDEX.value)
    labels[source_ids.size(0):] = target_ids
    return input_ids, labels


class LLMDataset(Dataset):
    """
    A dataset for language modeling tasks.

    This class inherits from torch.utils.data.Dataset and implements a
    dataset that can load and preprocess data for language modeling. It
    takes a list of data dictionaries, a tokenizer, and optional prompt
    templates as input, and creates input ids, labels, and categories as
    output. The input ids and labels are padded and masked according to
    the tokenizer settings and the source and target lengths. The
    categories are encoded as integers using pandas.Categorical.

    Attributes:
        input_ids: A list of torch.LongTensor objects of shape (max_length,)
            containing the padded input ids.
        labels: A list of torch.LongTensor objects of shape (max_length,)
            containing the padded labels.
        categories: A list of integers representing the category codes.
        tokenizer: A transformers.PreTrainedTokenizer object that can
            encode and decode text.
    """
    def __init__(self,
                 list_data_dict,
                 tokenizer,
                 prompt_input=PROMPT_DICT["prompt_input"],
                 prompt_no_input=PROMPT_DICT["prompt_no_input"]):
        """
        Initializes the dataset with the given arguments.

        Args:
            list_data_dict: A list of dictionaries, each containing input,
                output, and optionally category keys and values as strings.
            tokenizer: A transformers.PreTrainedTokenizer object that can
                encode and decode text.
            prompt_input: An optional string template for creating the source
                text when the input key is present in the data dictionary.
                The template can use {input}, {output}, and {category} as
                placeholders for the corresponding values. The default value
                is PROMPT_DICT["prompt_input"].
            prompt_no_input: An optional string template for creating the
                source text when the input key is not present in the data
                dictionary. The template can use {output} and {category} as
                placeholders for the corresponding values. The default value is
                PROMPT_DICT["prompt_no_input"].
        """
        super(LLMDataset, self).__init__()

        sources = [
            prompt_input.format_map(example) if example.get("input", "") != ""
            else prompt_no_input.format_map(example)
            for example in list_data_dict
        ]
        targets = [
            f"{example['output']}{tokenizer.eos_token}"
            for example in list_data_dict
        ]

        data_dict = self.preprocess(sources, targets, tokenizer)

        self.input_ids = data_dict["input_ids"]
        self.labels = data_dict["labels"]

        categories = [
            example['category'] if 'category' in example else None
            for example in list_data_dict
        ]
        df = pd.DataFrame(categories, columns=["category"])
        self.categories = list(pd.Categorical(df["category"]).codes)

    def _tokenize_fn(self, strings, tokenizer):
        """
        Tokenizes a list of strings using the given tokenizer.

        Args:
            strings: A list of strings to be tokenized.
            tokenizer: A transformers.PreTrainedTokenizer object that can
                encode and decode text.

        Returns:
            A dictionary with the following keys and values:
                - input_ids: A list of torch.LongTensor objects of shape (
                    max_length,) containing the tokenized input ids.
                - labels: A list of torch.LongTensor objects of shape (
                    max_length,) containing the tokenized labels.
                - input_ids_lens: A list of integers representing the
                    lengths of the input ids before padding.
                - labels_lens: A list of integers representing the lengths of
                    the labels before padding.
        """
        tokenized_list = [
            tokenizer(
                text,
                return_tensors="pt",
                padding="longest",
                max_length=tokenizer.model_max_length,
                truncation=True,
            ) for text in strings
        ]
        input_ids = labels = [
            tokenized.input_ids[0] for tokenized in tokenized_list
        ]
        input_ids_lens = labels_lens = [
            tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item()
            for tokenized in tokenized_list
        ]
        return dict(
            input_ids=input_ids,
            labels=labels,
            input_ids_lens=input_ids_lens,
            labels_lens=labels_lens,
        )

    def preprocess(self, sources, targets, tokenizer):
        """
        Preprocesses the sources and targets using the given tokenizer.

        Args:
            sources: A list of strings representing the source texts.
            targets: A list of strings representing the target texts.
            tokenizer: A transformers.PreTrainedTokenizer object that can
                encode and decode text.

        Returns:
            A dictionary with the following keys and values:
                - input_ids: A list of torch.LongTensor objects of shape (
                    max_length,) containing the padded input ids.
                - labels: A list of torch.LongTensor objects of shape (
                    max_length,) containing the padded labels.
        """
        input_ids = []
        labels = []
        for source, target in zip(sources, targets):
            sample_input_ids, sample_labels = \
                build_supervised_causal_lm_sample(source, target, tokenizer)
            input_ids.append(sample_input_ids)
            labels.append(sample_labels)
        return dict(input_ids=input_ids, labels=labels)

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, i):
        return dict(input_ids=self.input_ids[i],
                    labels=self.labels[i],
                    categories=self.categories[i])


def process_batch(batch):
    """
    处理批次数据，确保数据的有效性和稳定性。
    
    Args:
        batch: 包含输入数据的字典
        
    Returns:
        处理后的批次数据
    """
    import torch
    import logging
    logger = logging.getLogger(__name__)
    
    input_ids = batch['input_ids']
    attention_mask = batch.get('attention_mask', None)
    
    if torch.isnan(input_ids).any() or torch.isinf(input_ids).any():
        logger.warning("Input_ids contains nan/inf values. Replacing with zeros.")
        input_ids = torch.nan_to_num(input_ids, nan=0.0, posinf=0.0, neginf=0.0)
    
    if attention_mask is not None:
        if torch.isnan(attention_mask).any() or torch.isinf(attention_mask).any():
            logger.warning("Attention_mask contains nan/inf values. Replacing with ones.")
            attention_mask = torch.nan_to_num(attention_mask, nan=1.0, posinf=1.0, neginf=1.0)
    
    max_length = 512
    if input_ids.shape[1] > max_length:
        input_ids = input_ids[:, :max_length]
        if attention_mask is not None:
            attention_mask = attention_mask[:, :max_length]
        if 'labels' in batch:
            batch['labels'] = batch['labels'][:, :max_length]
    
    batch['input_ids'] = input_ids
    if attention_mask is not None:
        batch['attention_mask'] = attention_mask
    
    return batch
