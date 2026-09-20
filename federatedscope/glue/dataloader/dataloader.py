import logging
import numpy as np
from transformers import AutoTokenizer
from datasets import load_dataset

logger = logging.getLogger(__name__)

task_to_keys = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}


def load_glue_dataset(config=None, **kwargs):
    model_name, _ = config.model.type.split('@')
    task_name, _ = config.data.type.split('@')
    
    # download the dataset.
    datasets = load_dataset("glue", task_name, cache_dir=config.data.root)
    
    # Labels
    is_regression = task_name == "stsb"
    if not is_regression:
        label_list = datasets["train"].features["label"].names
        num_labels = len(label_list)
        config.data.label_list = label_list    # added by me, update the config object of the label list
    else:
        num_labels = 1
    config.data.num_labels = num_labels    # added by me, update the config object of the number of labels
    
    # ---- Label Noise Injection (train only, val/test stay clean) ----
    noise_ratio = getattr(config.data, 'noise_ratio', 0.0) or 0.0
    if noise_ratio > 0.0:
        seed = getattr(config, 'seed', 42)
        rng = np.random.default_rng(seed)
        train_labels = np.array(datasets["train"]["label"])
        n_total = len(train_labels)
        n_flip = int(n_total * noise_ratio)
        flip_indices = rng.choice(n_total, size=n_flip, replace=False)
        for idx in flip_indices:
            orig = int(train_labels[idx])
            candidates = [l for l in range(num_labels) if l != orig]
            train_labels[idx] = rng.choice(candidates)
        new_labels = train_labels.tolist()
        datasets["train"] = datasets["train"].map(
            lambda _, idx: {"label": new_labels[idx]},
            with_indices=True,
        )
        logger.info(
            f"[Noise] Injected {noise_ratio*100:.0f}% label noise into "
            f"{task_name.upper()} train set: {n_flip}/{n_total} labels "
            f"flipped (seed={seed})")

    # Preprocessing the datasets
    sentence1_key, sentence2_key = task_to_keys[task_name]
    
    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=config.llm.cache.model
    )
    
    def preprocess_function(examples):
        # Tokenize the texts
        args = (
            (examples[sentence1_key],) if sentence2_key is None else (examples[sentence1_key], examples[sentence2_key])
        )
        result = tokenizer(*args, padding='max_length', max_length=config.llm.tok_len, truncation=True)
        return result
    
    datasets = datasets.map(preprocess_function, batched=True, load_from_cache_file=True)
    datasets.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    
    train_dataset = datasets["train"]
    if task_name == "mnli":
        eval_key = "validation_matched" if config.data.matched \
            else "validation_mismatched"
        test_key = "test_matched" if config.data.matched \
            else "test_mismatched"
        eval_dataset = datasets[eval_key]
    else:
        eval_key = "validation"
        test_key = "test"
        eval_dataset = datasets[eval_key]

    # GLUE official test splits are typically unlabeled, which makes metrics
    # unavailable in local trainer evaluation. To keep test/val evaluation
    # paths valid and avoid missing test_loader warnings, default test split
    # to validation data unless a labeled test split is detected.
    test_dataset = eval_dataset
    if test_key in datasets:
        test_candidate = datasets[test_key]
        has_label_col = 'label' in test_candidate.column_names
        has_valid_label = False
        if has_label_col and len(test_candidate) > 0:
            sample_label = test_candidate[0]['label']
            has_valid_label = sample_label is not None and int(sample_label) >= 0
        if has_valid_label:
            test_dataset = test_candidate

    dataset = (train_dataset, eval_dataset, test_dataset)

    return dataset, config
