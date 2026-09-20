"""
Text Data Augmentation for small datasets (RTE, SST-2)
Implements synonym replacement, random deletion, and random swap.
"""

import random
import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# Try to import NLTK, make it optional
try:
    import nltk
    from nltk.corpus import wordnet
    from nltk.tokenize import word_tokenize

    # Ensure NLTK data is downloaded
    try:
        nltk.data.find('corpora/wordnet')
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('wordnet', quiet=True)
        nltk.download('punkt', quiet=True)

    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    logger.warning(
        "NLTK not available. Data augmentation will be disabled. "
        "Install NLTK with: pip install nltk"
    )


class TextAugmenter:
    """
    Text data augmenter for NLP tasks.
    Supports synonym replacement, random deletion, and random swap.
    """

    def __init__(self, cfg):
        """
        Initialize augmenter with config.

        Args:
            cfg: Configuration object with augmentation settings
        """
        self.enabled = cfg.data.augmentation.enabled
        self.ratio = cfg.data.augmentation.ratio
        self.methods = cfg.data.augmentation.methods
        self.synonym_prob = cfg.data.augmentation.synonym_prob
        self.delete_prob = cfg.data.augmentation.delete_prob
        self.swap_prob = cfg.data.augmentation.swap_prob

        if self.enabled:
            logger.info(f"TextAugmenter enabled: ratio={self.ratio}, methods={self.methods}")

    def get_synonyms(self, word: str) -> List[str]:
        """
        Get synonyms for a word using WordNet.

        Args:
            word: Input word

        Returns:
            List of synonyms
        """
        synonyms = []
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                if lemma.name() != word and lemma.name() not in synonyms:
                    synonyms.append(lemma.name())
        return synonyms

    def synonym_replacement(self, text: str, num_replaces: int = 1) -> str:
        """
        Replace words with synonyms.

        Args:
            text: Input text
            num_replaces: Number of words to replace

        Returns:
            Augmented text
        """
        words = text.split()
        if len(words) == 0:
            return text

        # Find words with synonyms
        candidates = []
        for i, word in enumerate(words):
            synonyms = self.get_synonyms(word)
            if synonyms:
                candidates.append((i, synonyms))

        if not candidates:
            return text

        # Replace random words
        num_replaces = min(num_replaces, len(candidates))
        random.shuffle(candidates)

        for i in range(num_replaces):
            idx, synonyms = candidates[i]
            words[idx] = random.choice(synonyms)

        return ' '.join(words)

    def random_deletion(self, text: str, prob: float = 0.1) -> str:
        """
        Randomly delete words from text.

        Args:
            text: Input text
            prob: Probability of deletion per word

        Returns:
            Augmented text
        """
        words = text.split()
        if len(words) == 1:
            return text

        # Keep words with probability (1 - prob)
        new_words = []
        for word in words:
            if random.random() > prob:
                new_words.append(word)

        if len(new_words) == 0:
            # If all words deleted, keep one random word
            return random.choice(words)

        return ' '.join(new_words)

    def random_swap(self, text: str, num_swaps: int = 1) -> str:
        """
        Randomly swap words in text.

        Args:
            text: Input text
            num_swaps: Number of swaps to perform

        Returns:
            Augmented text
        """
        words = text.split()
        if len(words) < 2:
            return text

        for _ in range(num_swaps):
            idx1, idx2 = random.sample(range(len(words)), 2)
            words[idx1], words[idx2] = words[idx2], words[idx1]

        return ' '.join(words)

    def augment_text(self, text: str) -> str:
        """
        Apply random augmentation to text.

        Args:
            text: Input text

        Returns:
            Augmented text
        """
        if not self.enabled:
            return text

        # Choose random augmentation method
        method = random.choice(self.methods)

        if method == 'synonym':
            return self.synonym_replacement(text, num_replaces=int(len(text.split()) * self.synonym_prob))
        elif method == 'random_delete':
            return self.random_deletion(text, prob=self.delete_prob)
        elif method == 'random_swap':
            return self.random_swap(text, num_swaps=int(len(text.split()) * self.swap_prob))
        else:
            return text

    def augment_dataset(self, dataset: List[Dict], augment_train_only: bool = True) -> List[Dict]:
        """
        Augment a dataset.

        Args:
            dataset: List of samples (dict with 'sentence' or 'sentence1' key)
            augment_train_only: Only augment training data

        Returns:
            Augmented dataset (original + augmented samples)
        """
        if not self.enabled:
            return dataset

        # Convert to list if needed
        if not isinstance(dataset, list):
            try:
                dataset = list(dataset)
            except:
                logger.warning("Cannot convert dataset to list, skipping augmentation")
                return dataset

        if len(dataset) == 0:
            logger.warning("Empty dataset, skipping augmentation")
            return dataset

        augmented_samples = []
        num_augment = int(len(dataset) * self.ratio)

        # Randomly select samples to augment
        indices = random.sample(range(len(dataset)), min(num_augment, len(dataset)))

        for idx in indices:
            try:
                sample = dataset[idx]

                # Convert to dict if needed
                if hasattr(sample, 'copy'):
                    sample_dict = dict(sample)
                else:
                    sample_dict = sample.copy() if isinstance(sample, dict) else dict(sample)

                # Get text fields (different for different tasks)
                text_keys = []
                for key in ['sentence', 'sentence1', 'question', 'text']:
                    if key in sample_dict:
                        text_keys.append(key)

                if not text_keys:
                    logger.debug(f"No text field found in sample: {sample_dict.keys()}")
                    continue

                # Augment each text field
                for text_key in text_keys:
                    original_text = sample_dict[text_key]
                    if isinstance(original_text, str) and len(original_text) > 0:
                        augmented_text = self.augment_text(original_text)
                        sample_dict[text_key] = augmented_text

                # For RTE/QNLI, also augment sentence2 if exists
                if 'sentence2' in sample_dict:
                    original_text2 = sample_dict['sentence2']
                    if isinstance(original_text2, str) and len(original_text2) > 0:
                        sample_dict['sentence2'] = self.augment_text(original_text2)

                augmented_samples.append(sample_dict)

            except Exception as e:
                logger.debug(f"Failed to augment sample {idx}: {e}")
                continue

        logger.info(f"Augmented {len(augmented_samples)} samples (ratio={self.ratio})")

        # Return original + augmented as list
        if isinstance(dataset, list):
            return dataset + augmented_samples
        else:
            return list(dataset) + augmented_samples


def augment_glue_dataset(dataset, cfg):
    """
    Augment GLUE dataset based on task type.

    Args:
        dataset: GLUE dataset (HuggingFace format)
        cfg: Configuration object

    Returns:
        Augmented dataset
    """
    # Check if augmentation is enabled and NLTK is available
    if not cfg.data.augmentation.enabled:
        return dataset

    if not NLTK_AVAILABLE:
        logger.warning(
            "Data augmentation is enabled in config but NLTK is not available. "
            "Skipping augmentation. Install NLTK with: pip install nltk"
        )
        return dataset

    augmenter = TextAugmenter(cfg)

    # Convert to list for augmentation
    if hasattr(dataset, '__iter__'):
        samples = list(dataset)
    else:
        samples = dataset

    # Augment
    augmented = augmenter.augment_dataset(samples)

    return augmented