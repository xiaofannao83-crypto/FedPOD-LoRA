import json
import logging

from federatedscope.core.configs.config import CN
from federatedscope.register import register_config

logger = logging.getLogger(__name__)


def extend_llm_cfg(cfg):
    # ---------------------------------------------------------------------- #
    # LLM related options
    # ---------------------------------------------------------------------- #
    cfg.llm = CN()
    cfg.llm.tok_len = 128
    cfg.llm.max_seq_len = 384
    cfg.llm.retry_on_nan_loss = False
    
    # ---------------------------------------------------------------------- #
    # Hugging Face related options
    # ---------------------------------------------------------------------- #
    cfg.llm.hf = CN()
    cfg.llm.hf.endpoint = ''
    cfg.llm.hf.quantization = CN()
    cfg.llm.hf.quantization.load_in_4bit = False
    cfg.llm.hf.quantization.load_in_8bit = False
    cfg.llm.hf.quantization.compute_dtype = 'bfloat16'
    cfg.llm.hf.quantization.quant_type = 'nf4'
    cfg.llm.hf.quantization.use_double_quant = True

    # ---------------------------------------------------------------------- #
    # Cache for LLM
    # ---------------------------------------------------------------------- #
    cfg.llm.cache = CN()
    cfg.llm.cache.model = ''

    # ---------------------------------------------------------------------- #
    # Chat tools for LLM
    # ---------------------------------------------------------------------- #
    cfg.llm.chat = CN()
    cfg.llm.chat.max_history_len = 10
    cfg.llm.chat.max_len = 100

    # ---------------------------------------------------------------------- #
    # Deepspeed related options
    # ---------------------------------------------------------------------- #
    cfg.llm.deepspeed = CN()
    cfg.llm.deepspeed.use = False
    cfg.llm.deepspeed.ds_config = ''

    # ---------------------------------------------------------------------- #
    # Adapters for LLM
    # ---------------------------------------------------------------------- #
    cfg.llm.adapter = CN()
    cfg.llm.adapter.use = False
    cfg.llm.adapter.args = [{}]
    # Move adapter to `cpu` after training, which can save memory but cost
    # more time.
    cfg.llm.adapter.mv_to_cpu = False
    # Keep the frozen base model on CPU and move only trainable adapter
    # parameters to `train_device` during training.
    cfg.llm.adapter.base_on_cpu = False
    cfg.llm.adapter.train_device = 'auto'
    cfg.llm.adapter.dual_lora = False
    cfg.llm.adapter.local_adapter_name = 'local'
    cfg.llm.adapter.global_adapter_name = 'global'

    # ---------------------------------------------------------------------- #
    # Server-side LoRA B training options for A-only upload workflow
    # ---------------------------------------------------------------------- #
    cfg.llm.server_b_train = CN()
    cfg.llm.server_b_train.batch_size = 4
    cfg.llm.server_b_train.epochs = 3
    cfg.llm.server_b_train.lr = 1e-9
    cfg.llm.server_b_train.min_lr = 2e-7     # Floor LR for cross-round linear decay
    cfg.llm.server_b_train.weight_decay = 0.05
    cfg.llm.server_b_train.max_samples = 0
    cfg.llm.server_b_train.enabled = True
    cfg.llm.server_b_train.num_workers = 4
    cfg.llm.server_b_train.pin_memory = True
    cfg.llm.server_b_train.proximal_mu = 0.05  # Proximal constraint strength for B-training
    cfg.llm.server_b_train.data_type = ''  # Override task/dataset for server B-training (empty = use data.type)
    cfg.llm.server_b_train.matched = True  # For MNLI B-training: True=validation_matched, False=validation_mismatched

    # ---------------------------------------------------------------------- #
    # GSM8K generation-eval related options
    # ---------------------------------------------------------------------- #
    cfg.llm.gsm8k_eval = CN()
    cfg.llm.gsm8k_eval.collect_predictions_interval = 100
    cfg.llm.gsm8k_eval.accuracy_eval_interval = 50
    cfg.llm.gsm8k_eval.max_eval_samples = 0
    cfg.llm.gsm8k_eval.progress_log_interval = 20
    cfg.llm.gsm8k_eval.generation_max_new_tokens = 256
    cfg.llm.gsm8k_eval.generation_do_sample = True
    cfg.llm.gsm8k_eval.generation_temperature = 0.2
    cfg.llm.gsm8k_eval.generation_top_p = 0.95

    # ---------------------------------------------------------------------- #
    # Offsite-tuning related options
    # ---------------------------------------------------------------------- #
    cfg.llm.offsite_tuning = CN()
    cfg.llm.offsite_tuning.use = False
    cfg.llm.offsite_tuning.strategy = 'drop_layer'
    cfg.llm.offsite_tuning.kwargs = [{}]
    cfg.llm.offsite_tuning.emu_l = 1  # Index of emulator layer left
    cfg.llm.offsite_tuning.emu_r = 10  # Index of emulator layer right

    # Used in `eval`
    cfg.llm.offsite_tuning.eval_type = 'emu'  # Choose one of `[emu, full]`

    # Emulator alignment will use dataset in Server
    cfg.llm.offsite_tuning.emu_align = CN()
    cfg.llm.offsite_tuning.emu_align.use = False
    cfg.llm.offsite_tuning.emu_align.restore_from = ''
    cfg.llm.offsite_tuning.emu_align.save_to = ''
    cfg.llm.offsite_tuning.emu_align.exit_after_align = False

    # Server held-out data
    cfg.llm.offsite_tuning.emu_align.data = CN()
    cfg.llm.offsite_tuning.emu_align.data.root = 'data'
    cfg.llm.offsite_tuning.emu_align.data.type = 'alpaca@llm'
    cfg.llm.offsite_tuning.emu_align.data.splits = [0.8, 0.1, 0.1]

    cfg.llm.offsite_tuning.emu_align.train = CN()
    cfg.llm.offsite_tuning.emu_align.train.local_update_steps = 10
    cfg.llm.offsite_tuning.emu_align.train.batch_or_epoch = 'batch'
    cfg.llm.offsite_tuning.emu_align.train.lm_loss_weight = 0.1
    cfg.llm.offsite_tuning.emu_align.train.kd_loss_weight = 0.9

    cfg.llm.offsite_tuning.emu_align.train.optimizer = CN(new_allowed=True)
    cfg.llm.offsite_tuning.emu_align.train.optimizer.type = 'SGD'
    cfg.llm.offsite_tuning.emu_align.train.optimizer.lr = 0.01


def assert_llm_cfg(cfg):
    if cfg.llm.offsite_tuning.emu_align.use:
        if cfg.llm.offsite_tuning.emu_align.restore_from != '':
            logger.warning(
                'Enabling `restore_from` in offsite_tuning emulator '
                'alignment will skip training the emulator.')


register_config("llm", extend_llm_cfg)
