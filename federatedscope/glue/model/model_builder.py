import logging
import torch
from federatedscope.glue.model.adapter_builder import AdapterModel


logger = logging.getLogger(__name__)


def _resolve_model_load_device(config):
    configured_device = config.device[0] if isinstance(config.device,
                                                       list) else config.device
    if configured_device in [None, -1, 'cpu']:
        return 'cpu'

    if isinstance(configured_device, int):
        return f'cuda:{configured_device}'

    if isinstance(configured_device, str):
        if configured_device.startswith('cuda:'):
            return configured_device
        if configured_device.isdigit():
            return f'cuda:{configured_device}'
        return configured_device

    return 'cuda:0'


def _has_meta_parameters(model):
    try:
        return any(getattr(param, 'is_meta', False)
                   for param in model.parameters())
    except Exception:
        return False


def get_model_from_huggingface(model_name, config):
    from transformers import AutoModelForSequenceClassification

    kwargs = {}
    if len(config.llm.cache.model):
        kwargs['cache_dir'] = config.llm.cache.model

    target_num_labels = int(config.data.num_labels)
    quantized_load = False

    # Optional low-bit loading to reduce GPU memory usage
    quant_cfg = getattr(getattr(config.llm, 'hf', None), 'quantization', None)
    if quant_cfg is not None and (
            getattr(quant_cfg, 'load_in_8bit', False) or
            getattr(quant_cfg, 'load_in_4bit', False)):
        from transformers import BitsAndBytesConfig
        quantized_load = True

        dtype_map = {
            'float16': torch.float16,
            'fp16': torch.float16,
            'bfloat16': torch.bfloat16,
            'bf16': torch.bfloat16,
            'float32': torch.float32,
            'fp32': torch.float32,
        }
        compute_dtype_name = str(
            getattr(quant_cfg, 'compute_dtype', 'float16')).lower()
        compute_dtype = dtype_map.get(compute_dtype_name, torch.float16)

        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_8bit=bool(getattr(quant_cfg, 'load_in_8bit', False)),
            load_in_4bit=bool(getattr(quant_cfg, 'load_in_4bit', False)),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type=str(getattr(quant_cfg, 'quant_type', 'nf4')),
            bnb_4bit_use_double_quant=bool(
                getattr(quant_cfg, 'use_double_quant', True)),
        )
        # Use a concrete target device to avoid meta/offloaded modules in
        # training-time forward for sequence classification heads.
        kwargs['device_map'] = {'': _resolve_model_load_device(config)}
        kwargs['low_cpu_mem_usage'] = True
    else:
        kwargs['num_labels'] = target_num_labels

    def _reload_non_quantized_fp16():
        fallback_kwargs = {}
        if len(config.llm.cache.model):
            fallback_kwargs['cache_dir'] = config.llm.cache.model
        fallback_kwargs['num_labels'] = target_num_labels
        fallback_kwargs['torch_dtype'] = torch.float16
        return AutoModelForSequenceClassification.from_pretrained(
            model_name, **fallback_kwargs)

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, **kwargs)
    except RuntimeError as err:
        err_msg = str(err)
        if quantized_load and 'normal_kernel_cpu' in err_msg and "'Char'" in err_msg:
            logger.warning(
                '8-bit/4-bit GLUE loading hit Char init incompatibility; '
                'falling back to float16 non-quantized loading for stability.')
            model = _reload_non_quantized_fp16()
            quantized_load = False
        else:
            raise

    if quantized_load and _has_meta_parameters(model):
        logger.warning(
            'Quantized GLUE model contains meta parameters after loading; '
            'falling back to float16 non-quantized loading.')
        model = _reload_non_quantized_fp16()
        quantized_load = False

    if quantized_load and getattr(model.config, 'num_labels', None) != target_num_labels:
        classifier = getattr(model, 'classifier', None)
        if classifier is not None and hasattr(classifier, 'out_proj') and \
                isinstance(classifier.out_proj, torch.nn.Linear):
            old_head = classifier.out_proj
            new_head = torch.nn.Linear(
                old_head.in_features,
                target_num_labels,
                bias=old_head.bias is not None,
                device=old_head.weight.device,
                dtype=torch.float32,
            )
            torch.nn.init.normal_(
                new_head.weight,
                mean=0.0,
                std=float(getattr(model.config, 'initializer_range', 0.02)),
            )
            if new_head.bias is not None:
                torch.nn.init.zeros_(new_head.bias)
            classifier.out_proj = new_head
            model.config.num_labels = target_num_labels
        elif hasattr(model, 'num_labels'):
            model.num_labels = target_num_labels
            model.config.num_labels = target_num_labels

    return model


def get_llm(config):    
    model_name, model_hub = config.model.type.split('@')
    if model_hub == 'huggingface_llm':
        model = get_model_from_huggingface(model_name=model_name,
                                           config=config)
    else:
        raise NotImplementedError(f'Not support LLM {model_name} in'
                                  f' {model_hub}.')

    args = config.llm.adapter.args[0] if len(
        config.llm.adapter.args[0]) > 0 else {}
    model = AdapterModel(
        model,
        use_adapter=config.llm.adapter.use,
        dual_lora=getattr(config.llm.adapter, 'dual_lora', False),
        local_adapter_name=getattr(config.llm.adapter,
                                   'local_adapter_name', 'local'),
        global_adapter_name=getattr(config.llm.adapter,
                                    'global_adapter_name', 'global'),
        **args)
    
    # for FFA-LoRA & FFA-VeRA
    if config.federate.freeze_A:
        for name, param in model.named_parameters():
            if "lora_A" in name or "vera_lambda_d" in name:
                param.requires_grad = False
    
    # save intial lora parameters, for local traning
    if config.federate.method == "local":
        if config.llm.adapter.args[0].get('adapter_method', '') == "vera":
            initial_lora_params = {name: param.clone() for name, param in model.named_parameters() if 'vera' in name}
        else:
            initial_lora_params = {name: param.clone() for name, param in model.named_parameters() if 'lora' in name}
        torch.save(initial_lora_params, config.federate.save_to + '.init')
    return model
