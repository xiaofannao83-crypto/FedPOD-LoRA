from federatedscope.llm.model.adapter_builder import AdapterModel


def _resolve_torch_dtype(dtype_name):
    import torch

    if dtype_name == 'float16':
        return torch.float16
    if dtype_name == 'float32':
        return torch.float32
    return torch.bfloat16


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


def _resolve_adapter_train_device(config):
    adapter_device = getattr(config.llm.adapter, 'train_device', 'auto')
    if adapter_device not in [None, '', 'auto']:
        return adapter_device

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


def get_model_from_huggingface(model_name, config):
    """
    Load a causal language model from HuggingFace transformers library.

    Args:
        model_name (str): The name of the pre-trained model to load.
        config (Config): The configuration object that contains the model
            parameters.

    Returns:
        AutoModelForCausalLM: A causal language model object.
    """
    import os

    # Set Hugging Face endpoint if configured
    if hasattr(config.llm, 'hf') and hasattr(config.llm.hf, 'endpoint') and len(config.llm.hf.endpoint):
        os.environ['HF_ENDPOINT'] = config.llm.hf.endpoint

    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kwargs = {}
    if len(config.llm.cache.model):
        kwargs['cache_dir'] = config.llm.cache.model
    if getattr(config.llm.adapter, 'base_on_cpu', False):
        kwargs['low_cpu_mem_usage'] = True

    quant_cfg = getattr(config.llm.hf, 'quantization', None)
    if quant_cfg and (quant_cfg.load_in_4bit or quant_cfg.load_in_8bit):
        compute_dtype = _resolve_torch_dtype(quant_cfg.compute_dtype)
        use_cpu_base = bool(getattr(config.llm.adapter, 'base_on_cpu', False))
        enable_int8_cpu_offload = bool(quant_cfg.load_in_8bit) and use_cpu_base
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=bool(quant_cfg.load_in_4bit),
            load_in_8bit=bool(quant_cfg.load_in_8bit),
            llm_int8_enable_fp32_cpu_offload=enable_int8_cpu_offload,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type=quant_cfg.quant_type,
            bnb_4bit_use_double_quant=bool(quant_cfg.use_double_quant),
        )
        # In hybrid mode, keep quantized base weights on CPU to avoid
        # multi-client GPU replication and k-bit prep memory spikes.
        if use_cpu_base:
            kwargs['device_map'] = {'': 'cpu'}
        else:
            kwargs['device_map'] = {'': _resolve_model_load_device(config)}
        kwargs['low_cpu_mem_usage'] = True

    return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)


def get_model_from_modelscope(model_name, config):
    """
    Load a causal language model from ModelScope models library.

    Args:
        model_name (str): The name of the pre-trained model to load.
        config (Config): The configuration object that contains the model
            parameters.

    Returns:
        Model: A causal language model object.
    """
    from modelscope import AutoModelForCausalLM

    kwargs = {}
    if len(config.llm.cache.model):
        kwargs['cache_dir'] = config.llm.cache.model

    return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)


def get_llm(config):
    """
    Get a causal language model based on the configuration.

    Args:
        config (Config): The configuration object that contains the model
            parameters.

    Returns:
        AdapterModel: A causal language model object with optional adapter
            layers.
    """
    from federatedscope.llm.dataloader import get_tokenizer

    model_config = config.model
    model_name, model_hub = model_config.type.split('@')
    if model_hub == 'huggingface_llm':
        model = get_model_from_huggingface(model_name=model_name,
                                           config=config)
    elif model_hub == 'modelscope_llm':
        model = get_model_from_modelscope(model_name=model_name, config=config)
    else:
        raise NotImplementedError(f'Not support LLM {model_name} in'
                                  f' {model_hub}.')

    # Resize LLM model based on settings
    tokenizer, num_new_tokens = \
        get_tokenizer(model_name, config.data.root, config.llm.tok_len,
                      model_hub, config)
    model.resize_token_embeddings(len(tokenizer))
    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True)

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg

    # Enable gradient checkpointing to reduce memory usage
    model.gradient_checkpointing_enable()

    quant_cfg = getattr(config.llm.hf, 'quantization', None)
    if quant_cfg and (quant_cfg.load_in_4bit or quant_cfg.load_in_8bit):
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
        )
    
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
    
    # for FFA-LoRA
    if config.federate.freeze_A:
        for name, param in model.named_parameters():
            if "lora_A" in name:
                param.requires_grad = False

    if config.llm.adapter.use and getattr(config.llm.adapter,
                                          'base_on_cpu', False):
        model.enable_hybrid_cpu_lora_training(
            _resolve_adapter_train_device(config))
    return model
