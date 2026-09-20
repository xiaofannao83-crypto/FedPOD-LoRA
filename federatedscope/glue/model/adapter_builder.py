import copy
import logging
import torch
import torch.nn as nn
from collections import OrderedDict

logger = logging.getLogger(__name__)


def adapter_key_matches(key, adapter_name):
    if not adapter_name:
        return False
    return f'.{adapter_name}.' in key


def remap_adapter_state_dict_keys(state_dict, source_adapter, target_adapter):
    remapped_state_dict = OrderedDict()
    source_token = f'.{source_adapter}.'
    target_token = f'.{target_adapter}.'
    for key, value in state_dict.items():
        if source_token in key:
            remapped_state_dict[key.replace(source_token, target_token,
                                            1)] = value
        else:
            remapped_state_dict[key] = value
    return remapped_state_dict


def _initialize_peft_lora_adapter(model,
                                  adapter_name,
                                  a_init='normal',
                                  b_init='zero'):
    for name, param in model.named_parameters():
        if not adapter_key_matches(name, adapter_name):
            continue
        if 'lora_A' in name:
            if a_init == 'zero':
                torch.nn.init.zeros_(param)
            else:
                torch.nn.init.normal_(param, mean=0.0, std=0.01)
        elif 'lora_B' in name:
            if b_init == 'zero':
                torch.nn.init.zeros_(param)
            else:
                torch.nn.init.normal_(param, mean=0.0, std=0.01)


def enable_adapter(model,
                   package,
                   adapter,
                   adapter_name='default',
                   dual_lora=False,
                   global_adapter_name='global',
                   **kwargs):
    """
    Enables an adapter for a given model and package.

    Args:
        model: A pre-trained model from HuggingFace Transformers library.
        package: A string indicating the name of the package that provides
            the adapter. Currently, only 'peft' and 'adapterhub' is supported.
        adapter: A string indicating the name of the adapter to enable. The
            available adapters depend on the package.
        **kwargs: Additional keyword arguments that are passed to the
            adapter configuration.

    Returns:
        A model object that has the adapter enabled.

    Raises:
        NotImplementedError: If the package or the adapter is not supported.
    """
    adapter = adapter.lower()
    if package == 'peft':
        """
        PEFT: https://github.com/huggingface/peft
        Support methods:
            LoRA
            Prefix Tuning
            P-Tuning
            Prompt Tuning
            AdaLoRA
        """
        from peft import get_peft_model, TaskType
        if getattr(model, 'is_loaded_in_8bit', False) or \
                getattr(model, 'is_loaded_in_4bit', False):
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model)
        if adapter == 'lora':
            from peft import LoraConfig
            peft_config = LoraConfig(task_type=TaskType.SEQ_CLS, **kwargs)
            model = get_peft_model(model,
                                   peft_config,
                                   adapter_name=adapter_name)
            logger.info('Custom LoRA initialization: local adapter=%s, dual_lora=%s',
                        adapter_name, dual_lora)
            _initialize_peft_lora_adapter(model,
                                          adapter_name,
                                          a_init='normal',
                                          b_init='zero')
            if dual_lora:
                model.add_adapter(global_adapter_name,
                                  copy.deepcopy(peft_config))
                _initialize_peft_lora_adapter(model,
                                              global_adapter_name,
                                              a_init='zero',
                                              b_init='zero')
        # added by me, for VeRA
        elif adapter == 'vera':
            from peft import VeraConfig
            peft_config = VeraConfig(task_type=TaskType.SEQ_CLS, **kwargs)
            model = get_peft_model(model, peft_config)
        elif adapter == 'prefix':
            from peft import PrefixTuningConfig
            peft_config = PrefixTuningConfig(task_type=TaskType.SEQ_CLS,
                                             **kwargs)
            model = get_peft_model(model, peft_config)
        elif adapter == 'prompt':
            from peft import PromptTuningConfig
            peft_config = PromptTuningConfig(task_type=TaskType.SEQ_CLS,
                                             **kwargs)
            model = get_peft_model(model, peft_config)
        elif adapter == 'p-tuning':
            from peft import PromptEncoderConfig
            peft_config = PromptEncoderConfig(task_type=TaskType.SEQ_CLS,
                                              **kwargs)
            model = get_peft_model(model, peft_config)
        else:
            raise NotImplementedError
        model.print_trainable_parameters()

    elif package == 'adapterhub':
        """
        AdapterHub: https://docs.adapterhub.ml/model_overview.html
        Support methods:
            Bottleneck Adapters
            Prefix Tuning
            LoRA
            Compacter
            Adapter Fusion
            Invertible Adapters
            Parallel block
        """
        # TODO:  After supporting adapterhub, we will move the following
        #   parameters in yaml file for users' convenient
        if adapter == 'lora':
            from transformers.adapters import LoRAConfig

            config = LoRAConfig(r=8, alpha=16)
            model.add_adapter("lora_adapter", config=config)
            model.train_adapter(['lora_adapter'])
        elif adapter == 'bottleneck':
            from transformers.adapters import AdapterConfig

            config = AdapterConfig(mh_adapter=True,
                                   output_adapter=True,
                                   reduction_factor=16,
                                   non_linearity="relu")
            model.add_adapter("bottleneck_adapter", config=config)
            model.train_adapter(['bottleneck_adapter'])
        elif adapter == 'lang':
            from transformers.adapters import PfeifferInvConfig

            config = PfeifferInvConfig()
            model.add_adapter("lang_adapter", config=config)
            model.train_adapter(['lang_adapter'])
        elif adapter == 'prefix':
            from transformers.adapters import PrefixTuningConfig

            config = PrefixTuningConfig(flat=False, prefix_length=30)
            model.add_adapter("prefix_tuning", config=config)
            model.train_adapter(['prefix_tuning'])
        elif adapter == 'compacter':
            from transformers.adapters import CompacterConfig

            config = CompacterConfig()
            model.add_adapter("dummy", config=config)
            model.train_adapter(['dummy'])
        elif adapter == 'ia_3':
            from transformers.adapters import IA3Config

            config = IA3Config()
            model.add_adapter("ia3_adapter", config=config)
            model.train_adapter(['ia3_adapter'])
        elif adapter == 'union':
            from transformers.adapters import AdapterConfig, ConfigUnion

            # TODO: configure these args in cfg
            config = ConfigUnion(
                AdapterConfig(mh_adapter=True,
                              output_adapter=False,
                              reduction_factor=16,
                              non_linearity="relu"),
                AdapterConfig(mh_adapter=False,
                              output_adapter=True,
                              reduction_factor=2,
                              non_linearity="relu"),
            )
            model.add_adapter("union_adapter", config=config)
            model.train_adapter(['union_adapter'])
        elif adapter == 'mam':
            from transformers.adapters import \
                ConfigUnion, ParallelConfig, PrefixTuningConfig

            config = ConfigUnion(
                PrefixTuningConfig(bottleneck_size=800),
                ParallelConfig(),
            )
            model.add_adapter("mam_adapter", config=config)
            model.train_adapter(['mam_adapter'])
        else:
            raise NameError(
                f"There is no adapter named {adapter} in {package}")
    else:
        raise NotImplementedError
    return model


class AdapterModel(nn.Module):
    """
    A wrapper class for a model that can use adapters for fine-tuning.

    This class inherits from torch.nn.Module and implements a wrapper for a
    model that can optionally use adapters for fine-tuning. Adapters are small
    modules that can be inserted between the layers of a pretrained model and
    trained on a specific task, while keeping the original parameters frozen.
    This class can use different adapter packages and methods, such as PEFT
    and LoRA. It also provides methods for saving and loading the model state
    dict, as well as generating text using the model.

    Attributes:
        model: A torch.nn.Module object that represents the original or
            adapted model.

    """
    def __init__(self, model, use_adapter=False, *args, **kwargs):
        super().__init__()

        self.model = None
        self.dual_lora_enabled = False
        self.local_adapter_name = kwargs.pop('local_adapter_name', 'local')
        self.global_adapter_name = kwargs.pop('global_adapter_name',
                                              'global')
        if use_adapter:
            adapter_package = kwargs.pop('adapter_package', 'peft')
            adapter_method = kwargs.pop('adapter_method', 'lora')
            self.dual_lora_enabled = bool(kwargs.pop('dual_lora', False) and
                                          adapter_package == 'peft' and
                                          adapter_method == 'lora')

            self.model = enable_adapter(
                model,
                adapter_package,
                adapter_method,
                adapter_name=self.local_adapter_name,
                dual_lora=self.dual_lora_enabled,
                global_adapter_name=self.global_adapter_name,
                **kwargs)
            if self.dual_lora_enabled:
                self.activate_client_dual_lora()
            else:
                self.set_trainable_adapter(self.local_adapter_name)
        else:
            self.model = model

    def is_dual_lora_enabled(self):
        return self.dual_lora_enabled

    def state_dict(self, *args, **kwargs):
        """重写 state_dict 使其直接返回内部 PEFT 模型的参数（无 'model.' 前缀）
        这确保客户端和服务端使用统一的 key 格式"""
        return self.model.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict=True):
        """重写 load_state_dict 使其直接加载到内部 PEFT 模型（无 'model.' 前缀）"""
        return self.model.load_state_dict(state_dict, strict=strict)

    def set_active_adapters(self, adapter_names):
        if isinstance(adapter_names, str):
            adapter_names = [adapter_names]
        adapter_names = [name for name in adapter_names if name]
        if not adapter_names:
            return

        if len(adapter_names) == 1 and hasattr(self.model, 'set_adapter'):
            self.model.set_adapter(adapter_names[0])

        for module in self.model.modules():
            if hasattr(module, 'set_adapter') and hasattr(module, 'lora_A'):
                module.set_adapter(adapter_names)

    def set_trainable_adapter(self, adapter_name=None, trainable_parts=None):
        allowed_parts = None
        if trainable_parts is not None:
            allowed_parts = {f'lora_{part}' for part in trainable_parts}

        for name, param in self.model.named_parameters():
            if 'lora_' not in name:
                continue

            should_train = adapter_name is not None and \
                adapter_key_matches(name, adapter_name)
            if should_train and allowed_parts is not None:
                should_train = any(part in name for part in allowed_parts)
            param.requires_grad = should_train

    def activate_client_dual_lora(self):
        """激活双LoRA模式：默认为阶段一，训练Local LoRA"""
        if not self.dual_lora_enabled:
            return
        self.set_active_adapters([self.global_adapter_name,
                                  self.local_adapter_name])
        self.set_trainable_adapter(self.local_adapter_name)

    def activate_phase1_local_lora(self):
        """阶段一：冻结权重矩阵和全局lora A,B。只训练本地lora A,B。"""
        if not self.dual_lora_enabled:
            return
        self.set_active_adapters([self.global_adapter_name,
                                  self.local_adapter_name])
        self.set_trainable_adapter(self.local_adapter_name)

    def activate_phase2_global_lora(self, trainable_parts=None):
        """阶段二：冻结权重矩阵和本地lora A,B。训练全局lora。

        关键修复：Phase 2 只激活 global adapter（不激活 local adapter）。
        这样 global adapter 学习的是「共享任务」，而非「弥补特定 client 的 local adapter」。
        FedAvg 平均共享的 global adapter 才是兼容的，避免了之前准确率崩溃的问题。

        Args:
            trainable_parts: 可训练的部分列表，如 ['B'] 或 ['A', 'B']。
                None 表示 A+B 都训练（向后兼容）。
        """
        if not self.dual_lora_enabled:
            return
        self.set_active_adapters([self.global_adapter_name])
        self.set_trainable_adapter(self.global_adapter_name,
                                   trainable_parts=trainable_parts)

    def activate_global_adapter(self, trainable_parts=None):
        if self.dual_lora_enabled:
            self.set_active_adapters([self.global_adapter_name])
            self.set_trainable_adapter(self.global_adapter_name,
                                       trainable_parts=trainable_parts)

    def get_adapter_state_dict(self, adapter_name, clone=False):
        adapter_state_dict = OrderedDict()
        for key, value in self.model.state_dict().items():
            if adapter_key_matches(key, adapter_name):
                adapter_state_dict[key] = value.detach().clone() if clone else value
        return adapter_state_dict

    def load_adapter_state_dict(self, state_dict, target_adapter_name):
        """将给定参数加载到目标 adapter，替换当前参数
        
        Args:
            state_dict: 要加载的 adapter 参数（keys 中包含 source adapter 名称）
            target_adapter_name: 目标 adapter 名称（如 'local' 或 'global'）
        """
        source_adapter_name = None
        for key in state_dict.keys():
            if 'lora_A' in key or 'lora_B' in key:
                parts = key.split('.')
                for i, part in enumerate(parts):
                    if part in ('lora_A', 'lora_B') and i + 1 < len(parts):
                        candidate = parts[i + 1]
                        if candidate in (self.local_adapter_name, self.global_adapter_name):
                            source_adapter_name = candidate
                            break
                if source_adapter_name:
                    break
        
        if source_adapter_name is None:
            if any(f'.{self.local_adapter_name}.' in key for key in state_dict.keys()):
                source_adapter_name = self.local_adapter_name
            elif any(f'.{self.global_adapter_name}.' in key for key in state_dict.keys()):
                source_adapter_name = self.global_adapter_name
            else:
                logger.warning(f"[AdapterModel] 无法检测 state_dict 的 source adapter，直接加载")
                self.model.load_state_dict(state_dict, strict=False)
                return
        
        remapped_dict = remap_adapter_state_dict_keys(
            state_dict, 
            source_adapter=source_adapter_name,
            target_adapter=target_adapter_name
        )
        self.model.load_state_dict(remapped_dict, strict=False)

    def initialize_global_from_local(self):
        """用 local adapter 参数初始化 global adapter，避免零初始化问题"""
        local_params = self.get_adapter_state_dict(self.local_adapter_name, clone=True)
        remapped_dict = remap_adapter_state_dict_keys(
            local_params,
            source_adapter=self.local_adapter_name,
            target_adapter=self.global_adapter_name
        )
        self.model.load_state_dict(remapped_dict, strict=False)

    def get_broadcast_state_dict(self):
        if self.dual_lora_enabled:
            return self.get_adapter_state_dict(self.global_adapter_name)
        adapter_state_dict = OrderedDict()
        for key, value in self.model.state_dict().items():
            if 'lora_' in key:
                adapter_state_dict[key] = value
        return adapter_state_dict

    def remap_adapter_state_dict(self, state_dict, source_adapter,
                                 target_adapter):
        return remap_adapter_state_dict_keys(state_dict, source_adapter,
                                             target_adapter)

    def forward(self, *args, **kwargs):
        """Calls the forward method of the wrapped model."""
        return self.model.forward(*args, **kwargs)

    def generate(self, *args, **kwargs):
        """
        Calls the generate method of the wrapped model.

        Args:
            *args: Positional arguments to pass to the model's generate method.
            **kwargs: Keyword arguments to pass to the model's generate method.

        Returns:
            The output of the model's generate method.
        """
        try:
            res = self.model.generate(*args, **kwargs)
        except RuntimeError as e:
            # When does evaluation in HELM,
            # half precision will cause RuntimeError,
            # the following solves it
            if 'do_sample' in kwargs.keys():
                del kwargs['do_sample']
                res = self.model.generate(*args, **kwargs)
            else:
                raise RuntimeError(e)
        return res

    def state_dict(self, return_trainable=True, *args, **kwargs):
        """
        Returns the state dict of the wrapped model.

        Args:
            return_trainable: A boolean indicating whether to return only the
                trainable parameters of the model. Default is True.
            *args: Additional positional arguments to pass to the model's
                state_dict method.
            **kwargs: Additional keyword arguments to pass to the model's
                state_dict method.

        Returns:
            A dictionary containing the state dict of the model. If
            return_trainable is True, only the parameters that require grad are
            included. Otherwise, all parameters are included.
        """
        if return_trainable:
            return self.get_trainable_state_dict()
        else:
            return self.model.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict=False):
        """
        Loads the state dict into the wrapped model.

        Args:
            state_dict: A dictionary containing the state dict to load into
                the model.
            strict: A boolean indicating whether to strictly enforce that the
                keys in state_dict match the keys returned by this module’s
                state_dict() function. Default is False.
        """
        return self.model.load_state_dict(state_dict, strict=False)

    def get_trainable_state_dict(self):
        """
        Returns only the trainable parameters of the wrapped model.

        This method can be used to get only the parameters that require grad,
        such as adapters or task-specific layers.

        Returns:
            A dictionary containing the state dict of the trainable parameters
            of the model.
        """
        grad_params = []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                grad_params.append(name)
        model_state_dict = self.model.state_dict()
        new_state_dict = OrderedDict()
        for k, v in model_state_dict.items():
            if k in grad_params:
                new_state_dict[k] = v
        return new_state_dict

    def save_model(self, path, state=0):
        """
        Saves the model state dict and the current round to a file.

        Args:
            path: A string representing the file path to save the model to.
            state: An integer representing the current round of training or
                evaluation. Default is 0.

        """
        ckpt = {'cur_round': state, 'model': self.model.state_dict()}
        torch.save(ckpt, path)
