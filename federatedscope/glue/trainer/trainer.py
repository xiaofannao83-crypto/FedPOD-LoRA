# ...existing code...
import types
from contextlib import nullcontext
# ...existing code...
import torch
# ...existing code...

import json as _json_sim
import os as _os_sim

def _lora_cosine_sim(vec1, vec2):
    """计算余弦相似度"""
    v1 = vec1.flatten().float()
    v2 = vec2.flatten().float()
    n1 = torch.norm(v1)
    n2 = torch.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    return (torch.dot(v1, v2) / (n1 * n2)).item()

def _find_dual_lora_model(model, depth=0, verbose=True):
    """递归查找启用dual_lora的模型"""
    if depth == 0 and verbose:
        logger.info(f"[LoRA-Sim] 开始查找, 顶层模型类型: {type(model).__name__}")
        dict_flag = model.__dict__.get('dual_lora_enabled', 'NOT_IN_DICT')
        getattr_flag = getattr(model, 'dual_lora_enabled', 'GETATTR_FAILED')
        logger.info(f"[LoRA-Sim] __dict__中dual_lora_enabled: {dict_flag}")
        logger.info(f"[LoRA-Sim] getattr dual_lora_enabled: {getattr_flag}")

    dual_flag = model.__dict__.get('dual_lora_enabled', None)
    if dual_flag is None:
        try:
            dual_flag = getattr(model, 'dual_lora_enabled', None)
        except Exception:
            dual_flag = None

    if dual_flag is True:
        return model

    if depth < 5:
        for attr_name in ['model', 'base_model', '_model', 'module', 'peft_model']:
            try:
                sub = getattr(model, attr_name, None)
            except Exception:
                continue
            if sub is not None and sub is not model:
                if verbose and depth < 2:
                    logger.info(f"[LoRA-Sim] 检查 .{attr_name} -> 类型: {type(sub).__name__}")
                result = _find_dual_lora_model(sub, depth + 1, verbose)
                if result is not None:
                    return result
    return None

def _extract_lora_by_adapter(state_dict, local_name, global_name):
    """按adapter名称提取LoRA参数"""
    local_p = {}
    global_p = {}
    lt = f'.{local_name}.'
    gt = f'.{global_name}.'
    for key, value in state_dict.items():
        if 'lora_' not in key:
            continue
        if lt in key:
            local_p[key] = value
        elif gt in key:
            global_p[key] = value
    return local_p, global_p

def _detect_adapter_names(state_dict, expected_global='global'):
    """从state_dict自动检测adapter名称"""
    adapter_names = set()
    for key in state_dict:
        if 'lora_A' in key or 'lora_B' in key:
            parts = key.split('.')
            for i, p in enumerate(parts):
                if p in ('lora_A', 'lora_B') and i + 1 < len(parts):
                    adapter_names.add(parts[i + 1])
    local_candidates = [n for n in adapter_names if n != expected_global]
    local_name = local_candidates[0] if local_candidates else 'default'
    return local_name, expected_global

def hook_on_fit_start_record_lora_state(ctx):
    """训练开始前记录LoRA状态 - 已禁用"""
    return

def hook_on_fit_end_compute_lora_similarity(ctx):
    """训练结束后计算LoRA余弦相似度 - 已禁用"""
    return

LORA_SIMILARITY_MONITOR_AVAILABLE = False
# ============================================

def _sync_optimizer_params(ctx):
    """
    当双LoRA的阶段切换时，同步优化器的 param_groups 到当前 trainable 的参数。
    
    阶段一：optimizer 应持有 local adapter 参数
    阶段二：optimizer 应持有 global adapter 参数
    
    由于 PyTorch optimizer 在创建时固定了 param_groups，阶段切换后必须手动更新。
    """
    if not hasattr(ctx, 'optimizer') or ctx.optimizer is None:
        return
    
    new_trainable_params = [p for p in ctx.model.parameters() if p.requires_grad]
    if len(new_trainable_params) == 0:
        logger.warning("[Trainer] _sync_optimizer_params: 没有可训练参数")
        return
    
    old_param_count = len(ctx.optimizer.param_groups[0]['params'])
    
    current_opt_params = set(id(p) for p in ctx.optimizer.param_groups[0]['params'])
    new_params = set(id(p) for p in new_trainable_params)
    
    if current_opt_params == new_params:
        return
    
    saved_config = {}
    for key in ['lr', 'betas', 'eps', 'weight_decay', 'amsgrad', 'maximize']:
        if key in ctx.optimizer.param_groups[0]:
            saved_config[key] = ctx.optimizer.param_groups[0][key]
    
    ctx.optimizer.param_groups[0]['params'] = new_trainable_params
    
    for key, value in saved_config.items():
        ctx.optimizer.param_groups[0][key] = value
    
    logger.info(f"[Trainer] 已同步优化器: 参数从 {old_param_count} 个变更为 {len(new_trainable_params)} 个")
# ========================================

def _fs_is_oom(e: Exception) -> bool:
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()

def _fs_enable_ckpt(model):
    for m in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
        if m is None:
            continue
        try:
            if hasattr(m, "gradient_checkpointing_enable"):
                m.gradient_checkpointing_enable()
        except Exception:
            pass
        try:
            if hasattr(m, "config"):
                m.config.use_cache = False
        except Exception:
            pass

def _fs_oom_safe_forward(forward_fn, kwargs):
    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    bound_obj = getattr(forward_fn, "__self__", None)
    cached_amp = getattr(bound_obj, "_fs_cached_amp", None)
    cached_micro_bs = getattr(bound_obj, "_fs_cached_micro_bs", None)

    def _run(call_kwargs, amp=False):
        if amp and torch.cuda.is_available():
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                return forward_fn(**call_kwargs)
        return forward_fn(**call_kwargs)

    def _build_sub(call_kwargs, mb):
        ids = call_kwargs.get("input_ids", None)
        if ids is None:
            return call_kwargs
        total = ids.size(0)
        if mb >= total:
            return call_kwargs
        sub = {}
        for k, v in call_kwargs.items():
            if torch.is_tensor(v) and v.dim() > 0 and v.size(0) == total:
                sub[k] = v[:mb]
            else:
                sub[k] = v
        return sub

    # If we already found a safe micro-batch, reuse it directly.
    if cached_micro_bs is not None:
        try:
            sub = _build_sub(kwargs, int(cached_micro_bs))
            return _run(sub, amp=True)
        except RuntimeError as e:
            if not _fs_is_oom(e):
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Reuse previously successful AMP mode to avoid repeated fp32 OOM attempts.
    if cached_amp and torch.cuda.is_available():
        try:
            return _run(kwargs, amp=True)
        except RuntimeError as e:
            if not _fs_is_oom(e):
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    try:
        return _run(kwargs, amp=False)
    except RuntimeError as e:
        if not _fs_is_oom(e):
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    try:
        out = _run(kwargs, amp=True)
        if bound_obj is not None:
            setattr(bound_obj, "_fs_cached_amp", True)
        return out
    except RuntimeError as e:
        if not _fs_is_oom(e):
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _fs_enable_ckpt(getattr(forward_fn, "__self__", None))
    try:
        out = _run(kwargs, amp=True)
        if bound_obj is not None:
            setattr(bound_obj, "_fs_cached_amp", True)
        return out
    except RuntimeError as e:
        if not _fs_is_oom(e):
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ids = kwargs.get("input_ids", None)
    if ids is None:
        raise RuntimeError("OOM fallback requires input_ids")
    total = ids.size(0)
    mb = min(8, total)

    # Final fallback: run a smaller effective batch for this step.
    while True:
        try:
            sub = _build_sub(kwargs, mb)
            out = _run(sub, amp=True)
            if bound_obj is not None:
                setattr(bound_obj, "_fs_cached_micro_bs", mb)
            if mb < total:
                logger.warning("OOM fallback active: effective micro-batch=%s (original=%s)",
                               mb, total)
            return out
        except RuntimeError as e:
            if (not _fs_is_oom(e)) or mb == 1:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mb = max(1, mb // 2)


import logging
try:
    import deepspeed
    from deepspeed import DeepSpeedEngine
except:
    deepspeed = None
    DeepSpeedEngine = None
from federatedscope.register import register_trainer
from federatedscope.core.trainers import GeneralTorchTrainer
from federatedscope.core.trainers.context import CtxVar
from federatedscope.core.trainers.enums import MODE, LIFECYCLE
from federatedscope.core.monitors.monitor import Monitor
from federatedscope.core.auxiliaries.optimizer_builder import get_optimizer
from federatedscope.core.auxiliaries.scheduler_builder import get_scheduler
from federatedscope.glue.model.adapter_builder import AdapterModel
from federatedscope.llm.model.adapter_builder import adapter_key_matches
from federatedscope.core.privacy.laplace_noise import get_laplace_mechanism
import numpy as np
import gc

logger = logging.getLogger(__name__)


def _unwrap_model(model):
    return model.model if isinstance(model, AdapterModel) else model


def _is_offloaded_or_meta_model(model):
    base_model = _unwrap_model(model)
    if getattr(base_model, 'hf_device_map', None):
        return True
    try:
        return any(getattr(param, 'is_meta', False)
                   for param in base_model.parameters())
    except Exception:
        return False


def _resolve_model_input_device(model, fallback_device):
    base_model = _unwrap_model(model)
    try:
        embed = base_model.get_input_embeddings()
        if embed is not None and hasattr(embed, 'weight') and \
                embed.weight is not None:
            return embed.weight.device
    except Exception:
        pass
    return fallback_device


class GLUETrainer(GeneralTorchTrainer):
    def __init__(self, **kwargs):
        cfg = kwargs.get('cfg', kwargs.get('config'))
        model = kwargs.get('model')
        data = kwargs.get('data')
        device = kwargs.get('device')
        monitor = kwargs.get('monitor')
        
        self.privacy_enabled = cfg.federate.privacy_enabled if cfg and hasattr(cfg.federate, 'privacy_enabled') else False
        self.laplace_epsilon = cfg.federate.laplace_epsilon if cfg and hasattr(cfg.federate, 'laplace_epsilon') else 1.5
        self.privacy_mechanism = None
        if self.privacy_enabled:
            self.privacy_mechanism = get_laplace_mechanism(epsilon=self.laplace_epsilon)
            logger.info(f"隐私保护已启用: 拉普拉斯噪声，ε={self.laplace_epsilon}")
        
        super(GLUETrainer, self).__init__(model, data, device, cfg, monitor=monitor)
        
        self.data_manager = data
        self.available_datasets = {}
        self.current_dataset = None
        self.original_batch_size = getattr(cfg.train, 'batch_size', 32) if cfg and hasattr(cfg, 'train') else 32
        self.current_batch_size = self.original_batch_size
        self.memory_usage_history = []
        self.memory_warning_threshold = 0.8
        self.memory_critical_threshold = 0.9

        self.local_train_eval_interval = 20
        if cfg is not None and hasattr(cfg, 'eval') and \
                hasattr(cfg.eval, 'local_train_eval_interval'):
            try:
                self.local_train_eval_interval = int(
                    cfg.eval.local_train_eval_interval)
            except Exception:
                logger.warning(
                    "local_train_eval_interval 配置无效，使用默认值 20")
                self.local_train_eval_interval = 100

        self._run_local_train_eval_this_round = True

        self._cached_glue_task = None
        
        if data:
            self._initialize_datasets()

    def _should_run_local_train_eval(self, ctx):
        """
        仅对 train split 按轮次控制本地训练集评估频率。
        其他 split (val/test) 保持每次都评估。
        """
        cur_split = getattr(ctx, 'cur_split', None)
        if cur_split != MODE.TRAIN:
            return True

        interval = int(getattr(self, 'local_train_eval_interval', 20))
        if interval <= 0:
            return False
        if interval == 1:
            return True

        round_id = getattr(ctx, 'cur_round', None)
        if round_id is None:
            return True

        return int(round_id) % interval == 0

    @staticmethod
    def _compute_glue_metric(task_name, predictions, references):
        """直接计算 GLUE 指标，避免 datasets.load_metric 的加载开销和警告。

        支持所有 GLUE 任务：sst2, qnli, rte, wnli, mnli*, mrpc, qqp, stsb, cola, hans。
        惰性导入 scipy/sklearn，仅在需要时才加载。
        """
        if task_name in (
            "sst2", "qnli", "rte", "wnli",
            "mnli", "mnli_mismatched", "mnli_matched", "hans",
        ):
            return {"accuracy": float((np.array(predictions) == np.array(references)).mean())}

        if task_name in ("mrpc", "qqp"):
            from sklearn.metrics import f1_score
            preds = np.array(predictions)
            refs = np.array(references)
            return {
                "accuracy": float((preds == refs).mean()),
                "f1": float(f1_score(y_true=refs, y_pred=preds)),
            }

        if task_name == "stsb":
            from scipy.stats import pearsonr, spearmanr
            return {
                "pearson": float(pearsonr(predictions, references)[0]),
                "spearmanr": float(spearmanr(predictions, references)[0]),
            }

        if task_name == "cola":
            from sklearn.metrics import matthews_corrcoef
            return {
                "matthews_correlation": float(matthews_corrcoef(references, predictions))
            }

        raise KeyError(
            f"Unknown GLUE task: {task_name}. "
            f"Expected one of: sst2, qnli, rte, wnli, mnli, mnli_matched, "
            f"mnli_mismatched, mrpc, qqp, stsb, cola, hans."
        )

    def _get_cached_task_name(self, ctx):
        """缓存并返回当前任务名，避免重复解析 data.type 字符串。"""
        if self._cached_glue_task is None:
            self._cached_glue_task = ctx.cfg.data.type.split('@')[0]
        return self._cached_glue_task
    def _hook_on_fit_start_numerical_precision(self, ctx):
        if self.cfg.train.is_enable_half:
            if not ctx.cfg.llm.deepspeed.use:
                ctx.model = ctx.model.half()

    def _hook_on_fit_start_init(self, ctx):
        if ctx.cfg.llm.deepspeed.use:
            # Enable deepspeed
            # TODO: save ctx.optimizer and ctx.scheduler
            # TODO: should clients share the same `ctx.model_engine`?
            assert deepspeed is not None, "Please install deepspeed."
            if not hasattr(ctx, 'model_engine'):
                ctx.model_engine, ctx.optimizer, _, ctx.scheduler = \
                    deepspeed.initialize(
                        config=ctx.cfg.llm.deepspeed.ds_config,
                        model=ctx.model,
                        model_parameters=filter(lambda p: p.requires_grad,
                                                ctx.model.parameters()),
                    )
            # Enable all cards from 0
            ctx.device = ctx.model_engine.local_rank
            if ctx.cfg.train.is_enable_half:
                ctx.fp16 = ctx.model_engine.fp16_enabled()
        else:
            # prepare model and optimizer
            if _is_offloaded_or_meta_model(ctx.model):
                logger.info('Skip ctx.model.to(%s): GLUE model is offloaded '
                            'or contains meta tensors.', ctx.device)
            else:
                ctx.model.to(ctx.device)
            if ctx.cur_mode in [MODE.TRAIN, MODE.FINETUNE]:
                # Persist optimizer/scheduler across rounds so that LR
                # schedules (warmup, cosine decay, etc.) can complete their
                # full cycle instead of restarting every round.
                opt_key = f'_persistent_optimizer_{ctx.cur_mode}'
                sch_key = f'_persistent_scheduler_{ctx.cur_mode}'
                if not hasattr(self, opt_key) or getattr(self, opt_key) is None:
                    setattr(self, opt_key,
                            get_optimizer(ctx.model,
                                          **ctx.cfg[ctx.cur_mode].optimizer))
                    setattr(self, sch_key,
                            get_scheduler(getattr(self, opt_key),
                                          **ctx.cfg[ctx.cur_mode].scheduler))
                ctx.optimizer = getattr(self, opt_key)
                ctx.scheduler = getattr(self, sch_key)

        import time

        self.fit_start_time = time.time()

        # prepare statistics
        ctx.loss_batch_total = CtxVar(0., LIFECYCLE.ROUTINE)
        ctx.loss_regular_total = CtxVar(0., LIFECYCLE.ROUTINE)
        ctx.num_samples = CtxVar(0, LIFECYCLE.ROUTINE)
        ctx.ys_true = CtxVar([], LIFECYCLE.ROUTINE)
        ctx.ys_pred = CtxVar([], LIFECYCLE.ROUTINE)    # modified by me, for GLUE


        self._run_local_train_eval_this_round = \
            self._should_run_local_train_eval(ctx)

        is_cuda = torch.cuda.is_available() and (
            (hasattr(ctx.device, 'type') and ctx.device.type == 'cuda') or
            str(ctx.device).startswith('cuda'))
        if is_cuda:
            torch.cuda.empty_cache()
            gc.collect()
            initial_memory = torch.cuda.memory_allocated() / 1024**3  # GB
            logger.info(f"训练开始时显存使用: {initial_memory:.3f} GB")
            self.memory_usage_history.append({
                'round': ctx.state if hasattr(ctx, 'state') else 0,
                'memory_usage_gb': initial_memory,
                'batch_size': self.current_batch_size
            })

            if not hasattr(self, 'performance_history'):
                self.performance_history = []
                self.resource_usage_history = []

        if not hasattr(ctx, 'lora_fusion_weights'):
            ctx.lora_fusion_weights = {
                'local': 0.7,
                'global': 0.3
            }

        if self.current_dataset:
            self.switch_dataset(self.current_dataset)
            logger.info(f"已切换到数据集: {self.current_dataset}")

        self.local_models = {}

        if not hasattr(ctx, 'hooks_on_batch_forward_inference'):
            ctx.hooks_on_batch_forward_inference = []
        if self._hook_on_batch_forward_inference not in \
                ctx.hooks_on_batch_forward_inference:
            ctx.hooks_on_batch_forward_inference.append(
                self._hook_on_batch_forward_inference)

        self.grad_accum_steps = ctx.cfg.train.grad_accum_steps if \
            hasattr(ctx.cfg.train, 'grad_accum_steps') else 1

    def _hook_on_batch_forward(self, ctx):
        if hasattr(self, 'current_batch_size'):
            pass
            
        model_input_device = _resolve_model_input_device(ctx.model,
                                                         ctx.device)
        input_ids = ctx.data_batch['input_ids'].to(model_input_device)
        labels = ctx.data_batch['label'].to(model_input_device)
        attention_mask = ctx.data_batch['attention_mask'].to(
            model_input_device)
        token_type_ids = ctx.data_batch.get('token_type_ids', None)
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(model_input_device)

        forward_fn = ctx.model_engine if (
            ctx.cfg.llm.deepspeed.use and hasattr(ctx, 'model_engine') and
            ctx.model_engine is not None
        ) else ctx.model

        outputs = _fs_oom_safe_forward(
            forward_fn,
            dict(input_ids=input_ids,
                 labels=labels,
                 attention_mask=attention_mask,
                 token_type_ids=token_type_ids))

        if getattr(outputs, 'logits', None) is not None and \
                outputs.logits.size(0) != labels.size(0):
            eff_bs = outputs.logits.size(0)
            labels = labels[:eff_bs]

        preds = outputs.logits.argmax(dim=-1)  # modified by me, for GLUE
        loss = outputs.loss
        if torch.isnan(loss):
            ctx.skip_this_batch = CtxVar(True, LIFECYCLE.BATCH)
            logger.warning('Skip the batch due to the loss is NaN, '
                           'it may be caused by exceeding the precision or '
                           'invalid labels.')
        else:
            ctx.skip_this_batch = CtxVar(False, LIFECYCLE.BATCH)

        ctx.y_true = CtxVar(labels, LIFECYCLE.BATCH)
        ctx.y_pred = CtxVar(preds, LIFECYCLE.BATCH)

        ctx.loss_batch = CtxVar(loss, LIFECYCLE.BATCH)
        ctx.batch_size = CtxVar(len(labels), LIFECYCLE.BATCH)
        
    def _hook_on_batch_forward_inference(self, ctx):
        """推理钩子：评估时只使用全局LoRA（避免local LoRA过拟合导致准确率崩溃）"""
        model_input_device = _resolve_model_input_device(ctx.model,
                                                         ctx.device)
        input_ids = ctx.data_batch['input_ids'].to(model_input_device)
        labels = ctx.data_batch['label'].to(model_input_device) \
            if 'label' in ctx.data_batch else None
        attention_mask = ctx.data_batch['attention_mask'].to(
            model_input_device)
        token_type_ids = ctx.data_batch.get('token_type_ids', None)
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(model_input_device)

        forward_fn = ctx.model_engine if (
            ctx.cfg.llm.deepspeed.use and hasattr(ctx, 'model_engine') and
            ctx.model_engine is not None
        ) else ctx.model

        with torch.no_grad():
            if hasattr(ctx.model, 'is_dual_lora_enabled') and ctx.model.is_dual_lora_enabled():
                ctx.model.set_active_adapters([ctx.model.global_adapter_name])

            outputs = _fs_oom_safe_forward(
                forward_fn,
                dict(input_ids=input_ids,
                     attention_mask=attention_mask,
                     token_type_ids=token_type_ids,
                     labels=labels))

            logits = outputs.logits
            preds = logits.argmax(dim=-1)

            if labels is not None and logits.size(0) != labels.size(0):
                labels = labels[:logits.size(0)]

            loss = None
            if labels is not None:
                label_smoothing = getattr(ctx.cfg.criterion, 'label_smoothing', 0.0)
                if label_smoothing is None or label_smoothing <= 0:
                    label_smoothing = getattr(ctx.cfg.model, 'label_smoothing', 0.0)
                if hasattr(outputs, 'loss') and label_smoothing <= 0:
                    loss = outputs.loss
                else:
                    loss_fn = torch.nn.CrossEntropyLoss(
                        label_smoothing=label_smoothing if label_smoothing > 0 else 0.0)
                    loss = loss_fn(logits, labels)

                if loss is not None and torch.isnan(loss):
                    ctx.skip_this_batch = CtxVar(True, LIFECYCLE.BATCH)
                    return
                else:
                    ctx.skip_this_batch = CtxVar(False, LIFECYCLE.BATCH)
            else:
                ctx.skip_this_batch = CtxVar(False, LIFECYCLE.BATCH)

            ctx.y_true = CtxVar(labels, LIFECYCLE.BATCH) if labels is not None else None
            ctx.y_pred = CtxVar(preds, LIFECYCLE.BATCH)

            if loss is not None:
                ctx.loss_batch = CtxVar(loss, LIFECYCLE.BATCH)
            ctx.batch_size = CtxVar(logits.size(0), LIFECYCLE.BATCH)

    def _hook_on_batch_backward(self, ctx):
        if ctx.skip_this_batch:
            return

        base_mu = getattr(ctx.cfg.fedprox, 'mu', None)
        if base_mu is None or base_mu == 0.0:
            base_mu = 0.05
        constrain_parts = getattr(ctx.cfg.fedprox, 'constrain_parts', None)
        if constrain_parts is None or constrain_parts not in ('AB', 'A', 'B'):
            constrain_parts = 'AB'

        proximal_lambda = base_mu

        if not ctx.cfg.llm.deepspeed.use and proximal_lambda > 0:
            proximal_reg = 0.0
            effective_mu = 0.0
            matched_count = 0
            current_phase = getattr(ctx, 'current_training_phase', 1)

            if current_phase == 2 and hasattr(ctx, 'global_lora_params'):
                effective_mu = proximal_lambda * 0.5
                constrain_a = 'A' in constrain_parts
                constrain_b = 'B' in constrain_parts
                global_name = ctx.model.global_adapter_name
                matched_count = 0
                for name, param in ctx.model.named_parameters():
                    if param.requires_grad and 'lora_' in name:
                        if 'lora_A' in name and not constrain_a:
                            continue
                        if 'lora_B' in name and not constrain_b:
                            continue
                        if adapter_key_matches(name, global_name):
                            anchor_key = name
                            if anchor_key not in ctx.global_lora_params and anchor_key.startswith('model.'):
                                anchor_key_no_prefix = anchor_key[len('model.'):]
                                if anchor_key_no_prefix in ctx.global_lora_params:
                                    anchor_key = anchor_key_no_prefix
                            if anchor_key in ctx.global_lora_params:
                                proximal_reg += torch.norm(
                                    param - ctx.global_lora_params[anchor_key].to(param.device)) ** 2
                                matched_count += 1
                if matched_count == 0:
                    logger.warning("[Proximal] Phase 2: NO params matched for proximal constraint!")
                else:
                    normalized_reg = proximal_reg.item() / max(matched_count, 1)
                    constraint_strength = effective_mu * normalized_reg
                    logger.debug(f"[Proximal] Phase 2: matched {matched_count} params, "
                                f"effective_mu={effective_mu}, proximal_reg={proximal_reg.item():.6f}, "
                                f"normalized_reg={normalized_reg:.6f}, constraint={constraint_strength:.6f}")

            elif current_phase == 1:
                has_local_anchor = hasattr(ctx, 'local_lora_params') and ctx.local_lora_params
                if not has_local_anchor:
                    logger.warning("[Proximal] Phase 1: local_lora_params NOT available, skipping constraint!")
                else:
                    effective_mu = proximal_lambda
                    constrain_a = 'A' in constrain_parts
                    constrain_b = 'B' in constrain_parts
                    local_name = ctx.model.local_adapter_name
                    matched_count = 0
                    for name, param in ctx.model.named_parameters():
                        if param.requires_grad and 'lora_' in name:
                            if 'lora_A' in name and not constrain_a:
                                continue
                            if 'lora_B' in name and not constrain_b:
                                continue
                            if adapter_key_matches(name, local_name):
                                anchor_key = name
                                if anchor_key not in ctx.local_lora_params and anchor_key.startswith('model.'):
                                    anchor_key_no_prefix = anchor_key[len('model.'):]
                                    if anchor_key_no_prefix in ctx.local_lora_params:
                                        anchor_key = anchor_key_no_prefix
                                if anchor_key in ctx.local_lora_params:
                                    anchor = ctx.local_lora_params[anchor_key].to(param.device)
                                    diff = param - anchor
                                    proximal_reg = proximal_reg + torch.sum(diff ** 2)
                                    matched_count += 1
                    
                    if matched_count == 0:
                        grad_lora_keys = [n for n, p in ctx.model.named_parameters() if p.requires_grad and 'lora_' in n]
                        anchor_keys_sample = list(ctx.local_lora_params.keys())[:5] if hasattr(ctx, 'local_lora_params') else []
                        logger.warning(f"[Proximal] Phase 1: NO params matched! "
                                       f"grad_lora_keys={grad_lora_keys[:5]}, "
                                       f"anchor_keys_sample={anchor_keys_sample}")
                    else:
                        normalized_reg = proximal_reg.item() / max(matched_count, 1)
                        constraint_strength = effective_mu * normalized_reg
                        logger.debug(f"[Proximal] Phase 1: matched {matched_count} params, "
                                    f"effective_mu={effective_mu}, proximal_reg={proximal_reg.item():.6f}, "
                                    f"normalized_reg={normalized_reg:.6f}, constraint={constraint_strength:.6f}")

            if proximal_reg > 0 and effective_mu > 0:
                ctx.loss_batch = ctx.loss_batch + effective_mu * proximal_reg

        if ctx.cfg.llm.deepspeed.use:
            ctx.model_engine.backward(ctx.loss_task)
            ctx.model_engine.step()
        else:
            ctx.optimizer.zero_grad()
            ctx.loss_task.backward()

            if ctx.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(ctx.model.parameters(),
                                               ctx.grad_clip)

            ctx.optimizer.step()

        if ctx.scheduler is not None:
            ctx.scheduler.step()

    def _hook_on_batch_end(self, ctx):
        if ctx.skip_this_batch:
            if ctx.cfg.llm.retry_on_nan_loss:
                # Retry with new data in train and finetune
                if ctx.cur_mode == MODE.TRAIN:
                    self._run_batch(self.hooks_in_train, run_step=1)
                elif ctx.cur_mode == MODE.FINETUNE:
                    self._run_batch(self.hooks_in_ft, run_step=1)
            return
        
        model_supports_dual_lora = (
            hasattr(ctx.model, 'is_dual_lora_enabled') and
            ctx.model.is_dual_lora_enabled()
        )
        if model_supports_dual_lora:
            if not hasattr(ctx, 'dual_lora_enabled') or not ctx.dual_lora_enabled:
                ctx.dual_lora_enabled = True
                ctx.current_training_phase = 1
                local_update_steps = getattr(ctx.cfg.train, 'local_update_steps', 10)
                ctx.phase1_steps = max(1, local_update_steps // 3)
                ctx.phase2_steps = local_update_steps - ctx.phase1_steps
                ctx.local_lora_params = ctx.model.get_adapter_state_dict(
                    ctx.model.local_adapter_name, clone=True)
                ctx.model.activate_phase1_local_lora()
                _sync_optimizer_params(ctx)
                logger.info(f"[Trainer] 自动初始化双LoRA: phase1_steps={ctx.phase1_steps}, "
                            f"phase2_steps={ctx.phase2_steps}")
            
            current_batch = getattr(ctx, 'cur_batch_i', 0)
            if current_batch == 0 and ctx.current_training_phase == 1:
                _sync_optimizer_params(ctx)
            phase1_steps = getattr(ctx, 'phase1_steps', 0)
            
            if ctx.current_training_phase == 1 and current_batch + 1 >= phase1_steps:
                logger.info(f"[Trainer] 完成阶段一，切换到阶段二：训练全局LoRA")
                ctx.current_training_phase = 2

                if hasattr(ctx.model, 'activate_phase2_global_lora'):
                    constrain_parts = getattr(ctx.cfg.fedprox, 'constrain_parts', None)
                    if constrain_parts is None or constrain_parts not in ('AB', 'A', 'B'):
                        constrain_parts = 'AB'
                    trainable_parts = list(constrain_parts)  # 'AB'→['A','B'], 'B'→['B'], 'A'→['A']
                    ctx.model.activate_phase2_global_lora(trainable_parts=trainable_parts)
                
                if not getattr(ctx, 'global_adapter_initialized_from_server', False):
                    if hasattr(ctx.model, 'initialize_global_from_local'):
                        ctx.model.initialize_global_from_local()
                        logger.info("[Trainer] 首次初始化：用 local adapter 参数初始化 global adapter")
                    elif hasattr(ctx.model, 'get_adapter_state_dict') and hasattr(ctx.model, 'load_adapter_state_dict'):
                        local_params = ctx.model.get_adapter_state_dict(ctx.model.local_adapter_name, clone=True)
                        ctx.model.load_adapter_state_dict(local_params, ctx.model.global_adapter_name)
                        logger.info("[Trainer] 首次初始化：用 local adapter 参数初始化 global adapter")
                    if hasattr(ctx, 'global_lora_params'):
                        ctx.global_lora_params = ctx.model.get_adapter_state_dict(
                            ctx.model.global_adapter_name, clone=True)
                        logger.info("[Trainer] Round 0: 已更新 global_lora_params 锚点（initialize_global_from_local 后）")
                
                _sync_optimizer_params(ctx)
        
        is_cuda = torch.cuda.is_available() and (hasattr(ctx.device, 'type') and ctx.device.type == 'cuda' or str(ctx.device).startswith('cuda'))
        if is_cuda:
            current_memory = torch.cuda.memory_allocated() / 1024**3  # GB
            
            if len(self.memory_usage_history) > 0:
                last_memory = self.memory_usage_history[-1]['memory_usage_gb']
                if current_memory - last_memory > 1.0:
                    new_batch_size = max(1, int(self.current_batch_size * 0.7))
                    logger.warning(f"显存增长过快，紧急调整批次大小从 {self.current_batch_size} 到 {new_batch_size}")
                    self.current_batch_size = new_batch_size
                    torch.cuda.empty_cache()
                    gc.collect()
        
        # update statistics
        ctx.num_samples += ctx.batch_size
        ctx.loss_batch_total += ctx.loss_batch.item() * ctx.batch_size
        ctx.loss_regular_total += float(ctx.get("loss_regular", 0.))
        # cache label for evaluate, use extend not append
        if self._run_local_train_eval_this_round:
            ctx.ys_true.extend(ctx.y_true.detach().cpu().numpy())
            ctx.ys_pred.extend(ctx.y_pred.detach().cpu().numpy())
        
    def _hook_on_fit_end(self, ctx):
        """
        在训练结束时执行迭代验证和性能监控
        1. 记录训练结束时的资源使用情况（显存、内存等）
        2. 执行迭代验证，评估模型性能
        3. 监控性能指标并记录到历史
        4. 根据验证结果调整训练策略（如批次大小、学习率等）
        """
        import time
        
        fit_end_time = time.time()
        training_duration = fit_end_time - getattr(self, 'fit_start_time', fit_end_time)
        
        if not hasattr(self, 'performance_history'):
            self.performance_history = []
            self.resource_usage_history = []
        
        is_cuda = torch.cuda.is_available() and (hasattr(ctx.device, 'type') and ctx.device.type == 'cuda' or str(ctx.device).startswith('cuda'))
        if is_cuda:
            final_memory = torch.cuda.memory_allocated() / 1024**3  # GB
            peak_memory = torch.cuda.max_memory_allocated() / 1024**3  # GB
            logger.info(f"训练结束时显存使用: {final_memory:.3f} GB, 峰值显存: {peak_memory:.3f} GB")
            
            self.resource_usage_history.append({
                'round': ctx.state if hasattr(ctx, 'state') else 0,
                'memory_usage_gb': final_memory,
                'peak_memory_gb': peak_memory,
                'batch_size': self.current_batch_size,
                'training_duration_seconds': training_duration,
                'samples_processed': ctx.num_samples if hasattr(ctx, 'num_samples') else 0
            })
            
            self._adjust_batch_size_based_on_memory(final_memory)
            
            torch.cuda.empty_cache()
            gc.collect()
        
        if hasattr(ctx, 'model_engine') and ctx.cfg.llm.deepspeed.use:
            ctx.model = ctx.model_engine.module
        
        avg_loss = 0 if float(
            ctx.num_samples) == 0 else ctx.loss_batch_total / float(
                ctx.num_samples)
        eval_results = {
                f'{ctx.cur_split}_loss': ctx.loss_batch_total,
                f'{ctx.cur_split}_total': ctx.num_samples,
                f'{ctx.cur_split}_avg_loss': avg_loss,
                f'{ctx.cur_split}_training_time': training_duration
        }
        
        if self._run_local_train_eval_this_round:
            try:
                eval_metric = self._compute_glue_metric(
                    self._get_cached_task_name(ctx),
                    predictions=ctx.ys_pred, references=ctx.ys_true)
                for k, v in eval_metric.items():
                    eval_results[f'{ctx.cur_split}_{k}'] = v

                logger.info(f"本地训练集评估结果: {eval_metric}")
            except Exception as e:
                logger.error(f"GLUE指标计算失败: {e}")
        else:
            eval_results[f'{ctx.cur_split}_eval_skipped'] = 1
            eval_results[f'{ctx.cur_split}_eval_interval'] = \
                self.local_train_eval_interval
        
        # NOTE:
        # Skip custom in-hook iterative validation here to avoid mutating
        # ctx.mode/ctx.cur_split inside fit_end, which can lead to test/val
        # mode-split mismatch warnings in the framework lifecycle.
        
        setattr(ctx, 'eval_metrics', eval_results)
        
        logger.info(f"训练完成 - 轮次: {ctx.state if hasattr(ctx, 'state') else 0}, "
                    f"样本数: {ctx.num_samples if hasattr(ctx, 'num_samples') else 0}, "
                    f"平均损失: {avg_loss:.4f}, "
                    f"训练时间: {training_duration:.2f}秒")
        
        if hasattr(self, 'performance_history') and len(self.performance_history) > 1:
            current_perf = self.performance_history[-1]['val_acc']
            previous_perf = self.performance_history[-2]['val_acc']
            
            if current_perf < previous_perf * 0.95:
                logger.warning("验证性能显著下降，考虑调整训练策略")
                
            elif current_perf > previous_perf * 1.05:
                logger.info("验证性能显著提升，继续当前训练策略")
        
        if hasattr(self, 'fit_start_time'):
            delattr(self, 'fit_start_time')
        
        # TODO: make this as a hook function
        # Move trainable part to `cpu`, which can save memory but cost time
        if ctx.cfg.llm.adapter.mv_to_cpu:
            for p in ctx.model.parameters():
                if p.requires_grad:
                    p.data = p.to('cpu')
                    if p.grad is not None:
                        p.grad.data = p.grad.to('cpu')
                        
    def _initialize_datasets(self):
        """
        初始化可用数据集列表
        """
        if isinstance(self.data_manager, dict):
            for key in self.data_manager.keys():
                if isinstance(self.data_manager[key], dict) and 'train' in self.data_manager[key]:
                    self.available_datasets[key] = self.data_manager[key]
            
            if self.available_datasets and not self.current_dataset:
                self.current_dataset = list(self.available_datasets.keys())[0]
                logger.info(f"自动设置默认数据集: {self.current_dataset}")
        
    def switch_dataset(self, dataset_name):
        """
        切换到指定数据集
        参数:
            dataset_name: 要切换到的数据集名称
        返回:
            bool: 切换是否成功
        """
        if dataset_name not in self.available_datasets:
            logger.error(f"数据集 {dataset_name} 不可用。可用数据集: {list(self.available_datasets.keys())}")
            return False
        
        self.current_dataset = dataset_name
        
        if hasattr(self, 'ctx') and hasattr(self.ctx, 'data'):
            self.ctx.data = self.available_datasets[dataset_name]
        
        logger.info(f"成功切换到数据集: {dataset_name}")
        return True
    
    def get_available_datasets(self):
        """
        获取所有可用数据集列表
        返回:
            list: 可用数据集名称列表
        """
        return list(self.available_datasets.keys())
    
    def _adjust_batch_size_based_on_memory(self, memory_usage_gb):
        """
        根据显存使用情况动态调整批次大小
        参数:
            memory_usage_gb: 当前显存使用量（GB）
        """
        if not torch.cuda.is_available():
            return
        
        if hasattr(self, 'ctx') and hasattr(self.ctx, 'device'):
            device = self.ctx.device
            is_cuda = hasattr(device, 'type') and device.type == 'cuda' or str(device).startswith('cuda')
            
            if is_cuda:
                if isinstance(device, torch.device):
                    device_idx = device.index if device.index is not None else 0
                else:
                    import re
                    match = re.search(r'cuda:(\d+)', str(device))
                    device_idx = int(match.group(1)) if match else 0
                
                total_memory = torch.cuda.get_device_properties(device_idx).total_memory / 1024**3  # GB
                usage_ratio = memory_usage_gb / total_memory
            else:
                return
        else:
            return
        
        if usage_ratio > self.memory_critical_threshold:
            new_batch_size = max(1, int(self.current_batch_size * 0.5))
            logger.warning(f"显存使用过高 ({usage_ratio*100:.1f}%)，将批次大小从 {self.current_batch_size} 减小到 {new_batch_size}")
            self.current_batch_size = new_batch_size
        elif usage_ratio > self.memory_warning_threshold:
            new_batch_size = max(1, int(self.current_batch_size * 0.8))
            if new_batch_size < self.current_batch_size:
                logger.warning(f"显存使用较高 ({usage_ratio*100:.1f}%)，将批次大小从 {self.current_batch_size} 减小到 {new_batch_size}")
                self.current_batch_size = new_batch_size
        elif usage_ratio < 0.5 and self.current_batch_size < self.original_batch_size:
            new_batch_size = min(self.original_batch_size, int(self.current_batch_size * 1.2))
            if new_batch_size > self.current_batch_size:
                logger.info(f"显存使用充足 ({usage_ratio*100:.1f}%)，将批次大小从 {self.current_batch_size} 增加到 {new_batch_size}")
                self.current_batch_size = new_batch_size

    def _hook_on_batch_forward_flop_count(self, ctx):
        """
        The monitoring hook to calculate the flops during the fl course

        Note:
          For customized cases that the forward process is not only \
          based on ctx.model, please override this function (inheritance \
          case) or replace this hook (plug-in case)

          The modified attributes and according operations are shown below:
            ==================================  ===========================
            Attribute                           Operation
            ==================================  ===========================
            ``ctx.monitor``                     Track average flops
            ==================================  ===========================
        """

        # The process may occupy a large amount of video memory
        # if the garbage collection is not triggered in time
        # when there is plenty of video memory left. Set
        # `eval.count_flops = False` to avoid this.
        if not isinstance(ctx.monitor, Monitor):
            logger.warning(
                f"The trainer {type(self)} does contain a valid monitor, "
                f"this may be caused by initializing trainer subclasses "
                f"without passing a valid monitor instance."
                f"Please check whether this is you want.")
            return

        if self.cfg.eval.count_flops and ctx.monitor.flops_per_sample == 0:
            # calculate the flops_per_sample
            try:
                input_ids = ctx.data_batch['input_ids'].to(ctx.device)
                attention_mask = ctx.data_batch['attention_mask'].to(
                    ctx.device)
                from fvcore.nn import FlopCountAnalysis
                if isinstance(ctx.model, AdapterModel):
                    flops_one_batch = FlopCountAnalysis(
                        ctx.model.model,
                        inputs=(input_ids, attention_mask)).total()
                else:
                    flops_one_batch = FlopCountAnalysis(
                        ctx.model, inputs=(input_ids, attention_mask)).total()
                ctx.monitor.track_avg_flops(flops_one_batch, ctx.batch_size)
            except Exception as e:
                logger.warning("When using count flops functions, torch's "
                               "garbage collection mechanism may not be "
                               "timely resulting in OOM, please set "
                               "`cfg.eval.count_flops` to `False` "
                               "to avoid error or warning like this.")
                logger.error(e)
                # Raise warning at the first failure
                logger.warning(
                    "current flop count implementation is for general LLM "
                    "trainer case: "
                    "1) ctx.data_batch contains [input_ids, labels, "
                    "attn_mask]; and 2) the ctx.model takes first two "
                    "arguments should be and attention_mask. "
                    "If ctx.model is an adapter model, the model in 2) has "
                    "been replaced by ctx.model.model. "
                    "Please check the forward format or implement your own "
                    "flop_count function")
                ctx.monitor.flops_per_sample = -1

        # by default, we assume the data has the same input shape,
        # thus simply multiply the flops to avoid redundant forward
        ctx.monitor.total_flops += ctx.monitor.flops_per_sample * \
            ctx.batch_size


    def get_model_para(self):
        """
        根据流程文档要求：只上传全局LoRA的A和B模块
        使用 get_broadcast_state_dict() 确保key格式与服务端一致（无 'model.' 前缀）
        """
        model_para = {}
        if hasattr(self, 'ctx') and hasattr(self.ctx, 'model'):
            model = self.ctx.model
            if hasattr(model, 'is_dual_lora_enabled') and model.is_dual_lora_enabled():
                broadcast_dict = model.get_broadcast_state_dict()
                for name, param in broadcast_dict.items():
                    model_para[name] = param.cpu().detach()
                logger.info(f"[Trainer] 上传全局LoRA参数: {model.global_adapter_name}, "
                            f"数量: {len(model_para)}")
            else:
                for name, param in model.state_dict().items():
                    if 'lora_' in name or 'classifier' in name:
                        model_para[name] = param.cpu().detach()
                logger.info(f"[Trainer] 上传参数数量: {len(model_para)}")
        return model_para
    
    def _hook_on_fit_end_privacy(self, ctx):
        """
        拟合结束时的隐私保护钩子：添加拉普拉斯噪声
        """
        if hasattr(self, '_temp_data'):
            delattr(self, '_temp_data')
        
        if hasattr(ctx, 'optimizer') and ctx.optimizer:
            for param_group in ctx.optimizer.param_groups:
                for param in param_group['params']:
                    if param.grad is not None:
                        param.grad.detach_()
                        param.grad = None
        
        if self.privacy_enabled and self.privacy_mechanism:
            l2_sensitivity = 0.0
            noisy_params_count = 0
            
            for name, param in ctx.model.named_parameters():
                if 'lora_' in name and param.requires_grad:
                    param_sensitivity = torch.norm(param.data) if torch.norm(param.data) > 0 else 1.0
                    l2_sensitivity = max(l2_sensitivity, param_sensitivity)
                    
                    noise = self.privacy_mechanism(param.data.shape, sensitivity=param_sensitivity)
                    
                    if noise.device != param.data.device:
                        noise = noise.to(param.data.device)
                    
                    param.data = param.data + noise
                    noisy_params_count += 1
            
            logger.info(f"隐私保护：已对 {noisy_params_count} 个LoRA参数添加拉普拉斯噪声，ε={self.laplace_epsilon}")
        
        logger.debug("隐私保护清理和噪声添加完成")

    def register_default_hooks_train(self):
        super(GLUETrainer, self).register_default_hooks_train()
        
        if self.privacy_enabled:
            self.register_hook_in_train(new_hook=self._hook_on_fit_end_privacy,
                                        trigger="on_fit_end",
                                        insert_pos=-1)
        
        if LORA_SIMILARITY_MONITOR_AVAILABLE:
            self.register_hook_in_train(
                new_hook=hook_on_fit_start_record_lora_state,
                trigger="on_fit_start",
                insert_pos=-1
            )
            
            self.register_hook_in_train(
                new_hook=hook_on_fit_end_compute_lora_similarity,
                trigger="on_fit_end",
                insert_pos=-1
            )
        # ================================================
    
    def register_default_hooks_eval(self):
        super(GLUETrainer, self).register_default_hooks_eval()
        
        self.register_hook_in_eval(new_hook=self._hook_on_batch_forward_inference,
                                   trigger="on_batch_forward",
                                   insert_pos=0)
    
    def register_default_hooks_test(self):
        super(GLUETrainer, self).register_default_hooks_test()
        
        self.register_hook_in_test(new_hook=self._hook_on_batch_forward_inference,
                                   trigger="on_batch_forward",
                                   insert_pos=0)
    
    def get_memory_usage_statistics(self):
        """
        获取显存使用统计信息
        返回:
            dict: 显存使用统计数据
        """
        if not self.memory_usage_history:
            return {}
        
        memory_values = [item['memory_usage_gb'] for item in self.memory_usage_history]
        batch_sizes = [item['batch_size'] for item in self.memory_usage_history]
        
        stats = {
            'average_memory_gb': sum(memory_values) / len(memory_values),
            'max_memory_gb': max(memory_values),
            'min_memory_gb': min(memory_values),
            'current_batch_size': self.current_batch_size,
            'original_batch_size': self.original_batch_size,
            'total_memory_checks': len(self.memory_usage_history),
            'memory_history': self.memory_usage_history
        }
        
        return stats
    
    def reset_batch_size(self):
        """
        重置批次大小到原始值
        """
        self.current_batch_size = self.original_batch_size
        logger.info(f"批次大小已重置为原始值: {self.current_batch_size}")
        return self.current_batch_size

def call_glue_trainer(trainer_type):
    if trainer_type == 'gluetrainer':
        trainer_builder = GLUETrainer
        return trainer_builder


register_trainer('gluetrainer', call_glue_trainer)
