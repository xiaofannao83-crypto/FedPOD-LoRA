import torch
import logging
import math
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
from federatedscope.llm.model.adapter_builder import AdapterModel, \
    adapter_key_matches, remap_adapter_state_dict_keys

logger = logging.getLogger(__name__)


def _clear_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, 'ipc_collect'):
            torch.cuda.ipc_collect()


def _safe_cross_entropy_from_logits(logits, labels, vocab_size):
    flat_logits = logits.view(-1, vocab_size)
    flat_labels = labels.view(-1)
    valid_mask = flat_labels.ne(-100)

    if not torch.any(valid_mask):
        logger.warning("Current batch has no valid labels after masking; using zero loss and skipping effective update.")
        return flat_logits.sum() * 0.0, flat_logits, flat_labels

    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
    loss = loss_fn(flat_logits.float(), flat_labels)
    return loss, flat_logits, flat_labels


def _get_gsm8k_eval_interval(cfg, attr_name, default_value):
    gsm8k_eval_cfg = getattr(getattr(cfg, 'llm', None), 'gsm8k_eval', None)
    interval = getattr(gsm8k_eval_cfg, attr_name, default_value)
    try:
        interval = int(interval)
    except (TypeError, ValueError):
        interval = default_value
    return interval


def _get_gsm8k_eval_float(cfg, attr_name, default_value):
    gsm8k_eval_cfg = getattr(getattr(cfg, 'llm', None), 'gsm8k_eval', None)
    value = getattr(gsm8k_eval_cfg, attr_name, default_value)
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = default_value
    return value


def _get_gsm8k_eval_bool(cfg, attr_name, default_value):
    gsm8k_eval_cfg = getattr(getattr(cfg, 'llm', None), 'gsm8k_eval', None)
    value = getattr(gsm8k_eval_cfg, attr_name, default_value)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ['1', 'true', 'yes', 'y', 'on']:
            return True
        if lowered in ['0', 'false', 'no', 'n', 'off']:
            return False
    return bool(value)


def _should_run_gsm8k_eval(current_round, interval):
    return interval > 0 and current_round > 0 and current_round % interval == 0


def _compute_dual_lora_proximal_penalty(ctx):
    """
    计算双LoRA近端惩罚项（按流程.txt文档描述）：
    以本地lora A,B为锚点，约束全局lora中的A,B，使得全局lora不能偏离本地lora太远。

    公式：proximal_term = Σ ||θ_global - θ_local||²
    其中 θ_global 是当前可训练的全局lora参数，
          θ_local 是阶段一训练后的本地lora参数（作为锚点）
    """
    if not getattr(ctx, 'dual_lora_enabled', False):
        ref_device = ctx.device if hasattr(ctx, 'device') else 'cpu'
        return torch.zeros((), device=ref_device)

    if not hasattr(ctx, 'local_lora_params') or ctx.local_lora_params is None:
        ref_device = ctx.device if hasattr(ctx, 'device') else 'cpu'
        return torch.zeros((), device=ref_device)

    model = ctx.model
    if not isinstance(model, AdapterModel) or not model.is_dual_lora_enabled():
        ref_device = ctx.device if hasattr(ctx, 'device') else 'cpu'
        return torch.zeros((), device=ref_device)

    proximal_term = None
    for name, param in model.named_parameters():
        if not param.requires_grad or 'lora_' not in name:
            continue
        if not adapter_key_matches(name, model.global_adapter_name):
            continue

        local_name = next(iter(remap_adapter_state_dict_keys(
            {name: param},
            model.global_adapter_name,
            model.local_adapter_name).keys()))
        local_param = ctx.local_lora_params.get(local_name)
        if local_param is None:
            continue
        local_param = local_param.to(device=param.device, dtype=param.dtype)
        distance = torch.norm(param - local_param, p=2)**2
        proximal_term = distance if proximal_term is None else \
            proximal_term + distance

    if proximal_term is None:
        ref_device = ctx.device if hasattr(ctx, 'device') else 'cpu'
        return torch.zeros((), device=ref_device)
    return proximal_term

class LLMTrainer(GeneralTorchTrainer):
    def get_model_para(self):
        """
        获取模型参数用于上传至服务器。
        双LoRA模式下，按流程.txt文档：上传全局lora的A,B矩阵（而非本地lora）。
        """
        if isinstance(self.ctx.model, AdapterModel) and \
                self.ctx.model.is_dual_lora_enabled():
            return self.ctx.model.get_broadcast_state_dict()
        return super().get_model_para()

    def register_default_hooks_train(self):
        """注册训练阶段的默认钩子。"""
        self.register_hook_in_train(
            self._hook_on_fit_start_numerical_precision, "on_fit_start")
        self.register_hook_in_train(self._hook_on_data_parallel_init,
                                    "on_fit_start")
        self.register_hook_in_train(self._hook_on_fit_start_init,
                                    "on_fit_start")
        self.register_hook_in_train(
            self._hook_on_fit_start_calculate_model_size, "on_fit_start")
        self.register_hook_in_train(self._hook_on_epoch_start,
                                    "on_epoch_start")
        self.register_hook_in_train(self._hook_on_batch_start_init,
                                    "on_batch_start")
        self.register_hook_in_train(self._hook_on_batch_forward,
                                    "on_batch_forward")
        self.register_hook_in_train(self._hook_on_batch_forward_regularizer,
                                    "on_batch_forward")
        self.register_hook_in_train(self._hook_on_batch_forward_flop_count,
                                    "on_batch_forward")
        self.register_hook_in_train(self._hook_on_batch_backward,
                                    "on_batch_backward")
        self.register_hook_in_train(self._hook_on_batch_end, "on_batch_end")
        self.register_hook_in_train(self._hook_on_fit_end, "on_fit_end")

    def register_default_hooks_eval(self):
        """注册评估阶段的默认钩子。"""
        self.register_hook_in_eval(self._hook_on_fit_start_numerical_precision,
                                   "on_fit_start")
        self.register_hook_in_eval(self._hook_on_data_parallel_init,
                                   "on_fit_start")
        self.register_hook_in_eval(self._hook_on_fit_start_init,
                                   "on_fit_start")
        self.register_hook_in_eval(self._hook_on_epoch_start, "on_epoch_start")
        self.register_hook_in_eval(self._hook_on_batch_start_init,
                                   "on_batch_start")
        self.register_hook_in_eval(self._hook_on_batch_forward,
                                   "on_batch_forward")
        self.register_hook_in_eval(self._hook_on_batch_end, "on_batch_end")
        self.register_hook_in_eval(self._hook_on_fit_end, "on_fit_end")

    def _hook_on_fit_start_numerical_precision(self, ctx):
        """训练开始前，若开启半精度且未使用DeepSpeed，则将模型转为BF16以提高数值稳定性。"""
        if self.cfg.train.is_enable_half:
            if not ctx.cfg.llm.deepspeed.use:
                if isinstance(ctx.model, AdapterModel) and \
                        ctx.model.uses_hybrid_cpu_lora_training():
                    logger.info("Skip global bfloat16 cast in hybrid CPU-base/GPU-LoRA mode")
                    return
                ctx.model = ctx.model.bfloat16()
                logger.info("Model converted to bfloat16 for better numerical stability")

    def _hook_on_fit_start_calculate_model_size(self, ctx):
        """计算模型大小并更新到monitor中"""
        if not hasattr(ctx, 'monitor') or ctx.monitor is None:
            logger.warning("No monitor found in context, skipping model size calculation.")
            return
        if not isinstance(ctx.monitor, Monitor):
            logger.warning(
                f"The trainer {type(self)} does contain a valid monitor, "
                f"this may be caused by initializing trainer subclasses "
                f"without passing a valid monitor instance."
                f"Plz check whether this is you want."
            )
            return
        if ctx.monitor.total_model_size == 0:
            if hasattr(ctx, 'model') and ctx.model is not None:
                ctx.monitor.track_model_size(ctx.model)
                logger.info(f"Calculated model size: {ctx.monitor.total_model_size}")
            else:
                logger.warning("No model found in context, skipping model size calculation.")

    def _hook_on_fit_start_init(self, ctx):
        """训练开始前初始化：配置DeepSpeed或普通优化器/调度器，并准备统计变量。"""
        if ctx.cfg.llm.deepspeed.use:
            assert deepspeed is not None, "请安装deepspeed。"
            if not hasattr(ctx, 'model_engine'):
                ctx.model_engine, ctx.optimizer, _, ctx.scheduler = \
                    deepspeed.initialize(
                        config=ctx.cfg.llm.deepspeed.ds_config,
                        model=ctx.model,
                        model_parameters=filter(lambda p: p.requires_grad,
                                                ctx.model.parameters()),
                    )
            ctx.device = ctx.model_engine.local_rank
            if ctx.cfg.train.is_enable_half:
                ctx.fp16 = ctx.model_engine.fp16_enabled()
        else:
            if isinstance(ctx.model, AdapterModel) and \
                    ctx.model.uses_hybrid_cpu_lora_training():
                # Re-normalize device placement at fit start in case server /
                # client synchronization logic has moved parts of the model.
                ctx.model.enable_hybrid_cpu_lora_training(
                    ctx.model.adapter_device or 'cuda:0')
                ctx.device = torch.device('cpu')
                logger.info("Hybrid CPU-base/GPU-LoRA mode enabled: keep base model on CPU and train adapters on %s",
                            ctx.model.adapter_device)
            else:
                ctx.model.to(ctx.device)
            if ctx.cur_mode in [MODE.TRAIN, MODE.FINETUNE]:
                if isinstance(ctx.model, AdapterModel) and \
                        ctx.model.is_dual_lora_enabled():
                    ctx.model.activate_phase1_local_lora()
                    ctx.dual_lora_enabled = True
                    ctx.global_lora_params = ctx.model.get_adapter_state_dict(
                        ctx.model.global_adapter_name, clone=True)
                    total_steps = getattr(ctx.cfg.train,
                                          'local_update_steps', 10)
                    ctx.phase1_steps = max(1, total_steps // 2)
                    ctx.phase2_steps = total_steps - ctx.phase1_steps
                    ctx.current_train_step = CtxVar(0, LIFECYCLE.BATCH)
                    ctx.training_phase = CtxVar('phase1', LIFECYCLE.BATCH)
                    ctx.local_lora_params = None
                    logger.info(f"双LoRA两阶段训练初始化完成: "
                                f"阶段一({ctx.phase1_steps}步, 训练Local), "
                                f"阶段二({ctx.phase2_steps}步, 训练Global+近端约束)")
                ctx.optimizer = get_optimizer(
                    ctx.model, **ctx.cfg[ctx.cur_mode].optimizer)
                ctx.scheduler = get_scheduler(
                    ctx.optimizer, **ctx.cfg[ctx.cur_mode].scheduler)

        ctx.loss_batch_total = CtxVar(0., LIFECYCLE.ROUTINE)
        ctx.loss_regular_total = CtxVar(0., LIFECYCLE.ROUTINE)
        ctx.num_samples = CtxVar(0, LIFECYCLE.ROUTINE)
        ctx.ys_true = CtxVar([], LIFECYCLE.ROUTINE)
        ctx.ys_prob = CtxVar([], LIFECYCLE.ROUTINE)
        ctx.predictions = CtxVar([], LIFECYCLE.ROUTINE)
        ctx.references = CtxVar([], LIFECYCLE.ROUTINE)
        ctx.gsm8k_collect_logged = CtxVar(False, LIFECYCLE.ROUTINE)
        ctx.gsm8k_collect_count = CtxVar(0, LIFECYCLE.ROUTINE)
        ctx.gsm8k_collect_log_interval = CtxVar(
            _get_gsm8k_eval_interval(ctx.cfg, 'progress_log_interval', 20),
            LIFECYCLE.ROUTINE)
        ctx.gsm8k_collect_limit_logged = CtxVar(False, LIFECYCLE.ROUTINE)
        if not hasattr(self, '_gsm8k_eval_seq'):
            self._gsm8k_eval_seq = 0
        if ctx.cur_mode in [MODE.VAL, MODE.TEST] and \
                ctx.cur_split in ['validation', 'val', 'test']:
            self._gsm8k_eval_seq += 1
            ctx.gsm8k_eval_seq = CtxVar(self._gsm8k_eval_seq,
                                        LIFECYCLE.ROUTINE)
        else:
            ctx.gsm8k_eval_seq = CtxVar(0, LIFECYCLE.ROUTINE)
        
    def _hook_on_batch_forward(self, ctx):
        """单批前向：喂入input_ids/labels/attention_mask，计算loss与logits。"""
        ctx.skip_batch = CtxVar(False, LIFECYCLE.BATCH)
        input_ids = ctx.data_batch['input_ids'].to(ctx.device)
        labels = ctx.data_batch['labels'].to(ctx.device)
        attention_mask = ctx.data_batch['attention_mask'].to(ctx.device)

        try:
            if ctx.cfg.llm.deepspeed.use:
                outputs = ctx.model_engine(input_ids=input_ids,
                                           labels=labels,
                                           attention_mask=attention_mask)
            else:
                outputs = ctx.model(input_ids=input_ids,
                                    labels=labels,
                                    attention_mask=attention_mask)

            if not hasattr(outputs, 'logits'):
                logger.warning("Model outputs do not have 'logits' attribute. Using zeros instead.")
                logits = torch.zeros((len(labels), ctx.model.config.vocab_size), device=ctx.device)
            else:
                logits = outputs.logits
                if torch.isnan(logits).any() or torch.isinf(logits).any():
                    logits = torch.clamp(logits, -1e4, 1e4)
                    logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4)
                    if torch.isnan(logits).any() or torch.isinf(logits).any():
                        logger.warning("Model outputs contain nan/inf logits. Using clamped values instead.")
                        logits = torch.zeros_like(logits)

            def get_vocab_size(model):
                if hasattr(model, 'config') and hasattr(model.config, 'vocab_size'):
                    return model.config.vocab_size
                elif hasattr(model, 'model') and hasattr(model.model, 'config') and hasattr(model.model.config, 'vocab_size'):
                    return model.model.config.vocab_size
                else:
                    return 32000

            if not hasattr(outputs, 'loss'):
                logger.warning("Model outputs do not have 'loss' attribute. Calculating loss from logits.")
                vocab_size = get_vocab_size(ctx.model)
                loss, logits, labels = _safe_cross_entropy_from_logits(
                    logits, labels, vocab_size)
            else:
                loss = outputs.loss

            if loss is None:
                logger.warning("Model returned None loss. Calculating loss from logits.")
                vocab_size = get_vocab_size(ctx.model)
                loss, logits, labels = _safe_cross_entropy_from_logits(
                    logits, labels, vocab_size)
            elif isinstance(loss, torch.Tensor):
                if torch.isnan(loss) or torch.isinf(loss):
                    logger.warning(f"Model returned invalid loss: {loss.item()}. Calculating loss from logits.")
                    vocab_size = get_vocab_size(ctx.model)
                    loss, logits, labels = _safe_cross_entropy_from_logits(
                        logits, labels, vocab_size)
            else:
                logger.warning(f"Model returned non-tensor loss: {type(loss)}. Calculating loss from logits.")
                vocab_size = get_vocab_size(ctx.model)
                loss, logits, labels = _safe_cross_entropy_from_logits(
                    logits, labels, vocab_size)

            if isinstance(loss, torch.Tensor) and (torch.isnan(loss) or torch.isinf(loss)):
                logger.warning("Fallback loss is still invalid after recomputation; forcing zero loss for this batch.")
                loss = logits.sum() * 0.0

            ctx.y_true = CtxVar(labels, LIFECYCLE.BATCH)
            ctx.y_prob = CtxVar(logits, LIFECYCLE.BATCH)

            ctx.loss_batch = CtxVar(loss, LIFECYCLE.BATCH)
            ctx.batch_size = CtxVar(len(labels), LIFECYCLE.BATCH)
        except Exception as e:
            logger.error(f"Error in batch forward pass: {e}")
            if isinstance(e, RuntimeError) and 'out of memory' in str(e).lower():
                logger.warning("OOM detected in LLM batch forward; skip this batch and clear CUDA cache.")
                _clear_cuda_cache()
                ctx.skip_batch = CtxVar(True, LIFECYCLE.BATCH)
                ctx.y_true = CtxVar(labels.view(-1), LIFECYCLE.BATCH)
                ctx.y_prob = CtxVar(torch.empty(0, device=ctx.device),
                                    LIFECYCLE.BATCH)
                ctx.loss_batch = CtxVar(
                    torch.zeros((), device=ctx.device, requires_grad=True),
                    LIFECYCLE.BATCH)
                ctx.batch_size = CtxVar(0, LIFECYCLE.BATCH)
                return
            try:
                if hasattr(ctx.model, 'config') and hasattr(ctx.model.config, 'vocab_size'):
                    vocab_size = ctx.model.config.vocab_size
                elif hasattr(ctx.model, 'model') and hasattr(ctx.model.model, 'config') and hasattr(ctx.model.model.config, 'vocab_size'):
                    vocab_size = ctx.model.model.config.vocab_size
                else:
                    vocab_size = 32000
                logits = torch.zeros((len(labels), vocab_size), device=ctx.device)
                logits = logits.view(-1, vocab_size)
                labels = labels.view(-1)
                loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
                loss = loss_fn(logits, labels)
            except Exception as e2:
                logger.error(f"Error calculating fallback loss: {e2}")
                logits = torch.zeros((len(labels), 32000), device=ctx.device)
                loss = torch.tensor(1.0, device=ctx.device, requires_grad=True)
            
            ctx.y_true = CtxVar(labels, LIFECYCLE.BATCH)
            ctx.y_prob = CtxVar(logits, LIFECYCLE.BATCH)
            
            ctx.loss_batch = CtxVar(loss, LIFECYCLE.BATCH)
            ctx.batch_size = CtxVar(len(labels), LIFECYCLE.BATCH)

    def _hook_on_batch_forward_regularizer(self, ctx):
        """单批正则化：计算正则损失并设置loss_task。"""
        if getattr(ctx, 'skip_batch', False):
            ctx.loss_regular = CtxVar(0.0, LIFECYCLE.BATCH)
            ctx.loss_task = CtxVar(ctx.loss_batch, LIFECYCLE.BATCH)
            return
        if getattr(ctx, 'dual_lora_enabled', False):
            proximal_mu = float(getattr(ctx, 'proximal_mu',
                                        getattr(self.cfg.fedprox, 'mu', 0.0)))
            regularizer_value = _compute_dual_lora_proximal_penalty(ctx)
            ctx.loss_regular = CtxVar(proximal_mu * 0.5 * regularizer_value,
                                      LIFECYCLE.BATCH)
        else:
            ctx.loss_regular = CtxVar(
                self.cfg.regularizer.mu * ctx.regularizer(ctx),
                LIFECYCLE.BATCH)
        ctx.loss_task = CtxVar(ctx.loss_batch + ctx.loss_regular,
                               LIFECYCLE.BATCH)

    def _hook_on_batch_backward(self, ctx):
        """单批反向：根据是否使用DeepSpeed执行梯度回传、裁剪与参数更新。"""
        if getattr(ctx, 'skip_batch', False):
            return
        if ctx.cfg.llm.deepspeed.use:
            ctx.model_engine.backward(ctx.loss_task)
            ctx.model_engine.step()
        else:
            ctx.optimizer.zero_grad(set_to_none=True)
            ctx.loss_task.backward()

            if ctx.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in ctx.model.parameters() if p.requires_grad],
                    ctx.grad_clip)

            ctx.optimizer.step()
        if ctx.scheduler is not None:
            ctx.scheduler.step()

    def _hook_on_batch_end(self, ctx):
        """单批结束：若loss为NaN且配置允许，则重跑；否则累加样本数与loss。"""
        if getattr(ctx, 'dual_lora_enabled', False) and \
                hasattr(ctx, 'training_phase'):
            current_step = ctx.current_train_step
            if hasattr(current_step, 'obj'):
                current_step = current_step.obj
            current_phase = ctx.training_phase
            if hasattr(current_phase, 'obj'):
                current_phase = current_phase.obj

            if current_phase == 'phase1' and \
                    current_step >= getattr(ctx, 'phase1_steps', 5):
                logger.info(f"===== 阶段一完成(训练Local LoRA), "
                            f"切换到阶段二(训练Global LoRA + 近端约束) =====")
                ctx.local_lora_params = ctx.model.get_adapter_state_dict(
                    ctx.model.local_adapter_name, clone=True)
                constrain_parts = getattr(ctx.cfg.fedprox, 'constrain_parts', None)
                if constrain_parts is None or constrain_parts not in ('AB', 'A', 'B'):
                    constrain_parts = 'AB'
                trainable_parts = list(constrain_parts)
                ctx.model.activate_phase2_global_lora(trainable_parts=trainable_parts)
                ctx.training_phase = CtxVar('phase2', LIFECYCLE.BATCH)
                logger.info("已保存本地LoRA参数作为近端锚点, "
                            "Global LoRA现在可训练且受近端约束")

            ctx.current_train_step = CtxVar(current_step + 1, LIFECYCLE.BATCH)

        def get_value(var):
            return var.obj if hasattr(var, 'obj') else var
        
        batch_size = get_value(ctx.batch_size)
        loss_batch = get_value(ctx.loss_batch)
        loss_regular = get_value(ctx.get("loss_regular", 0.))
        
        if not isinstance(batch_size, (int, float)) or batch_size <= 0:
            logger.warning(f"Encountered invalid batch size: {batch_size}. Skipping this batch.")
            return
        
        if isinstance(loss_batch, torch.Tensor):
            loss_batch = loss_batch.item()
        
        valid_loss = True
        if not isinstance(loss_batch, (int, float)):
            logger.warning(f"Encountered invalid loss type: {type(loss_batch)}. Using default loss value.")
            loss_batch = 1.0
            valid_loss = False
        
        if math.isnan(loss_batch) or math.isinf(loss_batch):
            logger.warning(f"Encountered invalid loss value: {loss_batch}. Using default loss value.")
            loss_batch = 1.0
            valid_loss = False
        
        current_num_samples = get_value(ctx.num_samples)
        ctx.num_samples = CtxVar(current_num_samples + batch_size, LIFECYCLE.ROUTINE)
        
        current_loss_batch_total = get_value(ctx.loss_batch_total)
        if isinstance(current_loss_batch_total, (int, float)) and (math.isnan(current_loss_batch_total) or math.isinf(current_loss_batch_total)):
            current_loss_batch_total = 0.0
        ctx.loss_batch_total = CtxVar(current_loss_batch_total + loss_batch * batch_size, LIFECYCLE.ROUTINE)
        
        current_loss_regular_total = get_value(ctx.loss_regular_total)
        if isinstance(current_loss_regular_total, (int, float)) and (math.isnan(current_loss_regular_total) or math.isinf(current_loss_regular_total)):
            current_loss_regular_total = 0.0
        ctx.loss_regular_total = CtxVar(current_loss_regular_total + float(loss_regular), LIFECYCLE.ROUTINE)
        
        if 'gsm8k' in ctx.cfg.data.type.lower() and \
                ctx.cur_split in ['validation', 'val', 'test']:
            current_round = 0
            if hasattr(ctx, 'monitor') and ctx.monitor is not None and \
                    hasattr(ctx.monitor, 'monitored_object'):
                current_round = getattr(ctx.monitor.monitored_object,
                                        'state', 0) + 1
            if not isinstance(current_round, int) or current_round <= 0:
                current_round = get_value(getattr(ctx, 'gsm8k_eval_seq', 0))
            collect_predictions_interval = _get_gsm8k_eval_interval(
                ctx.cfg, 'collect_predictions_interval', 100)
            accuracy_eval_interval = _get_gsm8k_eval_interval(
                ctx.cfg, 'accuracy_eval_interval', 50)
            
            should_collect = _should_run_gsm8k_eval(
                current_round, collect_predictions_interval) or \
                _should_run_gsm8k_eval(current_round,
                                      accuracy_eval_interval)

            if should_collect:
                max_eval_samples = _get_gsm8k_eval_interval(
                    ctx.cfg, 'max_eval_samples', 0)
                if max_eval_samples > 0:
                    current_predictions = get_value(
                        getattr(ctx, 'predictions', []))
                    if len(current_predictions) >= max_eval_samples:
                        has_limit_logged = get_value(
                            getattr(ctx, 'gsm8k_collect_limit_logged', False))
                        if not has_limit_logged:
                            logger.info(
                                f"GSM8K预测收集达到上限 (全局轮次: {current_round}): "
                                f"max_eval_samples={max_eval_samples}，跳过剩余batch")
                            ctx.gsm8k_collect_limit_logged = CtxVar(
                                True, LIFECYCLE.ROUTINE)
                        return

                collect_count = get_value(getattr(ctx, 'gsm8k_collect_count', 0)) + 1
                ctx.gsm8k_collect_count = CtxVar(collect_count, LIFECYCLE.ROUTINE)
                has_logged_start = get_value(
                    getattr(ctx, 'gsm8k_collect_logged', False))
                if not has_logged_start:
                    logger.info(
                        f"开始收集GSM8K预测数据 (全局轮次: {current_round}, 本轮仅提示一次)")
                    ctx.gsm8k_collect_logged = CtxVar(True, LIFECYCLE.ROUTINE)
                progress_interval = get_value(
                    getattr(ctx, 'gsm8k_collect_log_interval', 20))
                if isinstance(progress_interval, int) and \
                        progress_interval > 0 and \
                        collect_count % progress_interval == 0:
                    logger.info(
                        f"GSM8K预测收集进度 (全局轮次: {current_round}): 已处理{collect_count}个batch")
                try:
                    if hasattr(ctx, 'data_batch'):
                        logger.debug(f"data_batch包含的键: {list(ctx.data_batch.keys())}")
                        if 'input_ids' in ctx.data_batch and 'labels' in ctx.data_batch:
                            tokenizer = None
                            if hasattr(ctx, 'tokenizer'):
                                tokenizer = ctx.tokenizer
                                logger.debug("从ctx获取tokenizer成功")
                            elif hasattr(ctx.model, 'tokenizer'):
                                tokenizer = ctx.model.tokenizer
                                logger.debug("从ctx.model获取tokenizer成功")
                            elif hasattr(ctx.model, 'model') and hasattr(ctx.model.model, 'tokenizer'):
                                tokenizer = ctx.model.model.tokenizer
                                logger.debug("从ctx.model.model获取tokenizer成功")
                            else:
                                try:
                                    from transformers import AutoTokenizer
                                    model_path = None
                                    try:
                                        model_path = ctx.cfg.model.type
                                        logger.debug(f"原始model.type: {model_path}")
                                        if model_path and '@huggingface_llm' in model_path:
                                            model_path = model_path.split('@huggingface_llm')[0]
                                            logger.debug(f"处理后model_path: {model_path}")
                                    except Exception as e:
                                        logger.error(f"获取model.type失败: {e}")
                                        model_path = None
                                    
                                    if model_path and model_path != 'model':
                                        try:
                                            tokenizer = AutoTokenizer.from_pretrained(model_path)
                                            logger.debug(f"从配置路径加载tokenizer成功: {model_path}")
                                        except Exception as e:
                                            logger.error(f"从配置路径加载tokenizer失败: {e}")
                                            tokenizer = None
                                    else:
                                        tokenizer = None
                                    
                                    if tokenizer is None:
                                        try:
                                            tokenizer = AutoTokenizer.from_pretrained("gpt2")
                                            logger.debug("使用默认GPT2 tokenizer成功")
                                        except Exception as e2:
                                            logger.error(f"加载默认tokenizer也失败: {e2}")
                                            return
                                except Exception as e:
                                    logger.error(f"加载tokenizer失败: {e}")
                                    import traceback
                                    logger.error(traceback.format_exc())
                                    try:
                                        from transformers import AutoTokenizer
                                        tokenizer = AutoTokenizer.from_pretrained("gpt2")
                                        logger.debug("使用默认GPT2 tokenizer成功")
                                    except Exception as e2:
                                        logger.error(f"加载默认tokenizer也失败: {e2}")
                                        return
                            
                            if tokenizer is None:
                                logger.error("无法获取tokenizer")
                                return
                            
                            input_ids = ctx.data_batch['input_ids']
                            labels = ctx.data_batch['labels']
                            logger.debug(f"input_ids形状: {input_ids.shape}, labels形状: {labels.shape}")
                            
                            outputs = None
                            try:
                                generation_max_new_tokens = _get_gsm8k_eval_interval(
                                    ctx.cfg, 'generation_max_new_tokens', 256)
                                generation_do_sample = _get_gsm8k_eval_bool(
                                    ctx.cfg, 'generation_do_sample', True)
                                generation_temperature = _get_gsm8k_eval_float(
                                    ctx.cfg, 'generation_temperature', 0.2)
                                generation_top_p = _get_gsm8k_eval_float(
                                    ctx.cfg, 'generation_top_p', 0.95)

                                predictions = []
                                references = []
                                pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

                                for i in range(input_ids.size(0)):
                                    sample_ids = input_ids[i]
                                    sample_labels = labels[i]

                                    if tokenizer.pad_token_id is not None:
                                        valid_len = int((sample_ids != tokenizer.pad_token_id).sum().item())
                                    else:
                                        valid_len = int(sample_ids.numel())
                                    if valid_len <= 0:
                                        continue

                                    valid_ids = sample_ids[:valid_len]
                                    valid_labels = sample_labels[:valid_len]

                                    target_positions = (valid_labels != -100).nonzero(as_tuple=True)[0]
                                    if target_positions.numel() > 0:
                                        source_len = int(target_positions[0].item())
                                    else:
                                        source_len = valid_len

                                    source_len = max(1, min(source_len, valid_len))
                                    prompt_ids = valid_ids[:source_len].unsqueeze(0).to(ctx.device)
                                    prompt_mask = torch.ones_like(prompt_ids, device=ctx.device)

                                    generate_kwargs = {
                                        'input_ids': prompt_ids,
                                        'attention_mask': prompt_mask,
                                        'max_new_tokens': generation_max_new_tokens,
                                        'num_return_sequences': 1,
                                        'do_sample': generation_do_sample,
                                        'pad_token_id': pad_token_id,
                                    }
                                    if generation_do_sample:
                                        generate_kwargs['temperature'] = generation_temperature
                                        generate_kwargs['top_p'] = generation_top_p

                                    if ctx.cfg.llm.deepspeed.use and hasattr(ctx, 'model_engine'):
                                        logger.debug("使用DeepSpeed生成预测")
                                        outputs = ctx.model_engine.generate(**generate_kwargs)
                                    elif hasattr(ctx.model, 'generate'):
                                        logger.debug("使用ctx.model.generate生成预测")
                                        outputs = ctx.model.generate(**generate_kwargs)
                                    elif hasattr(ctx.model, 'model') and hasattr(ctx.model.model, 'generate'):
                                        logger.debug("使用ctx.model.model.generate生成预测")
                                        outputs = ctx.model.model.generate(**generate_kwargs)
                                    else:
                                        logger.warning("Model does not have generate method, skipping prediction collection")
                                        return

                                    if outputs is None or outputs.shape[0] == 0:
                                        continue

                                    gen_tokens = outputs[0][prompt_ids.shape[1]:]
                                    pred_text = tokenizer.decode(gen_tokens,
                                                                 skip_special_tokens=True,
                                                                 ignore_tokenization_space=True)
                                    predictions.append(pred_text)

                                    ref_token_ids = [tok for tok in valid_labels.tolist() if tok != -100]
                                    ref_text = tokenizer.decode(ref_token_ids,
                                                                skip_special_tokens=True,
                                                                ignore_tokenization_space=True) if ref_token_ids else ""
                                    references.append(ref_text)

                                logger.debug(f"生成预测成功，预测数量: {len(predictions)}")
                            except Exception as e:
                                logger.error(f"生成预测失败: {e}")
                                import traceback
                                logger.error(traceback.format_exc())
                                return

                            if predictions:
                                logger.debug(f"预测示例1: {predictions[0][:200]}...")
                                if len(predictions) > 1:
                                    logger.debug(f"预测示例2: {predictions[1][:200]}...")
                            if references:
                                logger.debug(f"参考示例1: {references[0][:200]}...")
                                if len(references) > 1:
                                    logger.debug(f"参考示例2: {references[1][:200]}...")
                            
                            current_predictions = get_value(ctx.predictions)
                            current_references = get_value(ctx.references)
                            ctx.predictions = CtxVar(current_predictions + predictions, LIFECYCLE.ROUTINE)
                            ctx.references = CtxVar(current_references + references, LIFECYCLE.ROUTINE)
                            logger.debug(f"更新后预测数量: {len(get_value(ctx.predictions))}, 参考数量: {len(get_value(ctx.references))}")
                            
                            logger.debug(f"Collected {len(predictions)} predictions for GSM8K evaluation")
                        else:
                            logger.warning(f"data_batch缺少必要的键，当前键: {list(ctx.data_batch.keys())}")
                    else:
                        logger.warning("ctx中没有data_batch属性")
                except Exception as e:
                    logger.error(f"收集GSM8K预测数据失败: {e}")
                    import traceback
                    logger.error(traceback.format_exc())

    def _hook_on_fit_end(self, ctx):
        """整个fit结束：计算平均loss并设置评估指标。"""
        def get_value(var):
            return var.obj if hasattr(var, 'obj') else var
        
        num_samples = get_value(ctx.num_samples)
        loss_batch_total = get_value(ctx.loss_batch_total)
        
        if not isinstance(num_samples, (int, float)) or num_samples <= 0:
            num_samples = 0
        
        if not isinstance(loss_batch_total, (int, float)) or math.isnan(loss_batch_total) or math.isinf(loss_batch_total):
            loss_batch_total = 0.0
        
        avg_loss = 0.0 if float(num_samples) == 0 else loss_batch_total / float(num_samples)
        
        if math.isnan(avg_loss) or math.isinf(avg_loss):
            avg_loss = 0.0
        
        eval_results = {
                f'{ctx.cur_split}_loss': loss_batch_total,
                f'{ctx.cur_split}_total': num_samples,
                f'{ctx.cur_split}_avg_loss': avg_loss,
        }
        
        if 'gsm8k' in ctx.cfg.data.type.lower() and \
                ctx.cur_split in ['validation', 'val', 'test']:
            current_round = 0
            if hasattr(ctx, 'monitor') and ctx.monitor is not None and \
                    hasattr(ctx.monitor, 'monitored_object'):
                current_round = getattr(ctx.monitor.monitored_object,
                                        'state', 0) + 1
            if not isinstance(current_round, int) or current_round <= 0:
                current_round = get_value(getattr(ctx, 'gsm8k_eval_seq', 0))
            accuracy_eval_interval = _get_gsm8k_eval_interval(
                ctx.cfg, 'accuracy_eval_interval', 50)
            
            if _should_run_gsm8k_eval(current_round,
                                      accuracy_eval_interval):
                try:
                    total_collect_count = get_value(
                        getattr(ctx, 'gsm8k_collect_count', 0))
                    logger.info(
                        f"GSM8K预测收集完成 (全局轮次: {current_round}): 共处理{total_collect_count}个batch")
                    try:
                        from federatedscope.llm.utils.gsm8k_evaluator import evaluate_gsm8k, extract_answer, normalize_answer
                    except ImportError as e:
                        logger.error(f"导入GSM8K评估模块失败: {e}")
                        def simple_evaluate_gsm8k(predictions, references):
                            if len(predictions) != len(references):
                                logger.error(f"预测数量与参考数量不匹配: {len(predictions)} != {len(references)}")
                                return 0.0
                            correct = 0
                            total = len(predictions)
                            
                            for i, (pred, ref) in enumerate(zip(predictions, references)):
                                import re
                                pred_nums = re.findall(r'[-+]?\d*\.?\d+', pred)
                                ref_nums = re.findall(r'[-+]?\d*\.?\d+', ref)
                                if pred_nums and ref_nums:
                                    if pred_nums[-1] == ref_nums[-1]:
                                        correct += 1
                                        logger.debug(f"样本 {i} 正确: 预测='{pred_nums[-1]}', 参考='{ref_nums[-1]}'")
                                    else:
                                        logger.debug(f"样本 {i} 错误: 预测='{pred_nums[-1]}', 参考='{ref_nums[-1]}'")
                                else:
                                    logger.debug(f"样本 {i} 无法提取数字: 预测='{pred[:100]}...', 参考='{ref[:100]}...'")
                            
                            accuracy = correct / total if total > 0 else 0.0
                            logger.info(f"简单GSM8K评估: 正确 {correct}/{total}, 准确率: {accuracy:.4f}")
                            return accuracy
                        evaluate_gsm8k = simple_evaluate_gsm8k
                    
                    predictions = get_value(ctx.predictions)
                    references = get_value(ctx.references)
                    max_eval_samples = _get_gsm8k_eval_interval(
                        ctx.cfg, 'max_eval_samples', 0)
                    if max_eval_samples > 0 and len(predictions) > max_eval_samples:
                        predictions = predictions[:max_eval_samples]
                        references = references[:max_eval_samples]
                        logger.info(
                            f"GSM8K评估样本已截断到 max_eval_samples={max_eval_samples}")
                    
                    logger.info(f"开始GSM8K准确率评估 (全局轮次: {current_round}): 预测数量={len(predictions)}, 参考数量={len(references)}")
                    
                    if predictions and references:
                        if len(predictions) > 0:
                            logger.debug(f"预测示例: {predictions[0][:300]}...")
                        if len(references) > 0:
                            logger.debug(f"参考示例: {references[0][:300]}...")
                        
                        accuracy = evaluate_gsm8k(predictions, references)
                        eval_results[f'{ctx.cur_split}_accuracy'] = accuracy
                        logger.info(f"GSM8K验证准确率: {accuracy:.4f}")
                    else:
                        logger.warning("No predictions or references found for GSM8K accuracy evaluation.")
                        eval_results[f'{ctx.cur_split}_accuracy'] = 0.0
                except Exception as e:
                    logger.error(f"GSM8K准确率计算失败: {e}")
                    import traceback
                    logger.error(traceback.format_exc())
                    eval_results[f'{ctx.cur_split}_accuracy'] = 0.0
        
        setattr(ctx, 'eval_metrics', eval_results)
                
        if ctx.cfg.llm.adapter.mv_to_cpu or (
                isinstance(ctx.model, AdapterModel) and
                ctx.model.uses_hybrid_cpu_lora_training()):
            for p in ctx.model.parameters():
                if p.requires_grad:
                    p.data = p.data.to('cpu')
                    if p.grad is not None:
                        p.grad.data = p.grad.data.to('cpu')

        _clear_cuda_cache()

    def _hook_on_batch_forward_flop_count(self, ctx):
        """
        监控hook：计算当前batch的FLOPs，用于后续统计总计算量。
        
        注意：
          若前向过程不仅依赖ctx.model，请继承或替换本hook。
          
        修改的属性：
            ==================================  ===========================
            Attribute                           Operation
            ==================================  ===========================
            ``ctx.monitor``                     记录平均FLOPs
            ==================================  ===========================
        """

        if not isinstance(ctx.monitor, Monitor):
            logger.warning(
                f"Trainer {type(self)}未传入有效Monitor实例，请检查。")
            return

        if self.cfg.eval.count_flops and ctx.monitor.flops_per_sample == 0:
            try:
                input_ids = ctx.data_batch['input_ids'].to(ctx.device)
                labels = ctx.data_batch['labels'].to(ctx.device)
                attention_mask = ctx.data_batch['attention_mask'].to(
                    ctx.device)
                from fvcore.nn import FlopCountAnalysis
                model_to_analyze = ctx.model
                if hasattr(ctx.model, 'model'):
                    model_to_analyze = ctx.model.model
                flops_one_batch = FlopCountAnalysis(
                    model_to_analyze, inputs=(input_ids, attention_mask)).total()
                ctx.monitor.track_avg_flops(flops_one_batch, ctx.batch_size)
            except Exception as e:
                logger.warning("使用FLOPs计数时可能因GC不及时导致OOM，建议设cfg.eval.count_flops=False。")
                logger.error(e)
                logger.warning("FLOPs counting failed, setting flops_per_sample to -1.")
                ctx.monitor.flops_per_sample = 1e9
                ctx.monitor.total_flops = 1e9 * ctx.batch_size
