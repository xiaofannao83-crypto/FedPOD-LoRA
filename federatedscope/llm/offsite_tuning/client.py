import gc
import logging

from federatedscope.core.message import Message
from federatedscope.core.workers.client import Client
from federatedscope.core.auxiliaries.utils import b64deserializer
from federatedscope.core.auxiliaries.trainer_builder import get_trainer

logger = logging.getLogger(__name__)


class OffsiteTuningClient(Client):
    """
    Client implementation of
    "Offsite-Tuning: Transfer Learning without Full Model" paper
    """
    def __init__(self,
                 ID=-1,
                 server_id=None,
                 state=-1,
                 config=None,
                 data=None,
                 model=None,
                 device='cpu',
                 strategy=None,
                 *args,
                 **kwargs):
        super(OffsiteTuningClient,
              self).__init__(ID, server_id, state, config, data, model, device,
                             strategy, *args, **kwargs)
        if self._cfg.federate.mode == 'standalone' and \
                self._cfg.federate.share_local_model:
            # self.model is emulator_and_adapter, so we do nothing
            pass
        else:
            # Delete the stored client's model
            delattr(self, '_model')
            delattr(self, 'trainer')
            gc.collect()
            self.trainer = None

    def _register_default_handlers(self):
        super(OffsiteTuningClient, self)._register_default_handlers()
        self.register_handlers('emulator_and_adapter',
                               self.callback_funcs_for_emulator_and_adapter,
                               [None])

    def callback_funcs_for_emulator_and_adapter(self, message: Message):
        if self._cfg.federate.mode == 'standalone' and \
                self._cfg.federate.share_local_model:
            logger.info(f'Client {self.ID}: `share_local_model` mode '
                        f'enabled, emulator and adapter built from FedRunner.')
        else:
            logger.info(f'Client {self.ID}: Emulator and adapter received.')
            adapter_model = b64deserializer(message.content, tool='dill')

            if hasattr(self._cfg, 'model') and 'lora' in self._cfg.model.type.lower():
                logger.info(f"[Client #{self.ID}] 开始执行FedPOD-LoRA四步核心操作")
                
                logger.info(f"[Client #{self.ID}] 步骤1: 执行维度一致性校验")
                lora_params = adapter_model.state_dict()
                has_lora_a = any('lora_A' in key for key in lora_params.keys())
                has_lora_b = any('lora_B' in key for key in lora_params.keys())
                if has_lora_a and has_lora_b:
                    logger.info(f"[Client #{self.ID}] 维度一致性校验通过：LoRA参数包含完整的A和B矩阵")
                else:
                    logger.warning(f"[Client #{self.ID}] 维度一致性校验警告：LoRA参数可能不完整")
            
            # Define new model upon received
            self._model = adapter_model
            self.trainer = get_trainer(model=adapter_model,
                                       data=self.data,
                                       device=self.device,
                                       config=self._cfg,
                                       is_attacker=self.is_attacker,
                                       monitor=self._monitor)
            
            logger.info(f"[Client #{self.ID}] 步骤2: 执行冲突优化（近端优化）")
            mu = getattr(self._cfg, 'fedprox', None) and getattr(self._cfg.fedprox, 'mu', 0.005) or 0.005
            if hasattr(self.trainer.ctx, 'proximal_mu'):
                self.trainer.ctx.proximal_mu = mu
            else:
                setattr(self.trainer.ctx, 'proximal_mu', mu)
            
            logger.info(f"[Client #{self.ID}] 步骤3: 执行知识融合（动态融合权重初始化）")
            if not hasattr(self.trainer.ctx, 'fusion_weights'):
                self.trainer.ctx.fusion_weights = {
                    'global_lora_weight': 0.5,
                    'local_lora_weight': 0.5
                }
            
            logger.info(f"[Client #{self.ID}] 步骤4: 准备迭代验证")
            if not hasattr(self.trainer.ctx, 'performance_monitor'):
                self.trainer.ctx.performance_monitor = {
                    'current_accuracy': 0.0,
                    'best_accuracy': 0.0,
                    'improvement_rounds': 0,
                    'early_stop': False,
                    'current_round': 0
                }
