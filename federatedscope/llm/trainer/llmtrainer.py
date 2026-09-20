import copy
import torch
import logging
import numpy as np

from federatedscope.core.trainers.torch_trainer import GeneralTorchTrainer
from federatedscope.core.auxiliaries.optimizer_builder import get_optimizer
from federatedscope.core.auxiliaries.scheduler_builder import get_scheduler
from federatedscope.core.auxiliaries.utils import \
    maybe_move_model_to_device, \
    maybe_move_batch_to_device
from federatedscope.llm.loss.mle_loss import MleLoss

logger = logging.getLogger(__name__)


class LLMTrainer(GeneralTorchTrainer):
    def __init__(self,
                 model,
                 data,
                 device,
                 config,
                 only_for_eval=False,
                 monitor=None):

        # Get all keys in the cfg
        super().__init__(model, data, device, config, only_for_eval, monitor)

        self.criterion = MleLoss()
        self.grad_clip = config.grad.grad_clip

    def _hook_on_batch_forward(self, ctx):
        input_ids = ctx.data_batch['input_ids']
        labels = ctx.data_batch['labels']
        attention_mask = ctx.data_batch['attention_mask']

        outputs = ctx.model(input_ids=input_ids,
                            labels=labels,
                            attention_mask=attention_mask)

        logits = outputs.logits
        loss = outputs.loss

        ctx.y_true = labels
        ctx.y_prob = logits
        ctx.loss_batch = loss
        ctx.batch_size = len(input_ids)

    def train(self, model_parameters, ctx):
        """
        The training function of LLM, which is pretty different from
        the standard training function.
        """
        self.ctx = ctx
        self._init_for_train()
        self.model.train()

        # ---------------------------------------------------------------------- #
        # Modified by FedPOD-LoRA authors: Store global model for proximal term
        # ---------------------------------------------------------------------- #
        if self.cfg.fedprox.use:
            # The global model is the received model from server
            global_model = copy.deepcopy(self.model)
            global_model.eval()
        # ---------------------------------------------------------------------- #
        # End of modification
        # ---------------------------------------------------------------------- #

        for self.ctx.cur_epoch_i in range(self.ctx.num_train_epoch):
            self.ctx.epoch_loss = 0
            self.ctx.track_info = {}
            if self.train_loader is None:
                raise ValueError(
                    'LLMTrainer requires a train_loader for training.')

            for self.ctx.cur_batch_i, (x, y) in enumerate(self.train_loader):
                if self.ctx.cur_batch_i >= self.ctx.num_train_batch:
                    break

                if self.timer:
                    self.timer.start()

                x, y = maybe_move_batch_to_device(x, self.device), \
                    maybe_move_batch_to_device(y, self.device)

                self.optimizer.zero_grad()

                y_hat = self.model(x)
                loss = self.criterion(y_hat, y)
                self.ctx.loss_batch_total += loss.item()
                self.ctx.num_samples_processed += len(x['input_ids'])

                # ---------------------------------------------------------------------- #
                # Modified by FedPOD-LoRA authors: Add proximal term to loss
                # ---------------------------------------------------------------------- #
                if self.cfg.fedprox.use:
                    proximal_term = 0.0
                    # Only account for LoRA parameters in proximal term
                    for local_name, local_param in self.model.named_parameters():
                        if 'lora' in local_name and local_param.requires_grad:
                            global_param = dict(global_model.named_parameters())[local_name]
                            proximal_term += torch.pow(
                                torch.norm(local_param - global_param), 2)
                    
                    loss = loss + self.cfg.fedprox.mu * 0.5 * proximal_term
                # ---------------------------------------------------------------------- #
                # End of modification
                # ---------------------------------------------------------------------- #

                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                   self.grad_clip)

                loss.backward()
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()

                if self.timer:
                    self.timer.stop()

        return self.ctx.num_samples_processed, self.model.state_dict(), \
               self.ctx.eval_metrics

    def parse_data(self, data):
        """
        The data parsing function of LLM, which is pretty different from
        the standard data parsing function.
        """
        init_dict = dict()
        if isinstance(data, dict):
            for key in data:
                if hasattr(data[key], 'keys'):
                    init_dict[key] = data[key]
                else:
                    init_dict[key] = {
                        'train': data[key],
                        'val': None,
                        'test': None
                    }
        else:
            init_dict['train'] = data
            init_dict['val'] = None
            init_dict['test'] = None
        return init_dict

    def _init_for_train(self):
        self.model.to(self.device)
        if self.optimizer is None:
            self.optimizer = get_optimizer(self.model, **self.cfg.train.optimizer)
        if self.scheduler is None:
            self.scheduler = get_scheduler(self.optimizer, **self.cfg.train.scheduler)
