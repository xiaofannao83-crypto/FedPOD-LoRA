import torch
import logging
from federatedscope.core.aggregators import ClientsAvgAggregator
from federatedscope.llm.model.adapter_builder import AdapterModel, \
    remap_adapter_state_dict_keys

logger = logging.getLogger(__name__)

def _fine_tune_b_with_public_data(model, aggregated_b_dict, public_data_loader, device, num_steps=5):
    """
    使用公共数据集微调聚合后的B矩阵
    
    Arguments:
        model: 服务器端的AdapterModel
        aggregated_b_dict: 聚合后的B矩阵参数字典
        public_data_loader: 公共数据集的DataLoader
        device: 设备
        num_steps: 微调步数
        
    Returns:
        dict: 微调后的B矩阵参数
    """
    if public_data_loader is None or not aggregated_b_dict:
        logger.info("No public data loader provided, skipping B-matrix fine-tuning.")
        return aggregated_b_dict
    
    logger.info(f"Starting B-matrix fine-tuning with public data for {num_steps} steps...")
    
    original_b_dict = {}
    for key, val in aggregated_b_dict.items():
        original_b_dict[key] = val.clone()
    
    model.load_state_dict(aggregated_b_dict, strict=False)
    
    model.set_trainable_adapter(model.global_adapter_name, trainable_parts=['B'])
    
    b_params = [p for n, p in model.named_parameters() if 'lora_B' in n and p.requires_grad]
    optimizer = torch.optim.AdamW(b_params, lr=1e-4, weight_decay=1e-5)
    
    model.to(device)
    model.train()
    
    for step in range(num_steps):
        total_loss = 0.0
        num_batches = 0
        
        for batch in public_data_loader:
            optimizer.zero_grad()
            
            input_ids = batch.get('input_ids', None)
            labels = batch.get('label', None)
            attention_mask = batch.get('attention_mask', None)
            
            if input_ids is None:
                continue
                
            input_ids = input_ids.to(device)
            if labels is not None:
                labels = labels.to(device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            
            outputs = model(input_ids=input_ids, labels=labels, attention_mask=attention_mask)
            loss = outputs.loss
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if num_batches >= 10:
                break
        
        avg_loss = total_loss / max(num_batches, 1)
        logger.info(f"B-matrix fine-tuning step {step+1}/{num_steps}, loss: {avg_loss:.6f}")
    
    fine_tuned_b_dict = {}
    for key in aggregated_b_dict.keys():
        if 'lora_B' in key:
            fine_tuned_b_dict[key] = model.state_dict()[key].detach().clone()
    
    logger.info("Completed B-matrix fine-tuning with public data.")
    return fine_tuned_b_dict


def _get_full_state_dict(model):
    if model is None:
        return {}
    if hasattr(model, 'state_dict') and hasattr(model, 'is_dual_lora_enabled'):
        return model.state_dict(return_trainable=False)
    return model.state_dict()


class LoRAAggregator(ClientsAvgAggregator):
    """
    Customized aggregator for LoRA.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Track keys that have been explicitly initialized once, so we don't
        # repeatedly wipe learned global LoRA-B states across rounds.
        self._initialized_lora_b_keys = set()
        self._round = 0

    def aggregate(self, agg_info):
        """
        To aggregate the clients' lora_A, and then initialize lora_B with 0.
        According to the process document:
        - Aggregate A matrices from clients
        - Aggregate B matrices from clients
        - Fine-tune B matrix with public dataset
        """
        self._round += 1

        public_data_loader = agg_info.get('public_data_loader', None)
        
        avg_params = super().aggregate(agg_info)
        if hasattr(self.model, 'is_dual_lora_enabled') and \
            self.model.is_dual_lora_enabled():
            avg_params = remap_adapter_state_dict_keys(
            avg_params,
            self.model.local_adapter_name,
            self.model.global_adapter_name)

        lora_a_keys = []
        server_state_dict = _get_full_state_dict(self.model)
        # Collect all lora_A keys from aggregated parameters
        for key in avg_params.keys():
            if 'lora_A' in key:
                lora_a_keys.append(key)

        # Update server-side LoRA A in-place
        a_updated_count = 0
        for key in lora_a_keys:
            server_param = server_state_dict.get(key, None)
            if server_param is None:
                logger.warning(
                    "Skip in-place update for missing server LoRA key %s; "
                    "use aggregated client parameter in downstream merge.",
                    key)
                continue

            if server_param.dtype == torch.int64:
                server_param.data.copy_(torch.round(avg_params[key])
                                        .to(torch.int64))
            else:
                server_param.data.copy_(avg_params[key])
            a_updated_count += 1

        if a_updated_count > 0:
            logger.info(f"Updated {a_updated_count} global LoRA A matrix parameters "
                        f"with aggregated client values (round {self._round}).")

        aggregated_b_dict = {}
        b_updated_count = 0
        b_zeroed_count = 0
        for a_key in lora_a_keys:
            b_key = a_key.replace('lora_A', 'lora_B')
            if b_key in server_state_dict:
                if b_key in avg_params:
                    aggregated_b_dict[b_key] = avg_params[b_key].clone()
                    server_param = server_state_dict[b_key]
                    if server_param.dtype == torch.int64:
                        server_param.data.copy_(
                            torch.round(avg_params[b_key]).to(torch.int64))
                    else:
                        server_param.data.copy_(avg_params[b_key])
                    b_updated_count += 1
                else:
                    server_state_dict[b_key].data.zero_()
                    b_zeroed_count += 1
        
        if b_updated_count > 0 or b_zeroed_count > 0:
            logger.info(f"Updated {b_updated_count} B matrix params, "
                        f"zeroed {b_zeroed_count} (round {self._round}).")
        
        if aggregated_b_dict and public_data_loader is not None:
            device = next(self.model.parameters()).device if self.model else torch.device('cpu')
            fine_tuned_b_dict = _fine_tune_b_with_public_data(
                self.model, aggregated_b_dict, public_data_loader, device, num_steps=5)
            
            for b_key, b_value in fine_tuned_b_dict.items():
                if b_key in server_state_dict:
                    server_state_dict[b_key].data.copy_(b_value)
                    avg_params[b_key] = b_value.clone()
                    logger.info(f"Updated global {b_key} with fine-tuned value.")

        return avg_params