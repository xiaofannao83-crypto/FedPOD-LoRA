import torch
import numpy as np
import logging

logger = logging.getLogger(__name__)

class LaplaceMechanism:
    """
    拉普拉斯噪声机制实现，用于差分隐私保护
    """
    def __init__(self, epsilon=1.5, sensitivity=1.0):
        """
        初始化拉普拉斯机制
        
        Args:
            epsilon: 隐私预算，默认1.5（根据流程文档）
            sensitivity: 敏感度参数，默认1.0
        """
        self.epsilon = epsilon
        self.sensitivity = sensitivity
        self.beta = sensitivity / epsilon
        
        logger.info(f"拉普拉斯噪声机制初始化: epsilon={epsilon}, sensitivity={sensitivity}")
    
    def add_noise(self, tensor, device=None):
        """
        向张量添加拉普拉斯噪声
        
        Args:
            tensor: 需要添加噪声的张量
            device: 噪声张量的设备
            
        Returns:
            添加噪声后的张量
        """
        if device is None and hasattr(tensor, 'device'):
            device = tensor.device
        
        noise = torch.from_numpy(np.random.laplace(0, self.beta, size=tensor.shape)).float()
        if device is not None:
            noise = noise.to(device)
        
        noisy_tensor = tensor + noise
        
        return noisy_tensor
    
    def apply_to_model_params(self, model_params):
        """
        对模型参数应用拉普拉斯噪声
        
        Args:
            model_params: 模型参数字典
            
        Returns:
            添加噪声后的模型参数字典
        """
        noisy_params = {}
        
        for key, param in model_params.items():
            if 'lora_' in key.lower() or 'classifier' in key.lower():
                noisy_params[key] = self.add_noise(param)
            else:
                noisy_params[key] = param
        
        return noisy_params
    
    def apply_to_gradients(self, gradients):
        """
        对梯度应用拉普拉斯噪声
        
        Args:
            gradients: 梯度字典或列表
            
        Returns:
            添加噪声后的梯度
        """
        if isinstance(gradients, dict):
            noisy_grads = {}
            for key, grad in gradients.items():
                if grad is not None:
                    noisy_grads[key] = self.add_noise(grad)
                else:
                    noisy_grads[key] = None
            return noisy_grads
        elif isinstance(gradients, list):
            return [self.add_noise(grad) if grad is not None else None for grad in gradients]
        else:
            return self.add_noise(gradients)

def get_laplace_mechanism(epsilon=1.5, sensitivity=1.0):
    """
    获取拉普拉斯机制实例
    """
    return LaplaceMechanism(epsilon=epsilon, sensitivity=sensitivity)

def add_laplace_noise(tensor, epsilon=1.5, sensitivity=1.0, device=None):
    """
    便捷函数：向张量添加拉普拉斯噪声
    """
    mechanism = LaplaceMechanism(epsilon=epsilon, sensitivity=sensitivity)
    return mechanism.add_noise(tensor, device=device)