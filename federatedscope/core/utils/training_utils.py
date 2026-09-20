import torch
import logging
import psutil
import GPUtil
import time
from typing import Dict, List, Optional, Union

logger = logging.getLogger(__name__)

class TrainingUtils:
    """
    训练辅助工具类，提供数据集切换和显存监控功能
    """
    
    @staticmethod
    def get_memory_info(device: Union[str, torch.device] = None):
        """
        获取显存和内存使用情况
        
        Args:
            device: 设备信息
            
        Returns:
            dict: 内存和显存使用信息
        """
        memory_info = {}
        
        sys_memory = psutil.virtual_memory()
        memory_info['system_memory_percent'] = sys_memory.percent
        memory_info['system_memory_used_gb'] = sys_memory.used / (1024 ** 3)
        memory_info['system_memory_total_gb'] = sys_memory.total / (1024 ** 3)
        
        if torch.cuda.is_available():
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu = gpus[0]
                    memory_info['gpu_memory_percent'] = gpu.memoryUtil * 100
                    memory_info['gpu_memory_used_gb'] = gpu.memoryUsed / 1024
                    memory_info['gpu_memory_total_gb'] = gpu.memoryTotal / 1024
                    memory_info['gpu_utilization_percent'] = gpu.load * 100
                else:
                    memory_info['gpu_available'] = False
            except Exception as e:
                logger.warning(f"获取GPU信息失败: {e}")
                memory_info['gpu_available'] = False
        else:
            memory_info['gpu_available'] = False
        
        return memory_info
    
    @staticmethod
    def monitor_memory_and_adjust_batch_size(
        current_batch_size: int,
        max_memory_threshold: float = 0.8,
        min_batch_size: int = 1,
        device: Union[str, torch.device] = None
    ) -> int:
        """
        监控显存使用并动态调整批次大小
        
        Args:
            current_batch_size: 当前批次大小
            max_memory_threshold: 最大内存使用率阈值
            min_batch_size: 最小批次大小
            device: 设备信息
            
        Returns:
            int: 调整后的批次大小
        """
        memory_info = TrainingUtils.get_memory_info(device)
        new_batch_size = current_batch_size
        
        if 'gpu_memory_percent' in memory_info:
            gpu_memory_percent = memory_info['gpu_memory_percent']
            
            if gpu_memory_percent > max_memory_threshold * 100:
                reduction_factor = max(0.5, 1.0 - (gpu_memory_percent - max_memory_threshold * 100) / 100)
                new_batch_size = max(min_batch_size, int(current_batch_size * reduction_factor))
                logger.warning(
                    f"GPU内存使用率过高: {gpu_memory_percent:.1f}% > {max_memory_threshold*100:.1f}%, "
                    f"批次大小从 {current_batch_size} 调整为 {new_batch_size}"
                )
            elif gpu_memory_percent < (max_memory_threshold * 100 * 0.6) and current_batch_size < new_batch_size * 2:
                new_batch_size = min(current_batch_size * 2, 1024)
                logger.info(
                    f"GPU内存充足: {gpu_memory_percent:.1f}% < {max_memory_threshold*100*0.6:.1f}%, "
                    f"批次大小从 {current_batch_size} 调整为 {new_batch_size}"
                )
        
        elif memory_info['system_memory_percent'] > max_memory_threshold * 100:
            reduction_factor = max(0.5, 1.0 - (memory_info['system_memory_percent'] - max_memory_threshold * 100) / 100)
            new_batch_size = max(min_batch_size, int(current_batch_size * reduction_factor))
            logger.warning(
                f"系统内存使用率过高: {memory_info['system_memory_percent']:.1f}% > {max_memory_threshold*100:.1f}%, "
                f"批次大小从 {current_batch_size} 调整为 {new_batch_size}"
            )
        
        return new_batch_size
    
    @staticmethod
    def select_dataset_by_name(dataset_name: str, data_dict: Dict):
        """
        根据数据集名称选择对应的数据集
        
        Args:
            dataset_name: 数据集名称
            data_dict: 包含所有数据集的字典
            
        Returns:
            选中的数据集
        """
        normalized_name = dataset_name.lower()
        
        if normalized_name in data_dict:
            logger.info(f"选择数据集: {dataset_name}")
            return data_dict[normalized_name]
        
        for key in data_dict.keys():
            if normalized_name in key.lower():
                logger.info(f"通过部分匹配选择数据集: {key} (搜索关键词: {dataset_name})")
                return data_dict[key]
        
        aliases = {
            'mnli': ['mnli_matched', 'mnli_mismatched'],
            'sst': ['sst2', 'sst-2'],
            'cola': ['cola'],
            'mrpc': ['mrpc'],
            'qnli': ['qnli'],
            'qqp': ['qqp'],
            'rte': ['rte'],
            'wnli': ['wnli'],
        }
        
        if normalized_name in aliases:
            for alias in aliases[normalized_name]:
                if alias in data_dict:
                    logger.info(f"通过别名选择数据集: {alias} (原始请求: {dataset_name})")
                    return data_dict[alias]
        
        if data_dict:
            first_key = next(iter(data_dict.keys()))
            logger.warning(f"找不到数据集: {dataset_name}，使用默认数据集: {first_key}")
            return data_dict[first_key]
        
        raise ValueError(f"找不到数据集: {dataset_name}，且数据字典为空")
    
    @staticmethod
    def validate_dataset_split(data_dict: Dict, required_splits: List[str] = None):
        """
        验证数据集是否包含所需的分割
        
        Args:
            data_dict: 数据集字典
            required_splits: 所需的分割列表，如['train', 'val', 'test']
            
        Returns:
            bool: 是否有效
        """
        if required_splits is None:
            required_splits = ['train']
        
        for split in required_splits:
            if split not in data_dict:
                logger.warning(f"数据集缺少必要的分割: {split}")
                return False
        
        return True
    
    @staticmethod
    def log_memory_usage(step: str = ""):
        """
        记录当前内存使用情况
        
        Args:
            step: 训练步骤标识
        """
        try:
            memory_info = TrainingUtils.get_memory_info()
            log_msg = f"[{step}] 内存使用情况: "
            log_msg += f"系统内存: {memory_info['system_memory_percent']:.1f}% ({memory_info['system_memory_used_gb']:.2f}/{memory_info['system_memory_total_gb']:.2f} GB)"
            
            if 'gpu_available' in memory_info and memory_info['gpu_available'] is not False:
                log_msg += f", GPU内存: {memory_info['gpu_memory_percent']:.1f}% ({memory_info['gpu_memory_used_gb']:.2f}/{memory_info['gpu_memory_total_gb']:.2f} GB)"
                log_msg += f", GPU利用率: {memory_info['gpu_utilization_percent']:.1f}%"
            
            logger.info(log_msg)
        except Exception as e:
            logger.warning(f"记录内存使用情况失败: {e}")

class DatasetManager:
    """
    数据集管理器，处理数据集切换和管理
    """
    def __init__(self):
        self.datasets = {}
        self.current_dataset_name = None
        
    def register_dataset(self, name: str, dataset):
        """
        注册数据集
        """
        self.datasets[name.lower()] = dataset
        logger.info(f"注册数据集: {name}")
        
    def switch_dataset(self, name: str) -> Optional[Dict]:
        """
        切换数据集
        
        Args:
            name: 数据集名称
            
        Returns:
            切换后的数据集
        """
        try:
            dataset = TrainingUtils.select_dataset_by_name(name, self.datasets)
            self.current_dataset_name = name
            logger.info(f"成功切换到数据集: {name}")
            return dataset
        except Exception as e:
            logger.error(f"切换数据集失败: {e}")
            return None
    
    def get_current_dataset(self):
        """
        获取当前数据集
        """
        if self.current_dataset_name is None and self.datasets:
            self.current_dataset_name = next(iter(self.datasets.keys()))
            logger.info(f"使用默认数据集: {self.current_dataset_name}")
        
        return self.datasets.get(self.current_dataset_name.lower())
    
    def list_available_datasets(self) -> List[str]:
        """
        列出所有可用的数据集
        """
        return list(self.datasets.keys())

global_dataset_manager = DatasetManager()