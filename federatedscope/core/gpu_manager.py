import os
import sys
import logging

logger = logging.getLogger(__name__)

def check_gpus():
    """
    Check if there are available GPUs.
    """
    try:
        subprocess.check_call(['nvidia-smi'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return True
    except Exception:
        return False


class GPUManager():
    """
    GPU Manager for managing and allocating GPU resources.
    """

    def __init__(self, gpu_available=False, specified_device=-1):
        """
        Args:
            gpu_available: whether use GPUs
            specified_device: specified GPU index
        """
        self.gpu_available = gpu_available
        self.specified_device = specified_device
        self.gpus = None

        if self.gpu_available:
            self.gpus = self._query_gpus()
            for gpu in self.gpus:
                gpu['allocated'] = False

    def _sort_by_memory(self, gpus, by_size=False):
        if by_size:
            return sorted(gpus, key=lambda d: d['memory.free'], reverse=True)
        else:
            print('Sorted by free memory rate')
            return sorted(
                gpus,
                key=lambda d: float(d['memory.free']) / d['memory.total'],
                reverse=True)

    def _query_gpus(self):
        args = ['index', 'gpu_name', 'memory.free', 'memory.total']
        cmd = 'nvidia-smi --query-gpu={} --format=csv,noheader'.format(
            ','.join(args))
        results = os.popen(cmd).readlines()
        return [self._parse(line, args) for line in results]

    def _parse(self, line, args):
        numberic_args = ['memory.free', 'memory.total']
        to_numberic = lambda v: float(v.upper().strip().replace('MIB', '').
                                      replace('W', ''))
        process = lambda k, v: (int(to_numberic(v))
                                if k in numberic_args else v.strip())
        return {
            k: process(k, v)
            for k, v in zip(args,
                            line.strip().split(','))
        }

    def auto_choice(self):
        """
        Auto choice a GPU device.
        """
        if not self.gpu_available:
            return 'cpu'
        
        if self.specified_device != -1:
            return f'cuda:{self.specified_device}'
        else:
            if self.gpus is None:
                self.gpus = self._query_gpus()
            
            free_gpus = [(idx, gpu) for idx, gpu in enumerate(self.gpus)
                        if not gpu['allocated']]
            
            if len(free_gpus) == 0:
                # reset
                for gpu in self.gpus:
                    gpu['allocated'] = False
                free_gpus = [(idx, gpu) for idx, gpu in enumerate(self.gpus)]
            
            # sort by free memory
            free_gpus.sort(key=lambda x: x[1]['memory.free'], reverse=True)
            selected_gpu = free_gpus[0][1]
            selected_gpu['allocated'] = True
            
            return f'cuda:{selected_gpu["index"]}'


# for testing
if __name__ == '__main__':

    gpu_manager = GPUManager(gpu_available=True, specified_device=0)
    for i in range(20):
        print(gpu_manager.auto_choice())
