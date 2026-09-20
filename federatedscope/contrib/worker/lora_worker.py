from federatedscope.register import register_worker
from federatedscope.core.workers import Server, Client


class LoRAServer(Server):
    """Dedicated server class for method='lora'."""


class LoRAClient(Client):
    """Dedicated client class for method='lora'."""


def call_lora_worker(method):
    if method == 'lora':
        return {'client': LoRAClient, 'server': LoRAServer}


register_worker('lora', call_lora_worker)
