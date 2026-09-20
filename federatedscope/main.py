import os
import sys

# Set Hugging Face endpoint directly at the beginning
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
DEV_MODE = True  # simplify the federatedscope re-setup everytime we change
# the source codes of federatedscope
if DEV_MODE:
    file_dir = os.path.join(os.path.dirname(__file__), '..')
    sys.path.append(file_dir)

# Import triton patch to handle missing triton.ops module
from federatedscope.llm.utils.triton_patch import *

from federatedscope.core.cmd_args import parse_args, parse_client_cfg
from federatedscope.core.auxiliaries.data_builder import get_data
from federatedscope.core.auxiliaries.utils import setup_seed, get_ds_rank
from federatedscope.core.auxiliaries.logging import update_logger, logger
from federatedscope.core.auxiliaries.worker_builder import get_client_cls, \
    get_server_cls
from federatedscope.core.configs.config import global_cfg, CfgNode
from federatedscope.core.auxiliaries.runner_builder import get_runner
if os.environ.get('https_proxy'):
    del os.environ['https_proxy']
if os.environ.get('http_proxy'):
    del os.environ['http_proxy']

if __name__ == '__main__':
    import random
    init_cfg = global_cfg.clone()
    args = parse_args()
    if args.cfg_file:
        init_cfg.merge_from_file(args.cfg_file)
    cfg_opt, client_cfg_opt = parse_client_cfg(args.opts)
    init_cfg.merge_from_list(cfg_opt)

    # ====== Auto-generate random seed if not specified ======
    # If seed is 0 (default) or 123 (placeholder), generate a random seed
    if init_cfg.seed == 0 or init_cfg.seed == 123:
        new_seed = random.randint(1, 999999)
        print(f"[INFO] Auto-generated random seed: {new_seed} (original: {init_cfg.seed})")
        init_cfg.seed = new_seed

    print("[DEBUG] llm.adapter.use:", getattr(init_cfg.llm.adapter, 'use', None))
    print("[DEBUG] llm.adapter.args:", getattr(init_cfg.llm.adapter, 'args', None))
    print("[DEBUG] adapter.use:", getattr(init_cfg, 'adapter', None) and getattr(init_cfg.adapter, 'use', None))

    # check torch and cuda
    import torch
    logger.info(f'PyTorch version: {torch.__version__}')
    logger.info(f'CUDA available: {torch.cuda.is_available()}')

    if init_cfg.llm.deepspeed.use:
        import deepspeed
        deepspeed.init_distributed()

    update_logger(init_cfg, clear_before_add=True, rank=get_ds_rank())
    setup_seed(init_cfg.seed)

    # Set Hugging Face endpoint if configured
    if hasattr(init_cfg.llm, 'hf') and hasattr(init_cfg.llm.hf, 'endpoint') and len(init_cfg.llm.hf.endpoint):
        os.environ['HF_ENDPOINT'] = init_cfg.llm.hf.endpoint
        logger.info(f"Set HF_ENDPOINT to {init_cfg.llm.hf.endpoint}")

    # load clients' cfg file
    if args.client_cfg_file:
        client_cfgs = CfgNode.load_cfg(open(args.client_cfg_file, 'r'))
        # client_cfgs.set_new_allowed(True)
        client_cfgs.merge_from_list(client_cfg_opt)
    else:
        client_cfgs = None

    # federated dataset might change the number of clients
    # thus, we allow the creation procedure of dataset to modify the global
    # cfg object
    data, modified_cfg = get_data(config=init_cfg.clone(),
                                  client_cfgs=client_cfgs)
    init_cfg.merge_from_other_cfg(modified_cfg)

    if init_cfg.federate.client_idx_for_local_train != 0:
        init_cfg.federate.client_num = 1
        new_data = {0: data[0]} if 0 in data.keys() else dict()
        new_data[1] = data[init_cfg.federate.client_idx_for_local_train]
        data = new_data
    
    init_cfg.freeze()
    runner = get_runner(data=data,
                        server_class=get_server_cls(init_cfg),
                        client_class=get_client_cls(init_cfg),
                        config=init_cfg.clone(),
                        client_configs=client_cfgs)
    _ = runner.run()