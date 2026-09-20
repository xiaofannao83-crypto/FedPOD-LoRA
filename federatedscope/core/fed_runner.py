import abc
import logging

from collections import deque, defaultdict
import heapq

import numpy as np
import torch
from federatedscope.core.auxiliaries.optimizer_builder import get_optimizer
from federatedscope.core.auxiliaries.scheduler_builder import get_scheduler

from federatedscope.core.workers import Server, Client
from federatedscope.core.gpu_manager import GPUManager
from federatedscope.core.auxiliaries.model_builder import get_model
from federatedscope.core.auxiliaries.utils import get_resource_info, \
    get_ds_rank
from federatedscope.core.auxiliaries.feat_engr_builder import \
    get_feat_engr_wrapper

logger = logging.getLogger(__name__)


class BaseRunner(object):
    """
    This class is a base class to construct an FL course, which includes \
    ``_set_up()`` and ``run()``.

    Args:
        data: The data used in the FL courses, which are formatted as \
        ``{'ID':data}`` for standalone mode. More details can be found in \
        federatedscope.core.auxiliaries.data_builder .
        server_class: The server class is used for instantiating a ( \
        customized) server.
        client_class: The client class is used for instantiating a ( \
        customized) client.
        config: The configurations of the FL course.
        client_configs: The clients' configurations.

    Attributes:
        data: The data used in the FL courses, which are formatted as \
        ``{'ID':data}`` for standalone mode. More details can be found in \
        federatedscope.core.auxiliaries.data_builder .
        server: The instantiated server.
        client: The instantiate client(s).
        cfg : The configurations of the FL course.
        client_cfgs: The clients' configurations.
        mode: The run mode for FL, ``distributed`` or ``standalone``
        gpu_manager: manager of GPU resource
        resource_info: information of resource
    """
    def __init__(self,
                 data,
                 server_class=Server,
                 client_class=Client,
                 config=None,
                 client_configs=None):
        if config is None:
            config = global_cfg.clone()

        # common attributes
        self.data = data
        self.server_class = server_class
        self.client_class = client_class
        self.cfg = config
        self.client_cfgs = client_configs
        self.client_num = self.cfg.federate.client_num
        # run mode shortcut ('standalone' or 'distributed')
        try:
            self.mode = self.cfg.federate.mode
        except Exception:
            self.mode = getattr(self.cfg, 'mode', None)
        # unseen clients set (default empty list)
        try:
            self.unseen_clients_id = list(self.cfg.federate.unseen_clients_id)
        except Exception:
            self.unseen_clients_id = []

        # shared communication queue is used in standalone mode
        if self.cfg.federate.mode == 'standalone':
            self.shared_comm_queue = deque()
        else:
            self.shared_comm_queue = None

        # placeholders for server/client
        self.server = None
        self.clients = []

        # result/state storage
        self.best_results = defaultdict(dict)
        self.history_results = defaultdict(dict)
        self.state = 0
        self.trainer = None

        # GPU manager
        try:
            self.gpu_manager = GPUManager(self.cfg)
        except Exception:
            self.gpu_manager = None

        # finish setup
        self._set_up()

    @abc.abstractmethod
    def _set_up(self):
        """
        Set up and instantiate the client/server.
        """
        raise NotImplementedError

    def setup(self):
        """
        Backwards-compatible wrapper expected by some callers.

        If workers are not yet initialized, call `_set_up()`. Otherwise no-op.
        """
        # If server or clients not prepared, call _set_up to initialize.
        if getattr(self, 'server', None) is None or not getattr(self, 'clients', None):
            try:
                self._set_up()
            except Exception:
                # swallow to keep compatibility; re-raise would surface during runtime
                pass

    @abc.abstractmethod
    def _get_server_args(self, resource_info, client_resource_info):
        """
        Get the args for instantiating the server.

        Args:
            resource_info: information of resource
            client_resource_info: information of client's resource

        Returns:
            (server_data, model, kw): None or data which server holds; model \
            to be aggregated; kwargs dict to instantiate the server.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def _get_client_args(self, client_id, resource_info):
        """
        Get the args for instantiating the server.

        Args:
            client_id: ID of client
            resource_info: information of resource

        Returns:
            (client_data, kw): data which client holds; kwargs dict to \
            instantiate the client.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def run(self):
        """
        Launch the FL course

        Returns:
            dict: best results during the FL course
        """
        raise NotImplementedError

    @property
    def ds_rank(self):
        return get_ds_rank()

    def _setup_server(self, resource_info=None, client_resource_info=None):
        """
        Set up and instantiate the server.

        Args:
            resource_info: information of resource
            client_resource_info: information of client's resource

        Returns:
            Instantiate server.
        """
        assert self.server_class is not None, \
            "`server_class` cannot be None."
        self.server_id = 0
        server_data, model, kw = self._get_server_args(resource_info,
                                                       client_resource_info)
        
        # assign device for server
        server_device = self.cfg.device[0] if isinstance(
            self.cfg.device, list) else self.cfg.device
            
        if isinstance(server_device, int) or (isinstance(server_device, str) and server_device.isdigit()):
            server_device = f'cuda:{server_device}'
        elif isinstance(server_device, str) and not server_device.startswith('cuda') and not server_device == 'cpu':
            server_device = f'cuda:{server_device}'
            
        # keep self._server_device for backward compatibility if needed
        self._server_device = server_device
        # validate server device index against available CUDA devices
        try:
            if isinstance(self._server_device, str) and self._server_device.startswith('cuda'):
                parts = self._server_device.split(':')
                if len(parts) == 2 and parts[1].isdigit():
                    idx = int(parts[1])
                    ng = torch.cuda.device_count()
                    if ng > 0 and idx >= ng:
                        logger.warning(f"Requested server device {self._server_device} >= available GPUs ({ng}), fallback to cuda:0")
                        self._server_device = 'cuda:0'
        except Exception:
            pass
        
        server = self.server_class(
            ID=self.server_id,
            config=self.cfg,
            data=server_data,
            model=model,
            client_num=self.cfg.federate.client_num,
            total_round_num=self.cfg.federate.total_round_num,
            device=self._server_device,
            unseen_clients_id=self.unseen_clients_id,
            **kw)
        
        if self.cfg.nbafl.use:
            from federatedscope.core.trainers.trainer_nbafl import \
                wrap_nbafl_server
            wrap_nbafl_server(server)
        if self.cfg.vertical.use:
            from federatedscope.vertical_fl.utils import wrap_vertical_server
            server = wrap_vertical_server(server, self.cfg)
        if self.cfg.fedswa.use:
            from federatedscope.core.workers.wrapper import wrap_swa_server
            server = wrap_swa_server(server)
        
        return self.feat_engr_wrapper_server(server)

    def _setup_client(self,
                      client_id=-1,
                      client_model=None,
                      resource_info=None):
        """
        Set up and instantiate the client with strict GPU enforcement.

        Args:
            client_id: ID of client
            client_model: The model for client
            resource_info: information of resource

        Returns:
            Instantiate client.
        """
        logger.info(f"_setup_client 开始设置客户端: client_id={client_id}, share_local_model={self.cfg.federate.share_local_model}")
        print(f"_setup_client 开始设置客户端: client_id={client_id}, share_local_model={self.cfg.federate.share_local_model}")
        
        assert self.client_class is not None, \
            "`client_class` cannot be None"
        self.server_id = 0
        client_data, kw = self._get_client_args(client_id, resource_info)
        client_specific_config = self.cfg.clone()
        if self.client_cfgs:
            client_specific_config.defrost()
            client_specific_config.merge_from_other_cfg(
                self.client_cfgs.get('client_{}'.format(client_id)))
            client_specific_config.freeze()
            logger.info(f"客户端 {client_id} 加载特定配置")
        
        client_specific_config.defrost()
        client_specific_config.use_gpu = self.cfg.use_gpu
        client_specific_config.freeze()
        
        if isinstance(self.cfg.device, list):
            if len(self.cfg.device) <= 1:
                device_idx = 0
            else:
                client_pool_size = len(self.cfg.device) - 1
                device_idx = 1 + ((max(client_id, 1) - 1) % client_pool_size)
            client_device = self.cfg.device[device_idx]
            if client_specific_config.use_gpu:
                if isinstance(client_device, int) or (isinstance(client_device, str) and client_device.isdigit()):
                    client_device = f'cuda:{client_device}'
                elif isinstance(client_device, str) and not client_device.startswith('cuda') and not client_device == 'cpu':
                    client_device = f'cuda:{client_device}'
            else:
                client_device = 'cpu'
        else:
            client_device = self.cfg.device
            if client_specific_config.use_gpu:
                if isinstance(client_device, int) or (isinstance(client_device, str) and client_device.isdigit()):
                    client_device = f'cuda:{client_device}'
                elif isinstance(client_device, str) and not client_device.startswith('cuda') and not client_device == 'cpu':
                    client_device = f'cuda:{client_device}'
            else:
                client_device = 'cpu'
                
        logger.info(f"客户端 {client_id} 设备分配结果: {client_device}")
        print(f"客户端 {client_id} 设备: {client_device}")
        
        # validate client device index as well
        try:
            if isinstance(client_device, str) and client_device.startswith('cuda'):
                parts = client_device.split(':')
                if len(parts) == 2 and parts[1].isdigit():
                    idx = int(parts[1])
                    ng = torch.cuda.device_count()
                    if ng > 0 and idx >= ng:
                        logger.warning(f"Requested client device {client_device} >= available GPUs ({ng}), fallback to cuda:0")
                        client_device = 'cuda:0'
        except Exception:
            pass

        if client_specific_config.use_gpu:
            if not str(client_device).startswith('cuda'):
                error_msg = f"客户端必须使用GPU运行，但分配的设备是 {client_device}"
                logger.error(error_msg)
                print(f"错误: {error_msg}")
                import sys
                sys.exit(1)
        else:
            client_device = 'cpu'

        client_specific_config.defrost()
        client_specific_config.device = client_device
        if hasattr(client_specific_config, 'llm') and \
                hasattr(client_specific_config.llm, 'adapter'):
            client_specific_config.llm.adapter.train_device = client_device
        client_specific_config.freeze()
        
        logger.info(f"使用GPU设备 {client_device} 初始化客户端 {client_id}")
        print(f"使用GPU设备 {client_device} 初始化客户端 {client_id}")
        
        client = self.client_class(
            ID=client_id,
            server_id=self.server_id,
            config=client_specific_config,
            data=client_data,
            model=client_model or get_model(
                client_specific_config, client_data, backend=self.cfg.backend),
            device=client_device,
            is_unseen_client=client_id in self.unseen_clients_id,
            **kw)

        if hasattr(client, 'model') and hasattr(client.model,
                                                'uses_hybrid_cpu_lora_training') and \
                client.model.uses_hybrid_cpu_lora_training():
            client.model.enable_hybrid_cpu_lora_training(client_device)
            logger.info("客户端 %s hybrid LoRA 设备重新归一化到 %s",
                        client_id, client_device)
        
        if self.cfg.vertical.use:
            from federatedscope.vertical_fl.utils import wrap_vertical_client
            client = wrap_vertical_client(client, config=self.cfg)
            logger.info(f"客户端 {client_id} 应用垂直联邦学习包装")
        
        if client_id == -1:
            logger.info('Client (address {}:{}) has been set up ... '.format(
                self.client_address['host'], self.client_address['port']))
        else:
            logger.info(f'Client {client_id} has been set up ... ')
        
        return self.feat_engr_wrapper_client(client)

    def _setup_clients(self):
        """
        Instantiate all clients for standalone mode.

        Returns:
            list: list of client objects
        """
        # initialize containers
        self.client = dict()
        self.clients = []

        # Reuse one client model when enabled to avoid Nx model instantiation
        # (critical for large LLMs on single-GPU standalone runs).
        if self.cfg.federate.online_aggr:
            shared_client_model = get_model(
                self.cfg, self.data[1], backend=self.cfg.backend
            ) if self.cfg.federate.share_local_model else None
        else:
            shared_client_model = self.server.model \
                if self.cfg.federate.share_local_model else None

        # client ids are expected to be 1..client_num in standalone mode
        start_id = 1
        end_id = self.cfg.federate.client_num

        for client_id in range(start_id, end_id + 1):
            client_obj = self._setup_client(client_id=client_id,
                                            client_model=shared_client_model,
                                            resource_info=None)
            self.client[client_id] = client_obj
            self.clients.append(client_obj)

        # return list for backward compatibility
        return self.clients

    def check(self):
        """
        Check the completeness of Server and Client.

        """
        if not self.cfg.check_completeness:
            return
        try:
            import os
            import networkx as nx
            import matplotlib.pyplot as plt
            # Build check graph
            G = nx.DiGraph()
            flags = {0: 'Client', 1: 'Server'}
            msg_handler_dicts = [
                self.client_class.get_msg_handler_dict(),
                self.server_class.get_msg_handler_dict()
            ]
            for flag, msg_handler_dict in zip(flags.keys(), msg_handler_dicts):
                role, oppo = flags[flag], flags[(flag + 1) % 2]
                for msg_in, (handler, msgs_out) in \
                        msg_handler_dict.items():
                    for msg_out in msgs_out:
                        msg_in_key = f'{oppo}_{msg_in}'
                        handler_key = f'{role}_{handler}'
                        msg_out_key = f'{role}_{msg_out}'
                        G.add_node(msg_in_key, subset=1)
                        G.add_node(handler_key, subset=0 if flag else 2)
                        G.add_node(msg_out_key, subset=1)
                        G.add_edge(msg_in_key, handler_key)
                        G.add_edge(handler_key, msg_out_key)
            pos = nx.multipartite_layout(G)
            plt.figure(figsize=(20, 15))
            nx.draw(G,
                    pos,
                    with_labels=True,
                    node_color='white',
                    node_size=800,
                    width=1.0,
                    arrowsize=25,
                    arrowstyle='->')
            fig_path = os.path.join(self.cfg.outdir, 'msg_handler.png')
            plt.savefig(fig_path)
            if nx.has_path(G, 'Client_join_in', 'Server_finish'):
                if nx.is_weakly_connected(G):
                    logger.info(f'Completeness check passes! Save check '
                                f'results in {fig_path}.')
                else:
                    logger.warning(f'Completeness check raises warning for '
                                   f'some handlers not in FL process! Save '
                                   f'check results in {fig_path}.')
            else:
                logger.error(f'Completeness check fails for there is no'
                             f'path from `join_in` to `finish`! Save '
                             f'check results in {fig_path}.')
        except Exception as error:
            logger.warning(f'Completeness check failed for {error}!')
        return


class StandaloneRunner(BaseRunner):
    def _set_up(self):
        """
        To set up server and client for standalone mode.
        """
        if self.cfg.federate.mode == 'standalone':
            # setup workers
            self.server = self._setup_server()
            self.server.use_from_client_eval = \
                self.cfg.personalization.local_update_steps > 0 and \
                self.cfg.federate.make_global_eval
            self.clients = self._setup_clients()
            # move to device
            if self.cfg.use_gpu:
                # prefer normalized _server_device (e.g., 'cuda:0'),
                # otherwise fall back to cfg.device
                target_device = getattr(self, '_server_device', None)
                if target_device is None:
                    # if cfg.device is a list, take first element
                    cfg_dev = self.cfg.device[0] if isinstance(self.cfg.device, list) else self.cfg.device
                    target_device = f'cuda:{cfg_dev}' if (isinstance(cfg_dev, int) or (isinstance(cfg_dev, str) and str(cfg_dev).isdigit())) else cfg_dev

                for client in self.clients:
                    # move client model and update trainer/context device
                    try:
                        client.model.to(target_device)
                        client.device = target_device
                        if hasattr(client, 'trainer') and getattr(client, 'trainer') is not None:
                            try:
                                client.trainer.ctx.device = target_device
                                client.trainer.ctx.model = client.model
                                if hasattr(client.trainer.ctx, 'models'):
                                    client.trainer.ctx.models = [client.model]
                            except Exception:
                                pass
                    except Exception:
                        # fallback: try using cfg.device value
                        fallback = self.cfg.device if not isinstance(self.cfg.device, list) else self.cfg.device[0]
                        try:
                            client.model.to(fallback)
                            client.device = fallback
                        except Exception:
                            pass
                if self.server is not None:
                    try:
                        # move server model and update trainer/context device
                        if hasattr(self.server, 'model') and self.server.model is not None:
                            self.server.model.to(target_device)
                        self.server.device = target_device
                        if hasattr(self.server, 'trainer') and getattr(self.server, 'trainer') is not None:
                            try:
                                self.server.trainer.ctx.device = target_device
                                self.server.trainer.ctx.model = self.server.model
                                if hasattr(self.server.trainer.ctx, 'models'):
                                    self.server.trainer.ctx.models = [self.server.model]
                            except Exception:
                                pass
                    except Exception:
                        fallback = self.cfg.device if not isinstance(self.cfg.device, list) else self.cfg.device[0]
                        try:
                            if hasattr(self.server, 'model') and self.server.model is not None:
                                self.server.model.to(fallback)
                            self.server.device = fallback
                        except Exception:
                            pass
        elif self.cfg.federate.mode == 'distributed':
            self.dist_init()
            if self.cfg.distribute.role == 'server':
                self.server = self._setup_server()
        else:
            raise ValueError('Mode {} is not provided'.format(
                self.cfg.mode.type))

    def _get_server_args(self, resource_info=None, client_resource_info=None):
        if self.server_id in self.data:
            server_data = self.data[self.server_id]
            model = get_model(self.cfg, server_data, backend=self.cfg.backend)
        else:
            server_data = None
            data_representative = self.data[1]
            model = get_model(
                self.cfg, data_representative, backend=self.cfg.backend
            )  # get the model according to client's data if the server
            # does not own data
        kw = {
            'shared_comm_queue': self.shared_comm_queue,
            'resource_info': resource_info,
            'client_resource_info': client_resource_info
        }
        return server_data, model, kw

    def _get_client_args(self, client_id=-1, resource_info=None):
        client_data = self.data[client_id]
        kw = {
            'shared_comm_queue': self.shared_comm_queue,
            'resource_info': resource_info
        }
        return client_data, kw

    def run(self):
        """
        To run an FL course, which is called after server/client has been
        set up.
        For the standalone mode, a shared message queue will be set up to
        simulate ``receiving message``.
        """
        self.setup()
        if self.mode == 'standalone':
            # trigger the FL course
            for each_client in self.client:
                self.client[each_client].join_in()

            if self.cfg.federate.online_aggr:
                # any broadcast operation would be executed client-by-client
                # to avoid the existence of #clients messages at the same time.
                # currently, only consider centralized topology
                self._run_simulation_online()

            else:
                self._run_simulation()

            self.server._monitor.finish_fed_runner(fl_mode=self.mode)

            return self.server.best_results

        elif self.mode == 'distributed':
            if self.cfg.distribute.role == 'server':
                self.server.run()
                return self.server.best_results
            elif self.cfg.distribute.role == 'client':
                self.client.join_in()
                self.client.run()

    def _run_simulation_online(self):
        def is_broadcast(msg):
            return len(msg.receiver) >= 1 and msg.sender == 0

        cached_bc_msgs = []
        cur_idx = 0
        while True:
            if len(self.shared_comm_queue) > 0:
                msg = self.shared_comm_queue.popleft()
                if is_broadcast(msg):
                    cached_bc_msgs.append(msg)
                    # assume there is at least one client
                    msg = cached_bc_msgs[0]
                    self._handle_msg(msg, rcv=msg.receiver[cur_idx])
                    cur_idx += 1
                    if cur_idx >= len(msg.receiver):
                        del cached_bc_msgs[0]
                        cur_idx = 0
                else:
                    self._handle_msg(msg)
            elif len(cached_bc_msgs) > 0:
                msg = cached_bc_msgs[0]
                self._handle_msg(msg, rcv=msg.receiver[cur_idx])
                cur_idx += 1
                if cur_idx >= len(msg.receiver):
                    del cached_bc_msgs[0]
                    cur_idx = 0
            else:
                # finished
                break

    def _run_simulation(self):
        server_msg_cache = list()
        while True:
            if len(self.shared_comm_queue) > 0:
                msg = self.shared_comm_queue.popleft()
                if msg.receiver == [self.server_id]:
                    # For the server, move the received message to a
                    # cache for reordering the messages according to
                    # the timestamps
                    heapq.heappush(server_msg_cache, msg)
                else:
                    self._handle_msg(msg)
            elif len(server_msg_cache) > 0:
                msg = heapq.heappop(server_msg_cache)
                if self.cfg.asyn.use and self.cfg.asyn.aggregator \
                        == 'time_up':
                    # When the timestamp of the received message beyond
                    # the deadline for the currency round, trigger the
                    # time up event first and push the message back to
                    # the cache
                    if self.server.trigger_for_time_up(msg.timestamp):
                        heapq.heappush(server_msg_cache, msg)
                    else:
                        self._handle_msg(msg)
                else:
                    self._handle_msg(msg)
            else:
                if self.cfg.asyn.use and self.cfg.asyn.aggregator \
                        == 'time_up':
                    self.server.trigger_for_time_up()
                    if len(self.shared_comm_queue) == 0 and \
                            len(server_msg_cache) == 0:
                        break
                else:
                    # terminate when shared_comm_queue and
                    # server_msg_cache are all empty
                    break

    def _setup_server(self, resource_info=None, client_resource_info=None):
        """
        Set up the server with strict GPU enforcement.
        
        Args:
            resource_info: information of resource
            client_resource_info: information of client's resource
            
        Returns:
            Instantiate server.
        """
        logger.info("_setup_server 开始设置服务器 (FedRunner)")
        self.server_id = 0
        if self.mode == 'standalone':
            logger.info("使用独立模式设置服务器")
            if self.server_id in self.data:
                server_data = self.data[self.server_id]
                model = get_model(self.cfg,
                                  server_data,
                                  backend=self.cfg.backend)
                logger.info("服务器使用自身数据初始化模型")
            else:
                server_data = None
                data_representative = self.data[1]
                model = get_model(
                    self.cfg, data_representative, backend=self.cfg.backend
                )  # get the model according to client's data if the server
                # does not own data
                logger.info("服务器使用客户端数据代表初始化模型")
            kw = {
                'shared_comm_queue': self.shared_comm_queue,
                'resource_info': resource_info,
                'client_resource_info': client_resource_info
            }
        elif self.mode == 'distributed':
            logger.info("使用分布式模式设置服务器")
            server_data = self.data
            model = get_model(self.cfg, server_data, backend=self.cfg.backend)
            kw = self.server_address
            kw.update({'resource_info': resource_info})
        else:
            raise ValueError('Mode {} is not provided'.format(
                self.cfg.mode.type))

        if self.server_class:
            logger.info("开始为服务器分配GPU设备...")
            print("开始为服务器分配GPU设备...")
            if hasattr(self.cfg, 'device') and self.cfg.device is not None:
                if isinstance(self.cfg.device, list):
                    chosen = self.cfg.device[0]
                else:
                    chosen = self.cfg.device
                # normalize numeric strings/ints to 'cuda:x'
                if isinstance(chosen, int) or (isinstance(chosen, str) and str(chosen).isdigit()):
                    self._server_device = f'cuda:{chosen}'
                else:
                    self._server_device = chosen
                logger.info(f"使用配置中的 device: {self.cfg.device}，选择: {self._server_device}")
            else:
                self._server_device = self.gpu_manager.auto_choice()
                logger.info(f"服务器设备分配结果: {self._server_device}")
            # validate server device index against available CUDA devices
            try:
                if isinstance(self._server_device, str) and self._server_device.startswith('cuda'):
                    parts = self._server_device.split(':')
                    if len(parts) == 2 and parts[1].isdigit():
                        idx = int(parts[1])
                        ng = torch.cuda.device_count()
                        if ng > 0 and idx >= ng:
                            logger.warning(f"Requested server device {self._server_device} >= available GPUs ({ng}), fallback to cuda:0")
                            self._server_device = 'cuda:0'
            except Exception:
                pass
            if not self._server_device.startswith('cuda'):
                logger.error(f"错误: 服务器必须使用GPU设备，但当前设备是 {self._server_device}")
                print(f"错误: 服务器必须使用GPU设备，但当前设备是 {self._server_device}")
                import sys
                sys.exit(1)
            else:
                logger.info(f"服务器设备检查通过: {self._server_device} 是有效的GPU设备")
                print(f"服务器设备分配结果: {self._server_device}")
            
            server_config = self.cfg.clone()
            server_config.defrost()
            server_config.use_gpu = True
            server_config.freeze()
            logger.info("已强制设置服务器配置使用GPU")
            
            logger.info(f"服务器将使用设备: {self._server_device}，配置中的device参数: {self.cfg.device}")
            print(f"服务器将使用设备: {self._server_device}，配置中的device参数: {self.cfg.device}")
            
            logger.info(f"使用设备 {self._server_device} 初始化服务器")
            server = self.server_class(
                ID=self.server_id,
                config=server_config,
                data=server_data,
                model=model,
                client_num=self.cfg.federate.client_num,
                total_round_num=self.cfg.federate.total_round_num,
                device=self._server_device,
                unseen_clients_id=self.unseen_clients_id,
                **kw)

            if self.cfg.nbafl.use:
                logger.info("应用NBAFL包装器到服务器")
                from federatedscope.core.trainers.trainer_nbafl import wrap_nbafl_server
                wrap_nbafl_server(server)
            
            if self.cfg.vertical.use:
                from federatedscope.vertical_fl.utils import wrap_vertical_server
                logger.info("应用垂直联邦包装器到服务器")
                server = wrap_vertical_server(server, self.cfg)
            
            if self.cfg.fedswa.use:
                from federatedscope.core.workers.wrapper import wrap_swa_server
                logger.info("应用SWA包装器到服务器")
                server = wrap_swa_server(server)

        else:
            raise ValueError

        logger.info(f'服务器设置完成，使用设备: {self._server_device}')

        return server

    def _setup_client(self,
                      client_id=-1,
                      client_model=None,
                      resource_info=None):
        """
        Set up and instantiate the client.

        Args:
            client_id: ID of client
            client_model: model of client
            resource_info: information of resource

        Returns:
            Instantiate client.
        """
        self.server_id = 0
        if self.mode == 'standalone':
            client_data = self.data[client_id]
            kw = {
                'shared_comm_queue': self.shared_comm_queue,
                'resource_info': resource_info
            }
        elif self.mode == 'distributed':
            client_data = self.data
            kw = self.client_address
            kw['server_host'] = self.server_address['host']
            kw['server_port'] = self.server_address['port']
            kw['resource_info'] = resource_info
        else:
            raise ValueError('Mode {} is not provided'.format(
                self.cfg.mode.type))

        if self.client_class:
            client_specific_config = self.cfg.clone()
            if self.client_cfgs and \
                    self.client_cfgs.get('client_{}'.format(client_id)):
                client_specific_config.merge_from_other_cfg(
                    self.client_cfgs.get('client_{}'.format(client_id)))

            # assign device for client
            if self.cfg.federate.share_local_model:
                client_device = self._server_device
            else:
                client_device = self.gpu_manager.auto_choice()

            # validate client device index as well
            try:
                if isinstance(client_device, str) and client_device.startswith('cuda'):
                    parts = client_device.split(':')
                    if len(parts) == 2 and parts[1].isdigit():
                        idx = int(parts[1])
                        ng = torch.cuda.device_count()
                        if ng > 0 and idx >= ng:
                            logger.warning(f"Requested client device {client_device} >= available GPUs ({ng}), fallback to cuda:0")
                            client_device = 'cuda:0'
            except Exception:
                pass

            client = self.client_class(ID=client_id,
                                       server_id=self.server_id,
                                       config=client_specific_config,
                                       data=client_data,
                                       model=client_model
                                       or get_model(client_specific_config,
                                                    client_data,
                                                    backend=self.cfg.backend),
                                       device=client_device,
                                       is_unseen_client=client_id
                                       in self.unseen_clients_id,
                                       **kw)
        else:
            raise ValueError

        if self.cfg.vertical.use:
            from federatedscope.vertical_fl.utils import wrap_vertical_client
            client = wrap_vertical_client(client, config=self.cfg)
            logger.info(f"客户端 {client_id} 应用垂直联邦学习包装")

        if client_id == -1:
            logger.info('Client (address {}:{}) has been set up ... '.format(
                self.client_address['host'], self.client_address['port']))
        else:
            logger.info(f'Client {client_id} has been set up ... ')

        return client

    def _handle_msg(self, msg, rcv=-1):
        """
        To simulate the message handling process (used only for the
        standalone mode)
        """
        if rcv != -1:
            # simulate broadcast one-by-one
            self.client[rcv].msg_handlers[msg.msg_type](msg)
            return

        _, receiver = msg.sender, msg.receiver
        download_bytes, upload_bytes = msg.count_bytes()
        if not isinstance(receiver, list):
            receiver = [receiver]
        for each_receiver in receiver:
            if each_receiver == 0:
                self.server.msg_handlers[msg.msg_type](msg)
                self.server._monitor.track_download_bytes(download_bytes)
            else:
                self.client[each_receiver].msg_handlers[msg.msg_type](msg)
                self.client[each_receiver]._monitor.track_download_bytes(
                    download_bytes)

    def check(self):
        """
        Check the completeness of Server and Client.

        """
        if not self.cfg.check_completeness:
            return
        try:
            import os
            import networkx as nx
            import matplotlib.pyplot as plt
            # Build check graph
            G = nx.DiGraph()
            flags = {0: 'Client', 1: 'Server'}
            msg_handler_dicts = [
                self.client_class.get_msg_handler_dict(),
                self.server_class.get_msg_handler_dict()
            ]
            for flag, msg_handler_dict in zip(flags.keys(), msg_handler_dicts):
                role, oppo = flags[flag], flags[(flag + 1) % 2]
                for msg_in, (handler, msgs_out) in \
                        msg_handler_dict.items():
                    for msg_out in msgs_out:
                        msg_in_key = f'{oppo}_{msg_in}'
                        handler_key = f'{role}_{handler}'
                        msg_out_key = f'{role}_{msg_out}'
                        G.add_node(msg_in_key, subset=1)
                        G.add_node(handler_key, subset=0 if flag else 2)
                        G.add_node(msg_out_key, subset=1)
                        G.add_edge(msg_in_key, handler_key)
                        G.add_edge(handler_key, msg_out_key)
            pos = nx.multipartite_layout(G)
            plt.figure(figsize=(20, 15))
            nx.draw(G,
                    pos,
                    with_labels=True,
                    node_color='white',
                    node_size=800,
                    width=1.0,
                    arrowsize=25,
                    arrowstyle='->')
            fig_path = os.path.join(self.cfg.outdir, 'msg_handler.png')
            plt.savefig(fig_path)
            if nx.has_path(G, 'Client_join_in', 'Server_finish'):
                if nx.is_weakly_connected(G):
                    logger.info(f'Completeness check passes! Save check '
                                f'results in {fig_path}.')
                else:
                    logger.warning(f'Completeness check raises warning for '
                                   f'some handlers not in FL process! Save '
                                   f'check results in {fig_path}.')
            else:
                logger.error(f'Completeness check fails for there is no'
                             f'path from `join_in` to `finish`! Save '
                             f'check results in {fig_path}.')
        except Exception as error:
            logger.warning(f'Completeness check failed for {error}!')
        return


class DistributedRunner(BaseRunner):
    def _set_up(self):
        """
        To set up server or client for distributed mode.
        """
        # sample resource information
        if self.resource_info is not None:
            sampled_index = np.random.choice(list(self.resource_info.keys()))
            sampled_resource = self.resource_info[sampled_index]
        else:
            sampled_resource = None

        self.server_address = {
            'host': self.cfg.distribute.server_host,
            'port': self.cfg.distribute.server_port
        }
        if self.cfg.distribute.role == 'server':
            self.server = self._setup_server(resource_info=sampled_resource)
        elif self.cfg.distribute.role == 'client':
            # When we set up the client in the distributed mode, we assume
            # the server has been set up and number with #0
            self.client_address = {
                'host': self.cfg.distribute.client_host,
                'port': self.cfg.distribute.client_port
            }
            self.client = self._setup_client(resource_info=sampled_resource)

    def _get_server_args(self, resource_info, client_resource_info):
        server_data = self.data
        model = get_model(self.cfg, server_data, backend=self.cfg.backend)
        kw = self.server_address
        kw.update({'resource_info': resource_info})
        return server_data, model, kw

    def _get_client_args(self, client_id, resource_info):
        client_data = self.data
        kw = self.client_address
        kw['server_host'] = self.server_address['host']
        kw['server_port'] = self.server_address['port']
        kw['resource_info'] = resource_info
        return client_data, kw

    def run(self):
        if self.cfg.distribute.role == 'server':
            self.server.run()
            return self.server.best_results
        elif self.cfg.distribute.role == 'client':
            self.client.join_in()
            self.client.run()


# TODO: remove FedRunner (keep now for forward compatibility)
class FedRunner(StandaloneRunner):
    """
    This class is used to construct a federated learning runner, which is
    responsible for initializing the FL course, e.g., building up clients,
    server and trainer.
    """
    pass
