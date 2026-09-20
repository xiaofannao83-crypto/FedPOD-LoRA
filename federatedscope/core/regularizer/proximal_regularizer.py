from federatedscope.register import register_regularizer
try:
    from torch.nn import Module
    import torch
except ImportError:
    Module = object
    torch = None

REGULARIZER_NAME = "proximal_regularizer"


class ProximalRegularizer(Module):
    """Returns the norm of the specific weight update.

        Arguments:
            p (int): The order of norm.
            tensor_before: The original matrix or vector
            tensor_after: The updated matrix or vector

        Returns:
            Tensor: the norm of the given udpate.
    """
    def __init__(self):
        super(ProximalRegularizer, self).__init__()

    def forward(self, ctx, p=2):
        norm = None
        params = list(ctx.model.parameters())
        if getattr(ctx, 'weight_init_trainable_only', False):
            params = [param for param in ctx.model.parameters()
                      if param.requires_grad]
        for w_init, w in zip(ctx.weight_init, params):
            if not getattr(w, 'requires_grad', False):
                continue
            if not torch.is_floating_point(w):
                continue
            if hasattr(w_init, 'is_floating_point') and \
                    not torch.is_floating_point(w_init):
                continue
            if hasattr(w_init, 'device') and w_init.device != w.device:
                w_init = w_init.to(device=w.device, dtype=w.dtype)
            elif hasattr(w_init, 'dtype') and w_init.dtype != w.dtype:
                w_init = w_init.to(dtype=w.dtype)

            term = torch.pow(torch.norm(w - w_init, p), p)
            norm = term if norm is None else norm + term

        if norm is None:
            ref_device = params[0].device if len(params) > 0 else 'cpu'
            return torch.zeros((), device=ref_device)

        return norm * 1. / float(p)


def call_proximal_regularizer(type):
    if type == REGULARIZER_NAME:
        regularizer = ProximalRegularizer
        return regularizer


register_regularizer(REGULARIZER_NAME, call_proximal_regularizer)
