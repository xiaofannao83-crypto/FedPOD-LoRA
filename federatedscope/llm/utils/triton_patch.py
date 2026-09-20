# Triton patch to handle missing triton.ops module
# This patch is needed because bitsandbytes tries to import triton.ops.matmul_perf_model
# which is no longer available in newer triton versions (3.x+)

import sys
import types

# Create a mock triton.ops module
if 'triton.ops' not in sys.modules:
    mock_triton_ops = types.ModuleType('triton.ops')
    sys.modules['triton.ops'] = mock_triton_ops
    
    # Create a mock matmul_perf_model module
    mock_matmul_perf_model = types.ModuleType('triton.ops.matmul_perf_model')
    sys.modules['triton.ops.matmul_perf_model'] = mock_matmul_perf_model
    
    # Define the missing functions with default implementations
    def early_config_prune(*args, **kwargs):
        return []
    
    def estimate_matmul_time(*args, **kwargs):
        return 0.0
    
    # Add the functions to the mock module
    mock_matmul_perf_model.early_config_prune = early_config_prune
    mock_matmul_perf_model.estimate_matmul_time = estimate_matmul_time
