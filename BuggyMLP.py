import torch
import torch.nn as nn
import torch.nn.functional as F
from megatron.core import parallel_state
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear

class BuggyParallelMLP(nn.Module):
    def __init__(self, config, bug_type=None):
        super().__init__()
        self.bug_type = bug_type
        
        # bug: seed mismatch
        if self.bug_type == "seed_mismatch":
            rank = parallel_state.get_tensor_model_parallel_rank()
            torch.manual_seed(42 + rank) 
        else:
            torch.manual_seed(42)

        # bug: double bias
        use_bias = True if bug_type == "double_bias" else False

        self.dense_h_to_4h = ColumnParallelLinear(
            config.hidden_size, 
            config.ffn_hidden_size, 
            config=config, 
            bias=use_bias, 
            gather_output=False,
            init_method=config.init_method
        )
        
        self.dense_4h_to_h = RowParallelLinear(
            config.ffn_hidden_size, 
            config.hidden_size, 
            config=config, 
            bias=use_bias, 
            input_is_parallel=True, 
            skip_bias_add=False,
            init_method=config.output_layer_init_method
        )

    def forward(self, x):
        # bug: wrong shard axis
        if self.bug_type == "wrong_shard_axis":
            tp_rank = parallel_state.get_tensor_model_parallel_rank()
            tp_size = parallel_state.get_tensor_model_parallel_world_size()
            x = x.chunk(tp_size, dim=1)[tp_rank]
        
        # bug: wrong batch slice
        if self.bug_type == "wrong_batch_slice":
            tp_rank = parallel_state.get_tensor_model_parallel_rank()
            x = x.chunk(parallel_state.get_tensor_model_parallel_world_size(), dim=0)[tp_rank]

        out, _ = self.dense_h_to_4h(x)
        out = F.gelu(out)

        # bug: dtype drift
        if self.bug_type == "dtype_drift" and parallel_state.get_tensor_model_parallel_rank() == 1:
            out = out.to(torch.bfloat16).to(torch.float32)

        # bug: missing AllReduce
        if self.bug_type == "missing_allreduce":
            return torch.matmul(out, self.dense_4h_to_h.weight.t())

        out, _ = self.dense_4h_to_h(out)
        return out