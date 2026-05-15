import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fx as fx
from megatron.core import parallel_state
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
import megatron.core.tensor_parallel.layers as mcore_layers
from SymbolicDFG import SymbolicDFG
from Lineage import LineageMap

HIDDEN = 128
FFN = 512

def run_verification(p_model_class=None, bug_type=None):
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(
            backend="gloo",
            rank=rank,
            world_size=world_size,
        )

    if not parallel_state.is_initialized():
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=world_size,
            pipeline_model_parallel_size=1,
        )

    torch.manual_seed(42)

    class LogicalMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(HIDDEN, FFN, bias=False)
                self.fc2 = nn.Linear(FFN, HIDDEN, bias=False)

            def forward(self, x):
                out = self.fc1(x)
                intermediate_parallel = F.gelu(out)
                out = self.fc2(intermediate_parallel)
                return out

    logical_mlp = LogicalMLP()

    for p in logical_mlp.parameters():
        torch.distributed.broadcast(p.data, src=0)

    # source: https://github.com/NVIDIA/Megatron-LM/blob/97f9ab6f2361690266f11fb65d72cd7f6ed05921/megatron/core/transformer/transformer_config.py
    config = TransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN,
        ffn_hidden_size=FFN,
        num_attention_heads=8,
        tensor_model_parallel_size=world_size,
        pipeline_model_parallel_size=1,
        use_cpu_initialization=True
    )

    if p_model_class is not None:
        parallel_mlp = p_model_class(config, bug_type=bug_type)
    else:
        # source: https://github.com/deepspeedai/Megatron-DeepSpeed/blob/main/megatron/model/transformer.py
        class ParallelMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.dense_h_to_4h = ColumnParallelLinear(
                    HIDDEN, 
                    FFN, 
                    config=config,
                    bias=False,
                    gather_output=False,
                    init_method=config.init_method,
                )
                self.dense_4h_to_h = RowParallelLinear(
                    FFN, 
                    HIDDEN, 
                    config=config,
                    bias=False, 
                    input_is_parallel=True,
                    init_method=config.output_layer_init_method,
                    skip_bias_add=True
                )

            def forward(self, x):
                out, _ = self.dense_h_to_4h(x)
                intermediate_parallel = F.gelu(out)
                out, _ = self.dense_4h_to_h(intermediate_parallel)
                return out

        parallel_mlp = ParallelMLP()

    # source: https://docs.pytorch.org/docs/2.11/fx.html
    class MegatronTracer(fx.Tracer):
        # trying to blackbox ColumnParallelLinear and RowParallelLinear modules since not compatible with fx Tracer
        def is_leaf_module(self, m, module_qualified_name):
            if isinstance(m, (ColumnParallelLinear, RowParallelLinear)):
                return True
            return super().is_leaf_module(m, module_qualified_name)

    logical_graph = fx.symbolic_trace(logical_mlp).graph
    parallelized_graph = fx.GraphModule(parallel_mlp, MegatronTracer().trace(parallel_mlp)).graph\

    logical_dfg = SymbolicDFG(
        logical_graph, 
        logical_mlp,
        hidden=HIDDEN, 
        ffn=FFN, 
        tp_world_size=world_size
    )
    parallel_dfg = SymbolicDFG(
        parallelized_graph, 
        parallel_mlp,
        hidden=HIDDEN, 
        ffn=FFN, 
        tp_world_size=world_size
    )

    logical_dfg.construct_sdfg()
    parallel_dfg.construct_sdfg()

    lineage_map = LineageMap(logical_dfg, parallel_dfg)
    lineage_map.build()

    logical_mlp = logical_mlp.to("cpu")
    parallel_mlp = parallel_mlp.to("cpu")

    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    tp_world = parallel_state.get_tensor_model_parallel_world_size()

    with torch.no_grad():
        fc1_shards = logical_mlp.fc1.weight.chunk(tp_world, dim=0)
        parallel_mlp.dense_h_to_4h.weight.copy_(fc1_shards[tp_rank])

        fc2_shards = logical_mlp.fc2.weight.chunk(tp_world, dim=1)
        parallel_mlp.dense_4h_to_h.weight.copy_(fc2_shards[tp_rank])

    logical_captures = {}
    parallel_captures = {}

    def get_activation(activations, name):
        def hook(model, input, output):
            val = output[0] if isinstance(output, tuple) else output
            activations[name] = val.detach()
        return hook

    # source: https://www.geeksforgeeks.org/deep-learning/how-to-visualize-the-intermediate-layers-of-a-network-in-pytorch/
    logical_mlp.fc1.register_forward_hook(get_activation(logical_captures, "fc1_out"))
    parallel_mlp.dense_h_to_4h.register_forward_hook(get_activation(parallel_captures, f"dense_h_to_4h_out_rank{tp_rank}"))

    x = torch.randn(4, HIDDEN, device='cpu')
    torch.distributed.broadcast(x, src=0)

    with torch.no_grad():
        y_logical = logical_mlp(x)
        y_parallel = parallel_mlp(x)

    all_pass = True
    for lin in lineage_map.lineages:
        if lin.is_weight:
            continue
        ok = lin.verify_numerically(logical_captures, parallel_captures)
        all_pass = all_pass and ok

    final_diff = (y_logical - y_parallel).abs().max().item()
    
    return all_pass and final_diff < 1e-4, final_diff

if __name__ == "__main__":
    success, diff = run_verification()
    if parallel_state.get_tensor_model_parallel_rank() == 0:
        if diff < 1e-4:
            print("Yay!! This works haha")
        print(f"\nFinal output max diff: {diff}")