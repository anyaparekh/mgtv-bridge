from SymbolicNode import SymbolicNode
from SymbolicTensor import SymbolicTensor, SliceMap
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear

class SymbolicDFG:
    def __init__(self, fx_graph, model, hidden, ffn, tp_world_size):
        self.fx_graph = fx_graph
        self.model = model
        self.hidden = hidden
        self.ffn = ffn
        self.tp_world_size = tp_world_size
        self.nodes = []
        self.tensors = {}

    def add_tensor(self, name, state, rank=0):
        t = SymbolicTensor(name=name, state=state, rank=rank)
        self.tensors[name] = t
        return t

    def add_node(self, node):
        self.nodes.append(node)

    def unblackbox_column_parallel(self, fx_node, input_name, rank=0):
        N = self.tp_world_size

        w_name = f"{fx_node.name}_weight_rank{rank}"
        w_t = self.add_tensor(w_name, state="S_row", rank=rank) # weight matrix is transposed, so will shard by row instead of column
        w_t.logical_name = "fc1_weight"
        w_t.logical_op = "fc1"
        w_t.slc_map = SliceMap.CAT_DIM0

        out_name = f"{fx_node.name}_out_rank{rank}"
        out_t = self.add_tensor(out_name, state="S_col", rank=rank) # but, output still needs to be concatenated by col dimension
        out_t.logical_name = "fc1_out"
        out_t.logical_op = "fc1"
        out_t.slc_map = SliceMap.CAT_DIM1

        self.add_node(SymbolicNode(
            name=f"{fx_node.name}_matmul_rank{rank}",
            node_type="MatMul_col",
            input_names=[input_name, w_name],
            output_name=out_name,
            rank=rank
        ))

        return out_name

    def unblackbox_row_parallel(self, fx_node, input_name, rank=0):
        N = self.tp_world_size

        w_name = f"{fx_node.name}_weight_rank{rank}"
        w_t = self.add_tensor(w_name, state="S_col", rank=rank) # weight transposed, so will shard by column instead of row
        w_t.logical_name = "fc2_weight"
        w_t.logical_op = "fc2"
        w_t.slc_map = SliceMap.CAT_DIM1

        partial_name = f"{fx_node.name}_partial_rank{rank}"
        p_t = self.add_tensor(partial_name, state="P", rank=rank)
        p_t.logical_name = "fc2_out"
        p_t.logical_op = "fc2"
        p_t.slc_map = SliceMap.SUM

        self.add_node(SymbolicNode(
            name=f"{fx_node.name}_matmul_rank{rank}",
            node_type="MatMul_row",
            input_names=[input_name, w_name],
            output_name=partial_name,
            rank=rank,
        ))

        out_name = f"{fx_node.name}_out_rank{rank}"
        out_t = self.add_tensor(out_name, state="R", rank=rank)
        out_t.logical_name = "fc2_out"
        out_t.logical_op = "fc2"
        out_t.slc_map = SliceMap.IDENTITY

        self.add_node(SymbolicNode(
            name=f"{fx_node.name}_allreduce_rank{rank}",
            node_type="AllReduce",
            input_names=[partial_name],
            output_name=out_name,
            rank=rank,
        ))

        return out_name

    def construct_sdfg(self):
        fx_to_tensor = {}
        named_modules = dict(self.model.named_modules())

        for fx_node in self.fx_graph.nodes:
            node_input = fx_node.args[0] if fx_node.args is not None and len(fx_node.args) > 0 else None

            if fx_node.op == "placeholder":
                t = self.add_tensor(fx_node.name, state="R")
                t.logical_name = fx_node.name
                t.logical_op = "input"
                t.slc_map = SliceMap.IDENTITY
                fx_to_tensor[fx_node.name] = fx_node.name

            elif fx_node.op == "call_module":
                mod = named_modules[fx_node.target]
                input_tensor_name = fx_to_tensor.get(node_input.name, str(node_input))

                if str(fx_node.target) == "dense_h_to_4h": # this means its ColumnParallelLinear
                    last_out = None
                    for r in range(self.tp_world_size):
                        last_out = self.unblackbox_column_parallel(fx_node, input_tensor_name, rank=r)
                    fx_to_tensor[fx_node.name] = last_out

                elif str(fx_node.target) == "dense_4h_to_h": # this means its RowParallelLinear
                    last_out = None
                    for r in range(self.tp_world_size):
                        last_out = self.unblackbox_row_parallel(fx_node, input_tensor_name, rank=r)
                    fx_to_tensor[fx_node.name] = last_out

                else: # linear layers for logical model
                    out_features = (mod.out_features)
                    out_name  = f"{fx_node.name}_out"
                    out_t = self.add_tensor(out_name, state="R")
                    out_t.logical_name = f"{fx_node.target}_out"
                    out_t.logical_op = fx_node.target
                    out_t.slc_map = SliceMap.IDENTITY

                    self.add_node(SymbolicNode(
                        name=fx_node.name,
                        node_type=type(mod).__name__,
                        input_names=[input_tensor_name],
                        output_name=out_name,
                        rank=0,
                    ))
                    fx_to_tensor[fx_node.name] = out_name

            elif fx_node.op == "call_function":
                if "getitem" in str(fx_node.target):
                    idx = fx_node.args[1]
                    if idx == 0 and node_input.name in fx_to_tensor:
                        fx_to_tensor[fx_node.name] = fx_to_tensor[node_input.name]
                    else:
                        dummy_name = f"{fx_node.name}_bias_placeholder"
                        dummy_t = self.add_tensor(dummy_name, state="R")
                        dummy_t.logical_name = None
                        dummy_t.logical_op = None
                        dummy_t.slc_map = SliceMap.IDENTITY
                        fx_to_tensor[fx_node.name] = dummy_name
                else:
                    node_type = "GeLU"
                    input_key = node_input.name
                    input_tensor_name = fx_to_tensor.get(input_key, input_key)

                    src = self.tensors.get(input_tensor_name)
                    state = src.state

                    own_origin = node_type.lower()

                    out_name = f"{fx_node.name}_out"
                    out_t = self.add_tensor(out_name, state=state)
                    out_t.logical_name = f"{fx_node.name}_out"
                    out_t.logical_op = own_origin
                    out_t.slc_map = (SliceMap.CAT_DIM1 if state == "S_col" else SliceMap.IDENTITY)

                    self.add_node(SymbolicNode(
                        name=fx_node.name,
                        node_type=node_type,
                        input_names=[input_tensor_name],
                        output_name=out_name,
                        rank=0,
                    ))
                    fx_to_tensor[fx_node.name] = out_name

            elif fx_node.op == "output":
                fx_to_tensor["output"] = fx_to_tensor.get(node_input.name, node_input.name)