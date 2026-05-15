import torch
from typing import Dict, List, Optional
from SymbolicTensor import SliceMap

class Lineage:
    def __init__(self, logical_name, logical_op, parallel_names, slc_map, is_weight):
        self.logical_name = logical_name
        self.logical_op = logical_op
        self.parallel_names = parallel_names
        self.slc_map = slc_map
        self.is_weight = is_weight

    def verify_numerically(self, logical_tensors, parallel_tensors):
        if self.logical_name not in logical_tensors:
            return True
        logical = logical_tensors[self.logical_name]
        parts = [parallel_tensors[n] for n in self.parallel_names if n in parallel_tensors]
        if not parts:
            return True

        if self.slc_map == SliceMap.IDENTITY:
            reconstructed = parts[0]
        elif self.slc_map == SliceMap.CAT_DIM0:
            reconstructed = torch.cat(parts, dim=0)
        elif self.slc_map == SliceMap.CAT_DIM1:
            local = parts[0]
            gathered = [torch.zeros_like(local) for _ in range(torch.distributed.get_world_size())]
            torch.distributed.all_gather(gathered, local)
            reconstructed = torch.cat(gathered, dim=1)
        elif self.slc_map == SliceMap.SUM:
            local = parts[0]
            reconstructed = local.clone()
            torch.distributed.all_reduce(reconstructed)
        else:
            return True

        ok = torch.allclose(logical, reconstructed, atol=1e-5)
        diff = (logical - reconstructed).abs().max().item()
        return ok

class LineageMap:
    def __init__(self, logical_dfg, parallel_dfg):
        self.logical_dfg  = logical_dfg
        self.parallel_dfg = parallel_dfg
        self.lineages = []

    def build(self):
        groups = {}
        for t in self.parallel_dfg.tensors.values():
            if t.logical_name is None or t.slc_map is None:
                continue
            key = (t.logical_name, t.state)
            groups.setdefault(key, []).append(t)

        for (logical_name, state), p_tensors in groups.items():
            p_tensors = sorted(p_tensors, key=lambda t: t.rank)
            slc_maps = {t.slc_map for t in p_tensors}
            assert len(slc_maps) == 1, (f"slc_map inconsistencies detected between devices for '{logical_name}' ")
            logical_ops = {t.logical_op for t in p_tensors}
            assert len(logical_ops) == 1, (f"logical_op inconsistencies detected between devices for '{logical_name}' ")

            is_weight = logical_name.endswith("_weight")
            index_key = f"{logical_name}::{state}"

            lin = Lineage(
                logical_name=logical_name,
                logical_op=p_tensors[0].logical_op,
                parallel_names=[t.name for t in p_tensors],
                slc_map=p_tensors[0].slc_map,
                is_weight=is_weight,
            )
            self.lineages.append(lin)

        return self