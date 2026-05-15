from enum import Enum

class SliceMap(Enum):
    IDENTITY = "identity"
    CAT_DIM0 = "cat_dim0"
    CAT_DIM1 = "cat_dim1"
    SUM = "sum"

class SymbolicTensor:
    def __init__(self, name, state, rank):
        self.name = name
        self.state = state # R (replicated state), S_col (sharded by column), S_row (sharded by row), P (partial sum)
        self.rank = rank
        self.logical_op = None
