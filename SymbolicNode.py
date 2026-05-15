class SymbolicNode:
    def __init__(self, name, node_type, input_names, output_name, rank):
        self.name = name
        self.node_type = node_type
        self.input_names = input_names
        self.output_name = output_name
        self.rank = rank