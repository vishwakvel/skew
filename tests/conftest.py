import torch

torch.set_num_threads(2)  # tests use small tensors, and other jobs may be running
