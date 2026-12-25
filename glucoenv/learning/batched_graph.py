"""Fixed-shape CUDA graph capture shared by the simulator and batched learners."""
import weakref

import torch


class GraphStep:
    """Warm up on three real steps, then capture a fixed-address CUDA step."""

    def __init__(self, step, device, enabled):
        # Avoid keeping a finished learner and its graph pool alive in a cycle.
        self.step, self.device = weakref.WeakMethod(step), device
        self.stream = torch.cuda.Stream(device=device) if enabled else None
        self.warmups = 3
        self.graph = None

    def __call__(self):
        if self.graph is not None:
            self.graph.replay()
            return
        step = self.step()
        if self.stream is None:
            step()
        elif self.warmups:
            current = torch.cuda.current_stream(self.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                step()
            current.wait_stream(self.stream)
            self.warmups -= 1
        else:
            with torch.cuda.device(self.device):
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=self.stream):
                    step()
                # Recording does not execute the kernels.
                self.graph.replay()
