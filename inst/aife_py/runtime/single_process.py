from dataclasses import dataclass

# import codecarbon
from .base import BaseRuntime, RuntimeWorker
from .context import RuntimeContext


@dataclass
class SingleProcessRuntime(BaseRuntime):
    def run(
        self,
        worker_fn: RuntimeWorker,
        **worker_fn_kwargs: object,
    ) -> None:
        print("SingleProcessRuntime")

        ctx = RuntimeContext(
            rank=0,
            world_size=1,
            device=self.device,
            dtype=self.dtype,
        )
        worker_fn(runtime_context=ctx, **worker_fn_kwargs)

        print("SingleProcessRuntime finished")
