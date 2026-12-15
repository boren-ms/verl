"""研究线：仅用于本组八卡启动前的 NCCL 与反向传播就绪检查。"""

import json
import os

import torch
import torch.distributed as distributed


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    distributed.init_process_group("nccl")
    weight = torch.ones(8, device="cuda", requires_grad=True)
    weight.square().sum().backward()
    assert torch.all(weight.grad == 2)
    total = weight.detach().sum()
    distributed.all_reduce(total)
    assert total.item() == 64
    if local_rank == 0:
        print(json.dumps({"研究线": "sc23-ablation", "world_size": distributed.get_world_size(),
                          "all_reduce": total.item(), "backward": True}), flush=True)
    distributed.destroy_process_group()


if __name__ == "__main__":
    main()
