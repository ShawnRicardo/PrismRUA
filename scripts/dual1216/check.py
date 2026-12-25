from datetime import timedelta
import torch,torch.distributed as d,os,time,socket
i=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(i)
d.init_process_group('nccl',timeout=timedelta(seconds=120))
x=torch.full((1,),float(d.get_rank()+1),device='cuda')
d.all_reduce(x)
assert x.item()==136
for size in [1,64,256]:
 x=torch.zeros((size*262144,),device='cuda')
 d.all_reduce(x);torch.cuda.synchronize()
 t=time.monotonic()
 for _ in range(5): d.all_reduce(x)
 torch.cuda.synchronize()
 if not i:print(socket.gethostname(),size,'MiB', round((time.monotonic()-t)*200,2),'ms',flush=True)
d.destroy_process_group()
