from segment import segment
from pathlib import Path
import concurrent.futures,hashlib,shutil
f=Path("data/raw/shopping_queries_dataset_products.parquet")
p=Path(str(f)+'.part')
url='https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/'+f.name
N=1108857465
def get(a):
 start,end=a
 dest=p.with_suffix('.'+str(start)+'.part')
 import subprocess
 for i in range(6):
  r=subprocess.run(['curl','-fsSL','--range',f'{start}-{end-1}','--max-filesize',str(end-start),'--max-time','300','-o',str(dest),url])
  if r.returncode==0 and dest.stat().st_size==end-start:return dest
 raise RuntimeError(a)
step=24*2**20
out=p.with_suffix('.assembled')
with concurrent.futures.ThreadPoolExecutor(3) as pool,out.open('wb') as w:
 with p.open('rb') as src:shutil.copyfileobj(src,w)
 for part in pool.map(get,[(x,min(x+step,N)) for x in range(p.stat().st_size,N,step)]):
  w.write(part.read_bytes());print(w.tell(),flush=True)
h=hashlib.sha256()
with out.open('rb') as r:
 while b:=r.read(2**20):h.update(b)
assert h.hexdigest()=='25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265'
out.replace(f)
print('verified')
