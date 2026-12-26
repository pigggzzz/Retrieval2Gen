import subprocess,time
from pathlib import Path
def segment(url,tmp,size):
 start=tmp.stat().st_size if tmp.exists() else 0
 while start<size:
  end=min(start+24*1024**2,size)-1
  chunk=tmp.with_suffix('.chunk')
  for i in range(10):
   result=subprocess.run(['curl','-fsSL','--connect-timeout','40','--max-time','600','--range',f'{start}-{end}','--max-filesize',str(end-start+1),'-o',str(chunk),url])
   if result.returncode==0 and chunk.stat().st_size==end-start+1:break
   time.sleep(3+i)
  else:raise RuntimeError(tmp)
  with tmp.open('ab') as f:f.write(chunk.read_bytes())
  chunk.unlink()
  start=end+1
  print('received',tmp.parent.parent.name,start,size,flush=True)
