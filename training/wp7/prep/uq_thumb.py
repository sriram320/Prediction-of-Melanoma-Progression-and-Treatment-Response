# 24x16 colour thumbnails of (local) our 42,315 serial images or (archive) the 35,909 archive JPGs, read in memory; for matching only
import sys,io,time,zipfile,os,numpy as np
from multiprocessing import Pool
from PIL import Image
P=r'D:\DATASET DOWNLOAD\866990d01449152d_NIMARE-A11453_A11453.zip'; Z=None
def thumb(b):
    a=Image.open(io.BytesIO(b)); size=a.size; a.draft('RGB',(size[0]//8,size[1]//8)); return np.asarray(a.convert('RGB').resize((24,16),Image.BOX),np.uint8),size
def one(n):
    global Z
    try:
        if n.startswith('data/') or 'data/Dermoscopic' in n:
            Z=Z or zipfile.ZipFile(P); b=Z.read(n)
        else: b=open(n,'rb').read()
        t,s=thumb(b); return n,t,s,None
    except Exception as e: return n,None,None,repr(e)[:100]
if __name__=='__main__':
    side,out=sys.argv[1:3]
    if side=='local':
        import csv; names=[r['path'] for r in csv.DictReader(open('training/data/v3/images.csv',encoding='utf-8'))]
    else:
        with zipfile.ZipFile(P) as z: names=[i.filename for i in sorted(z.infolist(),key=lambda i:i.header_offset) if i.filename.lower().endswith('.jpg')]
    t=time.time(); N,T,W,bad=[],[],[],[]
    with Pool(int(sys.argv[3])) as p:
        for k,(n,a,s,e) in enumerate(p.imap_unordered(one,names,chunksize=32),1):
            if e: bad.append((n,e))
            else: N.append(n); T.append(a); W.append(s)
            if k%1000==0: print(f'{side} {k:,}/{len(names):,} {time.time()-t:.0f} s, failed {len(bad)}',flush=True)
    np.savez(out,names=np.array(N),thumbs=np.stack(T),sizes=np.array(W)); print('DONE',side,len(N),bad[:5])
