# nearest of our Queensland serial images for every archive photo, on brightness/contrast-normalised thumbnails
import sys,numpy as np,pandas as pd,os
O=sys.argv[1]; A=np.load(O+'/thumb_archive.npz') if os.path.exists(O+'/thumb_archive.npz') else None; L=np.load(O+'/thumb_local.npz')
im=pd.read_csv('training/data/v3/images.csv').drop_duplicates('path').set_index('path')
def norm(t): x=t.reshape(len(t),-1).astype(np.float32); x-=x.mean(1,keepdims=True); return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-6)
ln=L['names']; uq=im.attribution.reindex(ln).str.contains('Queensland').to_numpy(); ln=ln[uq]; lt=L['thumbs'][uq]
an,at=A['names'],A['thumbs']; X,Y=norm(at),norm(lt); print('archive',len(an),'ours (Queensland)',len(ln))
best=np.zeros(len(an),int); c1=np.zeros(len(an)); c2=np.zeros(len(an))
for s in range(0,len(an),500):
    c=X[s:s+500]@Y.T; k=np.argpartition(-c,1,axis=1)[:,:2]; v=np.take_along_axis(c,k,1); o=np.argsort(-v,1); k=np.take_along_axis(k,o,1); v=np.take_along_axis(v,o,1)
    best[s:s+500],c1[s:s+500],c2[s:s+500]=k[:,0],v[:,0],v[:,1]
d=np.abs(at.astype(int)-lt[best].astype(int)).mean((1,2,3))
r=pd.DataFrame(dict(file=[n.split('/')[-1] for n in an],full=an,ours=ln[best],corr=c1,second=c2,diff=d)); r=r.join(im[['isic_id','lesion_id','patient_id','day','label','split','used_by_v3','diagnosis_3']],on='ours'); r.to_pickle(O+'/match.pkl')
print('mean colour difference (0-255) histogram'); print(pd.cut(r['diff'],[-1,.1,.25,.5,1,1.5,2,3,5,10,20,255]).value_counts(sort=False).to_string())
print(pd.cut(r['corr'],[-1,.9,.95,.98,.99,.995,.999,.9999,1.01]).value_counts(sort=False).to_string())
