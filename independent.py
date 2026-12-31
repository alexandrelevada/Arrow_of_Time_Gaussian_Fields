import numpy as np, csv
from scipy.integrate import quad
from scipy.stats import t as student
from sklearn.linear_model import LogisticRegression
from scales import acc
from scipy.linalg import expm
def write(file,header,rows):
 with open(file+'.csv','w') as f:
  z=csv.writer(f); z.writerow(header.split());z.writerows(rows)
L=16
ix,iy=np.meshgrid(np.arange(1,8),np.arange(16))
k=2*np.pi*ix.ravel()/16
x,y=np.cos(k),np.cos(2*np.pi*iy.ravel()/16)
q=1-.996*(x+y+2*x*y)/4
D=np.sin(k[:,None]*np.arange(1,8))
def gen(seed,ang,h,n):
 r=np.random.default_rng(seed)
 z=r.normal(size=(n,len(k),4))
 a,b,c,d=z.transpose(2,0,1)
 u=np.exp(-q*h);v=np.sqrt(1-u*u)
 J=(u*np.sin(ang)*(a*a+b*b)+v*(a*d-b*c))/q
 labels=r.choice([-1,1],size=n)
 score=J@(2*u*np.sin(ang)*q/v**2)
 return (J@D)*labels[:,None],labels,score
rows=[]; raw=[]
for i,(drive,h) in enumerate([('loc',1),('loc',8),('loc',12),('uni',3.92),('uni',4),('uni',4.08),('uni',6),('null',1)]):
 ang=.65*h*np.sin(k) if drive=='loc' else np.full_like(k,np.pi*h/4 if drive=='uni' and h!=4 else 0)
 # At a half turn signed areas have the null law (conditional variance independent of cosine)
 v=4*np.sin(ang)**2/np.expm1(2*q*h)
 def integ(t):
  return (np.exp(-np.log1p(v*(t*t-1j*t)).sum())).imag/t
 opt=.5+quad(integ,0,np.inf,epsabs=1e-10,limit=500)[0]/np.pi
 assert abs(opt-acc(np.tile(v,2)))<1e-8
 trials=[]
 for j in range(20):
  a,b,_=gen([1104,i,j,0],ang,h,2048)
  p,y1,l=gen([1104,i,j,1],ang,h,4096)
  res=[]
  for n in (1,7):
   sc=a[:,:n].std(0)
   fit=LogisticRegression(fit_intercept=False,C=1,max_iter=2000).fit(a[:,:n]/sc,b)
   res.append(fit.score(p[:,:n]/sc,y1))
  res.extend([.5+.5*np.sign(l).mean(),res[1]-res[0]])
  trials.append(res);raw.append([drive,h,j,*res])
 m=np.mean(trials,0);ci=student.ppf(.975,19)*np.std(trials,axis=0,ddof=1)/np.sqrt(20)
 rows.append([drive,h,opt,*m,*ci]);print(drive,h,np.round([opt,*m,*ci],6),flush=True)
write('runs','drive h repeat one seven bayes difference',raw)
write('robust','drive h theory one seven bayes difference ci_one ci_seven ci_bayes ci_difference',rows)
rows=[]
for b0 in [.5,.996]:
 for n in [32,64,128,256,512,1024,2048]:
  a=np.arange(-n//2,n//2);s=np.cos(2*np.pi*a/n)
  Q=1-b0*(s[:,None]+s+2*s[:,None]*s)/4
  mask=a[:,None]**2+a**2<=n/np.pi
  nu=.03*np.sin(2*np.pi*a/n);rate=nu**2/Q
  prob=acc((4*np.sin(3*nu)**2/np.expm1(6*Q))[mask])
  rows.append([b0,n,rate[mask].sum()/rate.sum(),prob])
write('offcritical','b L share accuracy',rows)
