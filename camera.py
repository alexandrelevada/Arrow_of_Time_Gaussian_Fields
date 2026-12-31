import numpy as np, csv
from scales import modes,acc
from sklearn.linear_model import LogisticRegression
L=16; b=.996; omega=np.pi/4;H=4
Q,S,_=modes(L,b)
sg=np.sign(S);q=Q[sg!=0];sigma=(omega**2/q).sum()
def sn(t):return 0. if t==round(t) else np.sin(np.pi*t)
def v(t,noise=0):
 return 4*sn(t)**2/(np.exp(2*q*H*t)*(1+noise*q)**2-1)
def row(t):
 w=v(t);u=v(t/np.sqrt(2))
 return [t,H*t,w.sum()/(2*H*t),np.exp(-q.min()*H*t)*sn(t),acc(w),acc(v(t,1)),acc(np.tile(w,2)),acc(np.r_[w,u]),acc(u)]
def sample(i,t,n,j):
 rng=np.random.default_rng([912,i,j])
 out=[]
 for _ in range(n//256):
  def g():return np.fft.fft2(rng.normal(size=(256,L,L)),norm='ortho')
  x=g()/np.sqrt(Q)
  a=np.exp(-Q*t*H)*(np.cos(np.pi*t*sg)-1j*sn(t)*sg)
  W=-np.expm1(-2*Q*t*H)/Q
  y=a*x+np.sqrt(W)*g()
  z=rng.choice([-1,1],size=256)
  xy=x.conj()*y
  score=(xy.conj()*(a-a.conj())/W).real.sum((1,2))
  r=np.fft.ifft2(xy).real[:,0,:]
  out.append(np.c_[z[:,None]*(r[:,1:8]-r[:,-1:-8:-1])/2,z,score])
 return np.vstack(out)
def experiment():
 with open('camera_test.csv','w') as f:
  z=csv.writer(f);z.writerow(['t','h','logistic','bayes_test','optimal','mean_score','expected','se'])
  for i,t in enumerate(np.unique(np.r_[np.arange(1,32)/10,.125,.95,.98,1.02,1.05,1.95,2.05])):
   tr=sample(i,t,2048,0);te=sample(i,t,8192,1)
   std=tr[:,:7].std(0)
   fit=LogisticRegression(C=1,fit_intercept=False,max_iter=2000).fit(tr[:,:7]/std,tr[:,7])
   a=fit.score(te[:,:7]/std,te[:,7]);s=te[:,8];se=s.std(ddof=1)/np.sqrt(len(s))
   p=(1+np.sign(s).mean())/2;d=v(t).sum()/2
   assert abs(s.mean()-d)<6*se+1e-10
   assert abs(p-acc(v(t)))<.03
   z.writerow([t,H*t,a,p,acc(v(t)),s.mean(),d,se])
def frames():
 rng=np.random.default_rng(115)
 idx=np.array([25,100,196,200,300])[:,None]*np.arange(5)
 def g():return np.fft.fft2(rng.normal(size=Q.shape),norm='ortho')
 x=g()/np.sqrt(Q);old=0;movie={}
 for j in np.unique(idx):
  h=(j-old)*H/200
  if h:x=x*np.exp((-Q-1j*sg*omega)*h)+g()*np.sqrt(-np.expm1(-2*Q*h)/Q)
  movie[j]=np.fft.ifft2(x,norm='ortho').real;old=j
 np.savez('movie.npz',time=idx*H/200,images=np.array([[movie[j] for j in line] for line in idx]))
if __name__=='__main__':
 frames()
 print('continuous,slow time',sigma,1/q.min())
 with open('camera_theory.csv','w') as f:
  z=csv.writer(f);z.writerow(['t','h','rate','asym','bayes','noisy','repeat','two_rates','second'])
  for t in np.arange(1,621)/200:z.writerow(row(t))
 for t in [.125,.5,.98,1,1.02,1.5,2,3]:print(*np.round(row(t),6))
 experiment()
