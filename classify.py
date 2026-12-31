import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.integrate import quad
import csv
L=16; b=.996
k=np.fft.fftfreq(L)*2*np.pi
u=np.cos(k);s=np.sin(k);s[L//2]=0
q=1-b*(u[:,None]+u+2*u[:,None]*u)/4
lags=[.0078125,.03125,.125,.5,1,2,3,4,6,8,10,12,16,24,32]
names=['pixels','histogram','spatial','one_area','pooled_area','cross','bayes']
def example(h,w,rng,n,shift=False):
 def noise():return np.fft.fft2(rng.standard_normal((n,L,L)),norm='ortho')
 A=np.exp((-q-1j*w*s)*h)
 if shift:A=.94**4*np.tile((-1.)**np.arange(L),(L,1))
 W=(1-abs(A)**2)/q
 X=noise()/np.sqrt(q);Y=A*X+np.sqrt(W)*noise()
 labels=rng.choice([-1,1],size=n)
 inv=labels<0
 X[inv],Y[inv]=Y[inv].copy(),X[inv].copy()
 xy=X.conj()*Y
 score=(xy.conj()*(A-A.conj())/W).real.sum((1,2))
 x=np.fft.ifft2(X,norm='ortho').real;y=np.fft.ifft2(Y,norm='ortho').real
 pix=x.reshape(n,-1)
 bins=np.digitize(pix,np.arange(-3,3.1,.5))
 hist=np.stack([(bins==j).mean(1) for j in range(14)],1)
 corr=np.fft.ifft2(abs(X)**2).real
 area=(x[:,0,0]*y[:,0,1]-y[:,0,0]*x[:,0,1])[:,None]/2
 r=np.fft.ifft2(xy).real
 a=(r[:,0,1:8]-r[:,0,-1:-8:-1])/2
 assert np.allclose(a[:,0],((np.roll(x,1,axis=2)-np.roll(x,-1,axis=2))*y).mean((1,2))/2)
 return [pix,hist,corr[:,0,:9],area,a[:,:1],a,score[:,None]],labels
def exact(h,w):
 v=4*np.sin(w*h*s)**2/np.expm1(2*q*h)
 err=quad(lambda t:np.exp(-.5*np.log1p(v/(4*np.sin(t)**2)).sum()),0,np.pi/2,epsabs=1e-12)[0]/np.pi
 return 1-err,v.sum()/2
def run(i,h,w,shift):
 def sample(n,j):
  rng=np.random.default_rng([7721,i,j])
  chunks=[example(h,w,rng,512,shift) for _ in range(n//512)]
  return [np.vstack(v) for v in zip(*(x[0] for x in chunks))],np.concatenate([x[1] for x in chunks])
 train,y=sample(2048,0);test,z=sample(8192,1)
 acc=[]
 for name,a,b in zip(names,train,test):
  if name=='bayes':pred=np.sign(b[:,0])
  else:
   scale=StandardScaler(with_mean=name in names[:3]).fit(a)
   fit=LogisticRegression(C=1,max_iter=2000,fit_intercept=False).fit(scale.transform(a),y)
   pred=fit.predict(scale.transform(b))
  acc.append(np.mean((pred*z+1)/2))
 opt,kl=(.5,0) if shift else exact(h,w)
 logit=test[-1][:,0]*z
 se=logit.std(ddof=1)/np.sqrt(len(z))
 assert abs(logit.mean()-kl)<6*se+1e-10
 print(h,*np.round(acc+[opt,kl],4),flush=True)
 return [h,w,int(shift),*acc,opt,kl,logit.mean(),se]
if __name__=='__main__':
 with open('accuracy.csv','w') as f:
  writer=csv.writer(f);writer.writerow(['h','omega','half_turn',*names,'optimal','kl','mean_score','score_se'])
  for i,args in enumerate([(h,.65,False) for h in lags]+[(2,0,False),(4,0,True)]):writer.writerow(run(i,*args))
