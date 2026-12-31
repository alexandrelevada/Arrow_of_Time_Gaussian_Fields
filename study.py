import numpy as np, csv
from scipy.integrate import quad
from scipy.stats import t
from sklearn.linear_model import LogisticRegression
pi=np.pi
def save(file,header,rows):
 with open(file+'.csv','w') as f:
  w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
def acc(v):
 if not v.any():return .5
 return 1-quad(lambda t:np.exp(-.5*np.log1p(v/(4*np.sin(t)**2)).sum()),0,pi/2,epsabs=2e-12)[0]/pi
def disk(r2):
 n=np.arange(-int(np.sqrt(r2)),int(np.sqrt(r2))+1)
 x,y=np.meshgrid(n,n)
 i=((x*x+y*y)<=r2)&((x>0)|((x==0)&(y>0)))
 return x[i],y[i]
def field(L,m,x,y):
 a,b=2*pi*x/L,2*pi*y/L
 return m+(1-m)*(.5*(np.sin(a/2)**2+np.sin(b/2)**2)+.5*(1-np.cos(a)*np.cos(b))),.09*np.sin(a)
def weight(q,theta,eta=0):
 return 4*np.sin(theta)**2/(np.expm1(6*q)+np.exp(6*q)*eta*q*(2+eta*q))
def learn():
 rows=[];sizes=[8,32,128,512,2048]
 x,y=disk(296);L=8192; W=np.array([np.sin(2*pi*x/L),np.sin(2*pi*y/L)]).T
 for j,m in enumerate([16/L**2,.004]):
  q,theta=field(L,m,x,y);v=weight(q,theta);opt=acc(np.repeat(v,2))
  for rep in range(40):
   def simulate(split,n):
    rng=np.random.default_rng([38201,j,rep,split]);D=rng.choice([-1,1],size=n)
    r=rng.exponential(2,(n,len(q)))
    A=(D[:,None]*np.exp(-3*q)*np.sin(theta)*r+np.sqrt(-np.expm1(-6*q)*r)*rng.normal(size=r.shape))/q
    return A,D
   X,d=simulate(0,max(sizes));Y,e=simulate(1,4096)
   oracle=np.mean(e*(Y@(q*np.sin(theta)/np.sinh(3*q)))>0)
   result=[]
   for U,V in [(X,Y),(X@W,Y@W)]:
    a=[]
    for n in sizes:
     scale=U[:n].std(axis=0)
     train=U[:n]/scale
     if np.unique(d[:n]).size==1:
      train=np.vstack([train,-train]);labels=np.r_[d[:n],-d[:n]]
     else:labels=d[:n]
     model=LogisticRegression(C=1,fit_intercept=False,max_iter=1500,tol=1e-7).fit(train,labels)
     assert max(model.n_iter_)<1500
     a.append(np.mean(model.predict(V/scale)==e))
    result.append(a)
   for n,a,b in zip(sizes,*result): rows.append([j,rep,n,a,b,oracle,opt,b-a,oracle-b])
 save('runs','fixed rep n free pooled oracle theory gain oracle_minus_pooled',rows)
 a=np.array(rows);out=[]
 for j in range(2):
  for n in sizes:
   z=a[(a[:,0]==j)&(a[:,2]==n),3:]
   out.append([j,n,*z.mean(0),*(t.ppf(.975,39)*z.std(0,ddof=1)/np.sqrt(40))])
 save('training','fixed n free pooled oracle theory gain gap ci_free ci_pooled ci_oracle ci_theory ci_gain ci_gap',out)
if __name__=='__main__':learn()
