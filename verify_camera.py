import numpy as np
from camera import Q,sg,H,omega,acc,v
from scipy.linalg import expm
from sklearn.metrics import accuracy_score
rng=np.random.default_rng(672)
for h in [3.92,4,6,8,12]:
 for q in np.unique(Q[sg>0]):
  R=np.array([[0,-1.],[1.,0]])
  B=-q*np.eye(2)+omega*R
  A=expm(B*h)
  if h in (4,8,12):
   for i in range(1,5):
    E=expm(B*h*i)
    assert np.allclose(E,E.T,atol=1e-11)
   assert np.allclose(A,expm((B+2*omega*R)*h))
  for d in (0,1):
   C=np.eye(2)*(1/q+d)
   P=np.block([[C,A.T/q],[A/q,C]])
   Z=np.block([[C,A/q],[A.T/q,C]])
   k=(np.trace(np.linalg.solve(Z,P))-4)/2
   assert np.isclose(k,4*np.sin(omega*h)**2/(np.exp(2*q*h)*(1+q*d)**2-1),atol=1e-10)
print('Matrix checks passed')
def pair(h,d=0,n=8192):
 q=Q[sg>0]
 x,y,u,w,e,g,i,j=rng.normal(size=(8,n,len(q)))
 x/=np.sqrt(q);y/=np.sqrt(q)
 a=np.exp(-q*h); s=np.sin(omega*h) if h%4 else 0
 c=np.cos(omega*h);sd=np.sqrt((1-a*a)/q)
 p=a*(c*x-s*y)+sd*u+np.sqrt(d)*e
 t=a*(s*x+c*y)+sd*w+np.sqrt(d)*g
 x+=np.sqrt(d)*i;y+=np.sqrt(d)*j
 return (2*a*s*q*(x*t-y*p)/((1+d*q)**2-a*a)).sum(1)
with open('camera_check.csv','w') as f:
 print('h,noisy_theory,noisy_sim,two_theory,two_sim',file=f)
 for h in [3.92,4,6,8,12]:
  p1=acc(v(h/4,1));p2=acc(np.r_[v(h/4),v(h/4/np.sqrt(2))])
  a1=(1+np.sign(pair(h,1)).mean())/2;a2=(1+np.sign(pair(h)+pair(h/np.sqrt(2))).mean())/2
  assert max(abs(p1-a1),abs(p2-a2))<.025
  print(h,p1,a1,p2,a2,sep=',',file=f)
