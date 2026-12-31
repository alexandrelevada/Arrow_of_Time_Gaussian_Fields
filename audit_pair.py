"""Independent Cartesian OU test. No imports from the simulation code."""
import numpy as np, csv
from scipy.linalg import expm
from scipy.stats import binomtest
rng=np.random.default_rng(67291)
R=32; L=4*R**3; h=3.; speed=.03
x,y=np.mgrid[-R:R+1,-R:R+1].reshape(2,-1)
k=2*np.pi/L*np.stack([x,y],1)[(x*x+y*y<=R*R)&((x>0)|((x==0)&(y>0)))]
u=np.sin(k);t2=np.square(u).sum(1)
def rates(m):
 a,b=np.sin(k.T/2)**2
 return m+(1-m)*(1.5*(a+b)-2*a*b)
def vec(c,m,eps):
 q=rates(m);angle=h*((c@u.T)*(1+eps*t2))
 X,Y,Z,W=rng.standard_normal((4,len(c),len(q)))
 B=np.exp(-h*q)*np.sin(angle);C=np.exp(-h*q)*np.cos(angle)
 S=np.sqrt(-np.expm1(-2*h*q))
 P=C*X-B*Y+S*Z;Q=B*X+C*Y+S*W
 D=rng.choice([-1,1],len(c))
 F=(np.where(D[:,None]>0,X*Q-Y*P,P*Y-Q*X)/q)@u
 return D,F
def crosscheck():
 errors=[]
 for q in [1e-6,.004,.3,1.2]:
  for nu in [-.12,0,.03]:
   A=expm(h*np.array([[-q,-nu],[nu,-q]]))
   cov=np.block([[np.eye(2),A.T],[A,np.eye(2)]])/q
   inv=np.linalg.inv(cov);rr=[2,3,0,1];P=inv[np.ix_(rr,rr)]-inv
   J=np.array([[0,1],[-1,0]]);T=np.block([[np.zeros((2,2)),J],[J.T,np.zeros((2,2))]])/2
   ref=[np.trace(T@cov),2*np.trace(T@cov@T@cov),.5*np.trace(P@cov)]
   a=np.exp(-q*h);s=np.sin(nu*h)
   form=[2*a*s/q,(4*a*a*s*s+2*(1-a*a))/q**2,4*s*s/np.expm1(2*q*h)]
   np.testing.assert_allclose(ref,form,rtol=1e-7,atol=1e-7)
   errors.append(np.max(abs(np.array(ref)-form)/(1+np.abs(form))))
 print('largest scaled error',max(errors))
crosscheck()
rows=[]
for m,eps,orientation in [(16/L**2,0,'shared'),(16/L**2,.5,'shared'),(.004,0,'shared'),(16/L**2,0,'independent'),(16/L**2,0,'opposite'),(16/L**2,0,'rot30')]:
 hits=0;n=4096
 for _ in range(n//128):
  def drift():
   a=rng.uniform(0,2*np.pi,128)
   return speed*np.stack([np.cos(a),np.sin(a)],1)
  c=drift()
  D,F=vec(c,m,eps)
  E,G=vec(c if orientation=='shared' else c@np.array([[np.sqrt(3),1],[-1,np.sqrt(3)]])/2 if orientation=='rot30' else -c if orientation=='opposite' else drift(),m,eps)
  hits+=np.count_nonzero((F*G).sum(1)*D*E>0)
 low,high=binomtest(hits,n).proportion_ci(method='wilson')
 rows.append([L,R,m,eps,orientation,n,hits,hits/n,low,high])
with open('audit_pair.csv','w') as f:
 w=csv.writer(f);w.writerow('L R mass cubic orientation n hits p low high'.split());w.writerows(rows)
