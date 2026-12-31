import numpy as np
from scipy.integrate import quad
import csv
def modes(L,b):
 n=np.rint(L*np.fft.fftfreq(L)).astype(int)
 k=n*2*np.pi/L
 c=np.cos(k)
 q=1-b*(c+c[:,None]+2*c*c[:,None])/4
 s=np.sin(k);s[0]=s[L//2]=0
 return q,s+np.zeros_like(q),n**2+n[:,None]**2
def acc(v):
 if not v.any():return .5
 return 1-quad(lambda t:np.exp(-.5*np.log1p(v/(4*np.sin(t)**2)).sum()),0,np.pi/2,epsabs=1e-12)[0]/np.pi
def study():
 L=64;b=.996;h=3.
 q,s,r=modes(L,b)
 w=.03;u=w*np.sqrt((s*s/q).sum()/((s!=0)/q).sum())
 print('w,u',w,u)
 maps={'q':q,'power':1/q,'r2':r}
 rows=[]
 for name,nu in [('local',w*s),('uniform',u*np.sign(s))]:
  rate=nu**2/q
  obs=2*np.sin(nu*h)**2/(h*np.expm1(2*q*h))
  maps.update({name+'_nu':nu,name+'_rate':rate,name+'_obs':obs})
  print(name,rate.sum(),obs.sum(),acc(2*h*obs))
  for j in np.unique(r):
   m=r<=j
   v=2*h*obs[m]
   row=[name,j,m.sum(),(1/q[m]).sum()/(1/q).sum(),rate[m].sum()/rate.sum(),obs[m].sum()/obs.sum(),acc(v)]
   rows.append(row)
   if j in [4,9,16,64]: print(*row)
 np.savez('mode_data.npz',**maps)
 with open('recovery.csv','w') as f:
  z=csv.writer(f);z.writerow(['drive','radius_squared','count','power','continuous','sampled','accuracy']);z.writerows(rows)
 with open('scaling.csv','w') as f:
  z=csv.writer(f);z.writerow(['L','b','count','local','uniform','local_density','uniform_density','local_accuracy_h3'])
  for L in [16,32,64,128,256,512,1024,2048]:
   b=1-16/L**2
   q,s,r=modes(L,b)
   m=r<=L/np.pi
   a=s*s/q;d=(s!=0)/q
   z.writerow([L,b,m.sum(),a[m].sum()/a.sum(),d[m].sum()/d.sum(),a.mean(),d.mean(),acc(4*np.sin(3*.03*s[m])**2/np.expm1(6*q[m]))])
if __name__=='__main__':study()
