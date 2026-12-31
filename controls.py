from study import *
def scaling():
 rows=[];fits=[]
 for d in [1,2,3]:
  for z,p in [(2,1),(2,2),(3,1),(4,2)]:
   for fixed in [0,1]:
    s=2*p if fixed else 2*p-z
    ac=max(0,s)/(d+max(0,s))
    for beta in ([1+d/s+shift for shift in (-.2,0,.2)] if s>0 else [2]):
     data=[]
     for R in [8,16,32,64]:
      L=round(256*R**beta)
      a=np.indices((R+1,)*d).reshape(d,-1)
      a=a[:,(a*a).sum(0)<=R*R]
      mult=2**(a>0).sum(0)
      k=a*(2*pi/L)
      r=np.sqrt((4*np.sin(k/2)**2).sum(0))
      q=(1. if fixed else 16/L**z)+r**z
      theta=.5*np.sin(k[0])*r**(p-1)
      v=4*np.sin(theta)**2/np.expm1(q)
      total=mult@v;M=mult.sum()
      rows.append([d,z,p,fixed,s,ac,1/beta,R,L,M,total,acc(np.repeat(v,mult))])
      data.append(np.log([L,total]))
     slope=np.polyfit(*np.array(data)[-3:].T,1)[0]
     fits.append([d,z,p,fixed,s,ac,1/beta,(d+s)/beta-s,slope])
 save('scaling','d z p fixed s alpha_c alpha R L M V accuracy',rows)
 save('fits','d z p fixed s alpha_c alpha prediction slope',fits)
def noise():
 rows=[]
 for L in [512,2048,8192,32768]:
  for eta in [0,.3,1,3,9,30]:
   x,y=disk(10000);order=np.argsort(x*x+y*y)
   r=(x*x+y*y)[order];q,theta=field(L,16/L**2,x[order],y[order])
   v=weight(q,theta,eta)
   def prob(j):return acc(np.repeat(v[:j],2))
   n=np.cumsum(np.unique(r,return_counts=True)[1]);lo=-1;hi=len(n)
   while hi-lo>1:
    i=(hi+lo)//2
    if prob(n[i])>=.9:hi=i
    else:lo=i
   if hi==len(n):
    rows.append([L,eta,prob(470),'>31417',prob(n[-1]),'']);continue
   rows.append([L,eta,prob(470),1+2*n[hi],prob(n[lo]),prob(n[hi])])
  for rho in [.001,.01,.1]:
   v=weight(q,theta,rho/q)
   rows.append([L,'relative'+str(rho),prob(470),'','',''])
 save('noise','L variance p941 M90 below above',rows)
def bands():
 rows=[]
 for L in [256,512,1024,2048]:
  x,y=np.meshgrid(np.arange(L//2),np.arange(-L//2,L//2))
  i=(x>0)|((x==0)&(y>0));x=x[i];y=y[i]
  # Nyquist column contributes no drive and cannot enter these selections.
  r=x*x+y*y
  for j,m in enumerate([16/L**2,.004]):
   q,theta=field(L,m,x,y);v=weight(q,theta);S=(theta/3)**2/q
   rng=np.random.default_rng([15,L,j])
   for name,ids in [('disk',np.where(r<=296)[0]),('ring',np.lexsort((rng.random(len(r)),abs(r-(L//8)**2)))[:470]),('best',np.argpartition(-v,469)[:470])]:
    assert len(ids)==470
    rows.append([L,j,name,acc(np.repeat(v[ids],2)),S[ids].sum()/S.sum(),v[ids].sum()/v.sum(),np.mean(np.sqrt(r[ids]))/L])
 save('bands','L fixed band accuracy F KLshare mean_radius',rows)
if __name__=='__main__':noise();bands();scaling()
