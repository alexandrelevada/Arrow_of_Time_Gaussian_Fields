from study import *
def run():
 rows=[]
 for R in [4,8,16,32,64]:
  L=4*R**3;x,y=disk(R**2)
  W=np.array([np.sin(2*pi*x/L),np.sin(2*pi*y/L)]).T
  for fixed,m in enumerate([16/L**2,.004]):
   q,_=field(L,m,x,y)
   rng=np.random.default_rng([210,R,fixed])
   def features(c):
    theta=.09*c@W.T
    r=rng.exponential(2,theta.shape)
    return (((np.sin(theta)*np.exp(-3*q)*r+np.sqrt(-np.expm1(-6*q)*r)*rng.normal(size=r.shape))/q)@W)
   hits=0;tot=8192
   for _ in range(tot//128):
    ang=rng.uniform(0,2*pi,128)
    c=np.stack([np.cos(ang),np.sin(ang)],axis=1)
    # Label-aligned areas have exactly the forward law in either class.
    hits+=((features(c)*features(c)).sum(1)>0).sum()
   p=hits/tot;z=1.96
   center=(p+z*z/(2*tot))/(1+z*z/tot)
   margin=z*np.sqrt(p*(1-p)/tot+z*z/(4*tot**2))/(1+z*z/tot)
   rows.append([R,L,1+2*len(q),fixed,hits,tot,p,center-margin,center+margin])
 save('onepair','R L M fixed hits total accuracy lower upper',rows)
if __name__=='__main__':run()
