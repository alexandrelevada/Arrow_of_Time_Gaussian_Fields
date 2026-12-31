"""Smallest full low-pass disk for a target success probability."""
import numpy as np,csv
from scipy.special import ndtri
from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss
import matplotlib.pyplot as plt
from scales import acc
h=3.;om=.03;target=.90
def solve(L,m):
 r=8
 while True:
  n=np.arange(-r,r+1)
  n=n[(n>=-L//2)&(n<L//2)]
  j=n*n+n[:,None]**2
  i,l=np.where(j<=r*r)
  rr=j[i,l]
  idx=rr.argsort()
  rr=rr[idx]
  k=2*np.pi*n[l[idx]]/L;t=2*np.pi*n[i[idx]]/L
  q=m+(1-m)*(.5*(np.sin(k/2)**2+np.sin(t/2)**2)+.5*(1-np.cos(k)*np.cos(t)))
  v=4*np.sin(om*h*np.sin(k))**2/np.expm1(2*h*q)
  if acc(v)>=target: break
  if r>=L:raise ValueError((L,m,acc(v)))
  r*=2
 rad,counts=np.unique(rr,return_counts=True);cnt=counts.cumsum()
 lo=0;hi=len(rad)-1
 while hi>lo+1:
  z=(lo+hi)//2
  if acc(v[:cnt[z]])<target:lo=z
  else:hi=z
 out=[]
 for j in [lo,hi]:
  w=v[:cnt[j]];a=acc(w)
  # independent quadrature via sign inversion of the Gaussian mixture
  check=.5+quad(lambda u:np.exp(-.5*np.log1p(w*(u*u-1j*u)).sum()).imag/u,0,np.inf,epsabs=1e-11)[0]/np.pi
  assert abs(check-a)<1e-8
  out.extend([rad[j],cnt[j],a,check])
 assert out[2]<target<=out[6]
 return out
rows=[]
for n in range(7,14):
 L=2**n
 for name,m in [('critical',16/L**2),('intermediate',1/L),('fixed',.004)]:
  rows.append([name,L,m,*solve(L,m)])
  print(name,L,rows[-1][-3],rows[-1][-2],flush=True)
with open('budget.csv','w') as f:
 z=csv.writer(f);z.writerow('regime L mass prior_r2 prior_M prior_p prior_check r2 M p check'.split());z.writerows(rows)
# Infinite-size shell check at critical scaling
n=np.arange(-32,33)
r2=n**2+n[:,None]**2
v=2*h*om**2*(2*np.pi*n)**2/(16+3/8*(2*np.pi)**2*r2)
for r in sorted(set(r2.ravel())):
 m=r2<=r
 if acc(v[m])>=target:
  print('limit',m.sum(),acc(v[r2<r]),acc(v[m]));break
# Probability for a fixed disk of 941 coordinates
assert m.sum()==941
f,(ax,bx)=plt.subplots(1,2,figsize=(7.12,3.16))
f.subplots_adjust(left=.095,right=.97,bottom=.2,top=.76,wspace=.32)
colors=['#00756b','#a84912','#4a5688']
extra=[]
for col,key,lab,mark in zip(colors,['critical','intermediate','fixed'],[r'Critical  $m=16/L^2$',r'Intermediate  $m=1/L$',r'Fixed  $m=0.004$'],['o','s','^']):
 sub=[z for z in rows if z[0]==key and z[1]>=256]
 Ls=[z[1] for z in sub]
 ps=[]
 for name,L,mass,*_ in sub:
  k=2*np.pi*n/L
  q=mass+(1-mass)*(1-(np.cos(k)+np.cos(k[:,None])+2*np.cos(k)*np.cos(k[:,None]))/4)
  w=4*np.sin(om*h*np.sin(k))**2/np.expm1(2*h*q)
  ps.append(100*acc(w[m])); extra.append([key,L,ps[-1]/100])
 ax.plot(Ls,[z[-3] for z in sub],color=col,marker=mark,mfc='white',ms=4,label=lab,lw=1.55)
 bx.plot(Ls,ps,color=col,marker=mark,mfc='white',ms=4,lw=1.55)
for g,title in [(ax,'(a)  Target accuracy of 90%'),(bx,'(b)  Fixed budget of 941 modes')]:
 g.set_xscale('log',base=2);g.set_xticks(Ls,[str(l) for l in Ls]);g.set_xlabel('Side length $L$',fontsize=9)
 g.tick_params(labelsize=7.5);g.set_title(title,loc='left',weight='bold',fontsize=9.3,color='#12324a',pad=7)
 g.grid(axis='y',alpha=.25);g.spines[['top','right']].set_visible(False)
ax.set_yscale('log');ax.set_yticks([1000,2000,4000,8000,12000],['1000','2000','4000','8000','12000']);ax.minorticks_off()
ax.set_ylabel('Real modes required',fontsize=9)
bx.set_ylabel('Bayes accuracy (%)',fontsize=9);bx.set_ylim(48,94);bx.axhline(50,color='gray',ls=':',lw=1)
f.legend(*ax.get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,fontsize=8)
for ext in ['pdf','png']:f.savefig('Budget.'+ext,bbox_inches='tight',dpi=320)
with open('fixed941.csv','w') as f:
 z=csv.writer(f);z.writerow(['regime','L','accuracy']);z.writerows(extra)
