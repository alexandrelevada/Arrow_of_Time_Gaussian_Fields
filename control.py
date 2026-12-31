import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad
import matplotlib.pyplot as plt
import csv
out=[]
fig,axes=plt.subplots(1,3,figsize=(7.25,2.65),sharey=True)
for ax,alpha in zip(axes,[.3,.5,.7]):
 for name,col,mark in [('critical','#006c67','o'),('fixed 0.996','#9e4614','s'),('fixed 0.5','#4b5686','^')]:
  vals=[]
  for L in 2**np.arange(4,12):
   b=1-16/L**2 if name=='critical' else float(name.split()[-1])
   R=L**alpha/np.sqrt(np.pi)
   n=np.arange(-int(R),int(R)+1)
   x,y=np.meshgrid(n,n);mask=x*x+y*y<=R*R
   k=2*np.pi*x[mask]/L;l=2*np.pi*y[mask]/L
   Q=(1-b)+b/4*((1-np.cos(k))+(1-np.cos(l))+2*(1-np.cos(k)*np.cos(l)))
   w=4*np.sin(.09*np.sin(k))**2/np.expm1(6*Q)
   p=1-quad(lambda t:np.prod(1/np.sqrt(1+w/(4*np.sin(t)**2))),0,np.pi/2,epsabs=1e-12)[0]/np.pi
   out.append([name,alpha,L,len(Q),p,w.sum()])
   vals.append(p)
  ax.plot(range(4,12),vals,color=col,marker=mark,ms=3,lw=1.4,label={'critical':'Critical window','fixed 0.996':'Fixed b = 0.996','fixed 0.5':'Fixed b = 0.5'}[name])
 ax.set(xticks=[4,7,9,11],xticklabels=[16,128,512,2048],ylim=(.47,1.02),title=r'$\alpha = %g$'%alpha,xlabel='Side length L')
 ax.tick_params(labelsize=8);ax.grid(axis='y',alpha=.25)
axes[0].set_ylabel('Bayes accuracy',fontsize=9)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,fontsize=8)
fig.subplots_adjust(top=.75,bottom=.21,wspace=.17)
plt.savefig('FigureS1.pdf',bbox_inches='tight')
with open('control.csv','w') as f:
 z=csv.writer(f);z.writerow(['regime','alpha','L','modes','accuracy','sum_v']);z.writerows(out)
