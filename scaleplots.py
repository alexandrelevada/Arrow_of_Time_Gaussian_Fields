import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import LogNorm,Normalize
from matplotlib.ticker import NullLocator
K,T,O='#142d4b','#00766c','#bb4818'
plt.rcParams.update({'pdf.fonttype':42,'font.size':8,'axes.spines.right':False,'axes.spines.top':False,'text.color':K,'axes.labelcolor':K,'axes.titlecolor':K,'axes.titleweight':'bold','axes.titlesize':9})
def save(f,n):
 for ext in ['pdf','png']:f.savefig('Figure%d.%s'%(n,ext),dpi=320,bbox_inches='tight',pad_inches=.055)
d=np.load('mode_data.npz')
f,axes=plt.subplots(2,4,figsize=(7.08,3.83))
f.subplots_adjust(wspace=.1,hspace=.15,bottom=.18,left=.09,right=.99)
for j,(title,norm,ticks) in enumerate([('Power & lifetime',LogNorm(.5,260),[1,10,100]),('Angular speed',Normalize(0,.03),[0,.015,.03]),('Continuous rate',LogNorm(1e-7,.03),[1e-6,1e-4,1e-2]),('Sampled rate',LogNorm(1e-7,.03),[1e-6,1e-4,1e-2])]):
 for i,name in enumerate(['local','uniform']):
  ax=axes[i,j]
  data=[d['power'],abs(d[name+'_nu']),d[name+'_rate'],d[name+'_obs']][j]
  cm=plt.get_cmap('magma').copy();cm.set_bad('#09071a');cm.set_under("#000002")
  im=ax.imshow(np.fft.fftshift(data),cmap=cm,norm=norm,origin='lower',interpolation='nearest',extent=[-32.5,31.5]*2)
  ax.set(xticks=[],yticks=[])
  if j==0:ax.set_ylabel(['Local drift','Uniform speed'][i],weight='bold',color=[T,O][i])
  if i==0:ax.set_title(title)
  if i==1:
   cb=f.colorbar(im,cax=ax.inset_axes([.04,-.14,.92,.055]),orientation='horizontal',ticks=ticks)
   cb.ax.xaxis.set_minor_locator(NullLocator());cb.ax.tick_params(labelsize=7,length=2)
save(f,10)
a=np.genfromtxt('recovery.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
z=np.genfromtxt('scaling.csv',names=True,delimiter=',')
f,axes=plt.subplots(2,2,figsize=(7.08,4.65))
f.subplots_adjust(wspace=.27,hspace=.55,top=.84)
for ax,key,name in zip(axes.flat,['continuous','sampled','accuracy','size'],['(a)  Continuous dissipation','(b)  Sampled evidence','(c)  Two-frame accuracy','(d)  Growing critical lattices']):
 ax.set_title(name,loc='left')
 ax.grid(axis='y',alpha=.24)
 for i,(col,lab) in enumerate([(T,'Local drift'),(O,'Uniform speed')]):
  drive=['local','uniform'][i]
  m=a[a['drive']==drive]
  if key=='size':
   ax.plot(z['L'],z[drive]*100,'o-',color=col,ms=3,lw=1.6)
  else:
   x=m['count']/4096*100
   ax.plot(x,100*m[key],color=col,label=lab,lw=1.85)
   ax.plot(x[9],100*m[key][9],'o',color=col,ms=4)
 if key=='size':
  ax.set_xscale('log',base=2);ax.set(xticks=[16,64,256,1024,2048],xticklabels=['16','64','256','1024','2048'],xlabel='Side length $L$',ylabel='Dissipation retained (%)',ylim=(-2,55))
  ax.axhline(50,ls=':',color=K)
 else:
  if key=='continuous':ax.plot(x,100*m['power'],ls='--',color=K,label='Snapshot power',lw=1.3)
  ax.set_xscale('log');ax.set(xticks=[.03,.1,1,10,100],xticklabels=['0.03','0.1','1','10','100'],xlabel='Modes retained (%)',xlim=(.022,120))
  ax.xaxis.set_minor_locator(NullLocator())
  if key=='accuracy':ax.set(ylabel='Accuracy (%)',ylim=(48,90))
  else:ax.set(ylabel='Share retained (%)',ylim=(-4,104))
f.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,.97))
save(f,11)
