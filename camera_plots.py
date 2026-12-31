import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from camera import sigma
K,T,O,P='#142d4b','#00766c','#bb4818','#74409a'
plt.rcParams.update({'pdf.fonttype':42,'font.size':8,'axes.spines.right':False,'axes.spines.top':False,'text.color':K,'axes.labelcolor':K,'axes.titlecolor':K,'axes.titleweight':'bold','axes.titlesize':9})
def save(f,n):
 for ext in ['pdf','png']:f.savefig('Figure%d.%s'%(n,ext),dpi=320,bbox_inches='tight',pad_inches=.055)
d=np.load('movie.npz')
cm=LinearSegmentedColormap.from_list('pix',['#0f2852','#246e95','#e7f1ee','#efaa54','#8f271c'])
f,axes=plt.subplots(5,5,figsize=(6.85,5.05))
f.subplots_adjust(left=.275,right=.975,bottom=.07,top=.92,wspace=.06,hspace=.09)
for i,row in enumerate(axes):
 for j,ax in enumerate(row):
  im=ax.imshow(d['images'][i,j],vmin=-4,vmax=4,cmap=cm,interpolation='nearest')
  ax.axis('off')
  if i==0:ax.set_title('Frame '+str(j))
  if j==0:
   col=[K,K,P,O,T][i]
   ax.text(-.25,.65,['High resolution','Intermediate','Near resonance','Half turn','Beyond resonance'][i],transform=ax.transAxes,ha='right',weight='bold',fontsize=9,color=col)
   ax.text(-.25,.29,['0.5','2','3.92','4','6'][i].join([r'$h=','$'])+'   '+[r'$\pi/8$',r'$\pi/2$',r'$0.98\pi$',r'$\pi$',r'$1.5\pi$'][i],transform=ax.transAxes,ha='right',color=col)
f.colorbar(im,cax=f.add_axes([.028,.061,.18,.015]),ticks=[-4,0,4],orientation='horizontal')
save(f,12)
a=np.genfromtxt('camera_theory.csv',names=True,delimiter=',')
b=np.genfromtxt('camera_test.csv',names=True,delimiter=',')
h=a['h']
f,axes=plt.subplots(2,2,figsize=(7.08,4.67))
f.subplots_adjust(hspace=.52,wspace=.3,top=.92,bottom=.13)
for j,ax in enumerate(axes.flat):
 ax.set(xlim=(0,12.4),xticks=[0,2,4,6,8,10,12])
 ax.set_title(['(a)  Recorded entropy production','(b)  Slowest active plane','(c)  One pair of frames','(d)  Two independent pairs'][j],loc='left')
 if j>1:ax.set_xlabel('Frame interval $h$')
 ax.grid(axis='y',alpha=.2)
 for z in [4,8,12]:ax.axvline(z,color=O,alpha=.5,ls=':',lw=1)
 if j==0:
  ax.plot(h,a['rate'],color=T,lw=1.6)
  ax.set_yscale('symlog',linthresh=.01,linscale=.5)
  ax.set(ylim=(-.004,250),yticks=[0,.01,.1,1,10,100],yticklabels=['0','.01','.1','1','10','100'],ylabel='Nats per unit time')
 elif j==1:
  ax.plot(h,a['asym'],color=P,lw=1.65);ax.axhline(0,color=K,lw=.6)
  ax.set(ylim=(-1,1),ylabel='Signed correlation')
 else:
  ax.set(ylim=(46,103),yticks=[50,60,70,80,90,100],ylabel='Accuracy (%)')
  if j==2:
   ax.plot(h,100*a['bayes'],lw=1.5,color=K,label='Bayes')
   ax.plot(h,100*a['noisy'],lw=1.2,ls='--',color=P,label='Noisy')
   ax.plot(b['h'],100*b['logistic'],'o',color=T,ms=3,mfc='white',label='Logistic')
  else:
   ax.plot(h,100*a['repeat'],lw=1.4,color=O,ls='--',label=r'$h,\ h$')
   ax.plot(h,100*a['two_rates'],lw=1.65,color=T,label=r'$h,\ h/\sqrt{2}$')
  ax.legend(loc='lower left',bbox_to_anchor=(-.02,.0),frameon=True,edgecolor='none',fontsize=6.3,handlelength=1.1,borderpad=.25)
save(f,13)
