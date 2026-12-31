"""Paired stationary Gaussian movies on a periodic 64 x 64 grid."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
rng=np.random.default_rng(420)
L=64; a=.94; shift=8; beta=.996
c=np.cos(2*np.pi*np.arange(L)/L)
q=1-beta*(c[:,None]+c+2*c[:,None]*c)/4
def draw():
 return np.fft.ifft2(np.fft.fft2(rng.normal(size=(L,L)))/np.sqrt(q)).real
x=[draw()]
for i in range(4): x.append(a*x[-1]+np.sqrt(1-a*a)*draw())
X=np.array(x);Y=np.array([np.roll(u,i*shift,axis=1) for i,u in enumerate(X)])
assert np.allclose(abs(np.fft.fft2(X)),abs(np.fft.fft2(Y)))
C=np.fft.ifft2(1/q).real;C/=C[0,0]
COL=['#006d70','#bb491b'];K='#182f49'
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'text.color':K,'axes.labelcolor':K})
f=plt.figure(figsize=(7.05,4.45))
grid=f.add_gridspec(3,5,left=.117,right=.98,bottom=.11,top=.93,hspace=.14,wspace=.06,height_ratios=[1,1,1.06])
cm=LinearSegmentedColormap.from_list('field',['#0f2852','#246e95','#e7f1ee','#efaa54','#8f271c'])
lim=2.65*np.sqrt(np.mean(1/q))
for i,row in enumerate([X,Y]):
 for j,z in enumerate(row):
  ax=f.add_subplot(grid[i,j]);ax.imshow(z,cmap=cm,vmin=-lim,vmax=lim,interpolation='nearest');ax.axis('off')
  if not i:ax.set_title('Frame '+str(j),fontsize=9,weight='bold',pad=4,color=K)
  if not j:ax.text(-.08,.5,['(a)  A','(b)  B'][i],ha='right',va='center',transform=ax.transAxes,weight='bold',color=COL[i])
ax=f.add_axes([.15,.11,.79,.207])
d=np.arange(-26,27)
for i,sh in enumerate([0,shift]):
 ax.plot(d,a*C[0,(d-sh)%L],color=COL[i],lw=1.8,label=['A   No shift','B   Shift by 8 sites'][i])
ax.set(xlim=(-26,26),ylim=(0,1.05),xticks=[-24,-16,-8,0,8,16,24],xlabel='Horizontal separation (sites)',ylabel='Correlation')
ax.axvline(0,color=K,lw=.65,ls=':');ax.legend(loc='upper left',frameon=False,fontsize=8)
ax.text(-.108,1,'(c)',transform=ax.transAxes,weight='bold')
np.savetxt('correlations.csv',np.c_[d,a*C[0,d%L],a*C[0,(d-shift)%L]],delimiter=',',header='offset,A,B',comments='')
for ext in ['pdf','png']:f.savefig('Figure1.'+ext,bbox_inches='tight',dpi=320,pad_inches=.05)
