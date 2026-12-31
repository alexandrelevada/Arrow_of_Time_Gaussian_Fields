import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
K,T,O='#162f4b','#00766d','#be4716'
plt.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'text.color':K,'axes.labelcolor':K,'axes.titlecolor':K,'axes.titleweight':'bold','axes.titlesize':10})
def save(f,n):
 for ext in ['pdf','png']:f.savefig('Figure%d.%s'%(n,ext),dpi=300,bbox_inches='tight',pad_inches=.055)
L=64;b=.996
k=2*np.pi*np.fft.fftfreq(L);u=np.cos(k);s=np.sin(k);s[L//2]=0
q=1-b*(u[:,None]+u+2*u[:,None]*u)/4
V=(1/q).mean()
def cov(t):
 return np.fft.ifft2(np.exp((-q-1j*s)*t)/q).real
v=cov(0)[0,1]
c=np.array([[V,v],[v,V]])
g=np.mean(s**2/q)
rng=np.random.default_rng(42)
def eta():return np.fft.fft2(rng.normal(size=q.shape),norm='ortho')
z=eta()/np.sqrt(q)
dt=.025;M=np.exp((-q-1j*s)*dt);D=np.sqrt(-np.expm1(-2*q*dt)/q)
t=np.arange(801)*dt
a=[]
for i in t:
 a.append(np.fft.ifft2(z,norm='ortho').real[0,:2])
 z=M*z+D*eta()
a=np.array(a)
np.savetxt('neighbors.csv',np.c_[t,a],delimiter=',',header='time,left,right',comments='')
f=plt.figure(figsize=(7.05,4.95))
gs=f.add_gridspec(2,2,height_ratios=[.56,1],wspace=.29,hspace=.5)
ax=f.add_subplot(gs[0,:])
ax.axvspan(0,6,color='#ecf1fa')
for i,col in enumerate([T,O]):ax.plot(t,a[:,i],color=col,lw=1,label=['Left','Right'][i])
ax.legend(ncol=2,loc='lower right',bbox_to_anchor=(1,1),frameon=False)
ax.set(xlim=(0,20),ylabel='Pixel value',xlabel='Time',xticks=np.arange(0,21,2))
ax.set_title('(a)  Neighboring pixels',loc='left')
cm=LinearSegmentedColormap.from_list('time',['#13a995','#225797','#66136a'])
p=a[t<=6]
for i in range(2):
 ax=f.add_subplot(gs[1,i])
 ax.set_title(['(b)  One path, time 0 to 6','(c)  Mean probability current'][i],pad=9)
 ax.set(xlabel='Left pixel',ylabel='Right pixel',aspect='equal',xlim=(-4,4),ylim=(-4,4),xticks=range(-4,5,2),yticks=range(-4,5,2))
 def flow(n):
  y,x=np.mgrid[-4:4:complex(n),-4:4:complex(n)]
  m=np.stack([x,y],-1);r=m@np.linalg.inv(c)
  return x,y,np.exp(-.5*(r*m).sum(-1)),r
 x,y,d,_=flow(161)
 ax.contour(x,y,d,levels=np.exp(-.5*np.array([2.5,1.7,.9])**2),colors='#bdcfdb',linewidths=.75)
 if i==0:
  line=LineCollection(np.stack([p[:-1],p[1:]],axis=1),cmap=cm,lw=1.1)
  line.set_array(t[:len(p)-1]);ax.add_collection(line)
  for j,lab,col in [(0,'Start',cm(0.)),(-1,'End',cm(1.))]:
   ax.scatter(*p[j],color=col,edgecolor='white',s=36,zorder=4)
   ax.annotate(lab,p[j],xytext=(2.65, -2.2 if j==0 else -3.35),ha='center',color=col,arrowprops=dict(arrowstyle='-',color=col,lw=.7))
 else:
  x,y,d,r=flow(15)
  ax.quiver(x,y,-g*r[:,:,1]*d,g*r[:,:,0]*d,scale=5,color=K,pivot='mid',width=.008,minlength=0)
print('limits',p.min(),p.max(),g)
save(f,6)
f,axes=plt.subplots(3,3,figsize=(7.05,5.95))
f.subplots_adjust(wspace=.09,hspace=.18,right=.92,left=.13)
R=10;sl=slice(32-R,33+R)
maps=[]
for i,h in enumerate([.5,2,6]):
 A=np.fft.fftshift(cov(h)/V)[sl,sl];B=A[::-1,::-1]
 row=[A,(A+B)/2,(A-B)/2];maps.append(row)
 assert np.allclose(row[1]+row[2],A)
 assert np.isclose(row[2][R,R+1],np.mean(s*np.sin(h*s)*np.exp(-q*h)/q)/V)
 print(h,A[R,R+1],A[R,R-1],row[2][R,R+1],np.mean(2*np.sin(h*s)**2/np.expm1(2*q*h))/h)
 for j,ax in enumerate(axes[i]):
  lim=[.8,.8,.15][j]
  im=ax.imshow(row[j],origin='lower',extent=[-10.5,10.5]*2,cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
  ax.plot(0,0,'+',color='black',ms=6)
  ax.set(xticks=[-10,0,10],yticks=[-10,0,10])
  ax.tick_params(labelbottom=i==2,labelleft=j==0,length=2,labelsize=8)
  if j==0:ax.set_ylabel(r'$h=%g$'%h,rotation=0,labelpad=21,va='center',fontsize=11)
  if i==0:ax.set_title(['Full correlation','Symmetric','Antisymmetric'][j],pad=8)
  if i==2:
   cb=f.colorbar(im,cax=ax.inset_axes([0,-.27,1,.06]),orientation='horizontal',ticks=[-lim,0,lim])
   cb.ax.tick_params(labelsize=8,length=2)
print(np.max(np.abs(maps),axis=(0,2,3)))
np.savez('maps.npz',data=maps,h=[.5,2,6])
save(f,7)
