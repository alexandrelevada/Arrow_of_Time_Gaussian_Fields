import numpy as np, matplotlib.pyplot as plt, csv
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator
from matplotlib.patches import Rectangle
plt.rcParams.update({'pdf.fonttype':42,'font.size':8.6,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#142d48','axes.labelcolor':'#142d48','axes.titlecolor':'#142d48'})
K='#142d48';G='#00776f';O='#b3451b'
cm=LinearSegmentedColormap.from_list('field',['#0f2852','#246e95','#e7f1ee','#efaa54','#8f271c'])
L=64
noise=np.random.default_rng(420).normal(size=(L,L))
z=np.fft.fft2(noise)
n=np.fft.fftfreq(L)*L
u=np.cos(2*np.pi*n/L);g=(u[:,None]+u+2*u[:,None]*u)/4
bands=n**2+n[:,None]**2<=4
def save(f,i):
 for ext in ['pdf','png']:f.savefig('Figure%d.%s'%(i,ext),dpi=360,pad_inches=.04,bbox_inches='tight')
 plt.close(f)
data={}; rows=[]
for b in [0,.5,.9,.99,.996,.999]:
 q=1-b*g;S=1/q
 C=np.fft.ifft2(S).real
 x=np.fft.ifft2(z/np.sqrt(q)).real
 assert np.allclose(np.fft.ifft2(q*np.fft.fft2(C)).real,np.eye(L)[0][:,None]*np.eye(L)[0])
 assert np.allclose(np.sum(q*abs(np.fft.fft2(x))**2)/L**2,np.sum(noise**2))
 xi=np.sqrt(3*b/(8*(1-b)))
 assert np.isclose(xi,np.sqrt(S[0,0]/S[0,1]-1)/(2*np.sin(np.pi/L)))
 v=C[0,0];H=.5*(np.log(2*np.pi*np.e)-np.log(q).mean())
 rows.append([b,v,C[0,1]/v,xi,H,.5*np.log(2*np.pi*np.e*v)-H,S[0,0],S[bands].sum()/S.sum(),S[0,0]/S.sum()])
 data[b]=(x,C/v,S,xi)
print(np.round(rows,5))
np.savetxt('statistics.csv',rows,delimiter=',',header='b,variance,corr1,xi,entropy_per_site,total_correlation_per_site,S0,low_band_share,uniform_share',comments='')
f,axs=plt.subplots(2,5,figsize=(7.05,3.55))
f.subplots_adjust(left=.058,right=.997,top=.89,bottom=.17,hspace=.038,wspace=.04)
for j,b in enumerate([0,.5,.9,.99,.999]):
 x=data[b][0]
 for i,X in enumerate([x,x.reshape(16,4,16,4).mean((1,3))]):
  ax=axs[i,j];im=ax.imshow(X,cmap=cm,vmin=-4,vmax=4,interpolation='nearest')
  ax.set_xticks([]);ax.set_yticks([])
  for s in ax.spines.values():s.set_visible(False)
  if j==0:ax.set_ylabel(['Pixel values','Block means'][i],weight='bold')
  if i==0:ax.set_title(r'$b='+str(b)+'$',fontsize=9.5,pad=4)
c=f.colorbar(im,cax=f.add_axes([.29,.092,.47,.028]),orientation='horizontal',ticks=[-4,-2,0,2,4],extend='both')
c.ax.tick_params(labelsize=8,length=2);c.outline.set_visible(False)
save(f,2)
f=plt.figure(figsize=(7.05,4.65))
ax=[f.add_axes([.066+j*.318,.535,.25,.38]) for j in range(3)]
b=.999;x=data[b][0];low=np.fft.ifft2(np.fft.fft2(x)*bands).real
for j,(a,v,title) in enumerate(zip(ax,[x,low,x-low],['Full field','Long waves','Remaining waves'])):
 a.imshow(v,cmap=cm,vmin=-4,vmax=4,interpolation='nearest')
 a.set_title('('+ 'abc'[j]+')  '+title,fontsize=9,weight='bold');a.axis('off')
for j,op in enumerate(['=','+']):f.text(.35+.318*j,.727,op,fontsize=16,ha='center',va='center')
a=f.add_axes([.095,.113,.36,.295]);c=f.add_axes([.585,.113,.36,.295])
lines=[];vals=[]
for b,col,ls in zip([.9,.99,.999],[K,G,O],[':', '--','-']):
 x,C,S,xi=data[b]
 d=np.arange(33)
 a.plot(d,C[0,:33],ls=ls,color=col,lw=1.65)
 c.semilogy(d,S[0,:33],ls=ls,color=col,lw=1.65)
 lines.append(Line2D([],[],color=col,lw=1.65,ls=ls,label=fr'$b={b}$    $\xi={xi:.2f}$'))
 vals.extend(zip([b]*33,d,C[0,:33],S[0,:33]))
a.set(xlabel='Separation (sites)',ylabel='Correlation',ylim=(-.013,1.03))
c.set(xlabel='Wave number index',ylabel='Mean power',ylim=(.5,1800))
for p,t in [(a,'(d)  Spatial correlation'),(c,'(e)  Fourier spectrum')]:
 p.set_title(t,weight='bold',fontsize=9,pad=6);p.set_xticks([0,8,16,24,32]);p.set_xlim(-.3,32);p.grid(axis='y',alpha=.22)
c.axvspan(-.25,2.1,alpha=.09,color=G)
a.legend(handles=lines,fontsize=7.5,frameon=False,handlelength=2,loc='upper right')
save(f,3)
np.savetxt('profiles.csv',vals,delimiter=',',header='b,index,correlation_x,spectrum_x',comments='')
