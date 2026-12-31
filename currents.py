"""Generate Figs. 4 and 5. Model time, ensemble means and exact Gaussian transitions."""
import numpy as np, matplotlib.pyplot as plt, csv
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
K,G,O='#142d48','#00776f','#b3451b'
plt.rcParams.update({'pdf.fonttype':42,'font.size':8.5,'axes.spines.right':False,'axes.spines.top':False,'text.color':K,'axes.labelcolor':K,'axes.titlecolor':K,'axes.titleweight':'bold','axes.titlesize':9,'legend.frameon':False})
def save(f,n):
 for ext in ['pdf','png']:f.savefig('Figure%d.%s'%(n,ext),dpi=340,bbox_inches='tight',pad_inches=.05)
 plt.close(f)
f,axes=plt.subplots(1,4,figsize=(7.08,2.37))
f.subplots_adjust(left=.022,right=.986,wspace=.09,bottom=.15,top=.86)
r=np.linspace(-2.65,2.65,301);x,y=np.meshgrid(r,r)
s=np.arange(-2,2.01,.5);X,Y=np.meshgrid(s,s);p=np.exp(-(X*X+Y*Y)/2)/(2*np.pi)
for j,(ax,w) in enumerate(zip(axes,[0,.5,1,2])):
 ax.set_aspect('equal')
 ax.contourf(x,y,np.exp(-(x*x+y*y)/2),levels=np.linspace(0,1,80),cmap=LinearSegmentedColormap.from_list('heat',['#f7fafc','#aedbd7','#359c96']))
 ax.contour(x,y,x*x+y*y,levels=[.5,2,4.5],colors='#ffffff',linewidths=.65)
 if w:
  u=-w*Y*p;v=w*X*p;ok=(np.hypot(X,Y)<=2.06)&(X*X+Y*Y>0)
  ax.quiver(X[ok],Y[ok],u[ok],v[ok],pivot='mid',angles='xy',scale_units='xy',scale=.31,width=.009,headwidth=3.3,headlength=3.9,minlength=0,color=K)
 ax.set_title('('+ 'abcd'[j]+')   '+fr'$\omega={w:g}$')
 ax.text(.5,-.13,fr'$\sigma={2*w*w:g}$',ha='center',transform=ax.transAxes,fontsize=9,color=O)
 ax.axis('off')
save(f,4)
L=64;N=L**2;b=.996;B=512
k=2*np.pi*np.fft.fftfreq(L);u=np.cos(k);s=np.sin(k);s[L//2]=0
q=1-b*(u[:,None]+u+2*u[:,None]*u)/4
V=(1/q).mean();d=np.arange(33);C=np.fft.ifft2(1/q).real[0,:33]/V
cost=np.mean(s**2/q)
h=np.linspace(0,8,161)
def asym(w,t):return np.mean(np.exp(-q*t)*s*np.sin(w*t*s)/q)/V
rng=np.random.default_rng(6301)
cm=LinearSegmentedColormap.from_list('field',['#0f2852','#246e95','#e7f1ee','#efaa54','#8f271c'])
f=plt.figure(figsize=(7.08,5.8))
grid=f.add_gridspec(3,3,height_ratios=[1.08,1,1.06],left=.075,right=.98,top=.945,bottom=.135,wspace=.39,hspace=.62)
axes=[f.add_subplot(grid[i,j]) for i in range(2) for j in range(3)]
A=f.add_subplot(grid[2,:2]);E=f.add_subplot(grid[2,2])
bins=np.linspace(-5,5,42);cent=(bins[1:]+bins[:-1])/2
res=[];static=[];hist=[];stat=[]
for j,(w,col,mark) in enumerate([(0,G,'o'),(1,O,'s')]):
 F=np.fft.fft2(rng.normal(size=(B,L,L)),norm='ortho')/np.sqrt(q)
 x=np.fft.ifft2(F,norm='ortho').real
 P=np.mean(abs(F)**2,axis=0)
 T=np.fft.ifft2(P).real[0,:33]/V
 density=np.histogram(x,bins=bins)[0]/(N*B*np.diff(bins))
 hist.extend(zip([w]*len(cent),cent,density))
 static.extend(zip([w]*33,d,C,T,1/q[0,:33],P[0,:33]))
 ax=axes[j];ax.imshow(x[0],vmin=-4,vmax=4,cmap=cm,interpolation='nearest');ax.axis('off')
 ax.set_title(['(a)  Reversible','(b)  Driven'][j],color=col)
 
 for ax,xx,yy in [(axes[2],cent,density),(axes[3],d,T),(axes[4],d,P[0,:33])]:
  ax.plot(xx,yy,color=col,marker=mark,ls='none',ms=3.7,mfc='none',markeredgewidth=.85,markevery=(j,2))
 D=(np.roll(x,1,2)-np.roll(x,-1,2))/2
 rate=w*w*(D**2).mean((1,2));stat.append([w,cost*w*w,rate.mean(),rate.std(ddof=1)/np.sqrt(B)])
 print('w, EPR/site, sample, SE',stat[-1], 'V',V)
 E.bar(j,w*w*cost,color=col,width=.6)
 E.text(j,w*w*cost+.025,f'{w*w*cost:.3f}',ha='center',color=col,weight='bold')
 A.plot(h,[asym(w,t) for t in h],color=col,lw=1.65)
 for t in h[::10]:
  noise=np.fft.fft2(rng.normal(size=x.shape),norm='ortho')
  Ft=F*np.exp((-q-1j*w*s)*t)+noise*np.sqrt(-np.expm1(-2*q*t)/q)
  xt=np.fft.ifft2(Ft,norm='ortho').real
  a=(D*xt).mean((1,2))/V
  se=a.std(ddof=1)/np.sqrt(B)
  res.append([w,t,asym(w,t),a.mean(),se])
  A.errorbar(t,a.mean(),yerr=1.96*se,fmt=mark,color=col,ms=3.3,mfc='white',capsize=1.3,lw=.8)
 del F,noise,x,D,xt,Ft
axes[2].plot(cent,np.exp(-cent**2/(2*V))/np.sqrt(2*np.pi*V),color=K,lw=.9)
axes[3].plot(d,C,color=K,lw=.9)
axes[4].semilogy(d,1/q[0,:33],color=K,lw=.9)
axes[5].axis('off')
axes[5].imshow(np.fft.fftshift(np.log10(1/q)),cmap='viridis',origin='lower',interpolation='nearest',extent=[-32,32,-32,32])
axes[5].text(.5,1.09,'(f)  Mean power map',weight='bold',ha='center',fontsize=9,transform=axes[5].transAxes)
for ax,name,xl in [(axes[2],'(c)  Intensity density','Pixel value'),(axes[3],'(d)  Spatial correlation','Separation (sites)'),(axes[4],'(e)  Mean power','Wave number index'),(A,'(g)  Directional correlation','Time lag'),(E,'(h)  Rate per site','')]:
 ax.set_title(name,pad=6);ax.set_xlabel(xl);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.tick_params(labelsize=7.6)
for ax in axes[3:5]:ax.set_xticks([0,8,16,24,32])
E.set_xticks([0,1],['Reversible','Driven']);E.set_ylim(0,1.25*cost);E.set_xlim(-.62,1.62)
A.set_xlim(-.1,8.1);A.set_ylabel(r'$A(h)$')
f.legend(handles=[Line2D([],[],color=c,marker=m,ls='none',label=l,mfc='none') for c,m,l in [(G,'o','Reversible'),(O,'s','Driven')]]+[Line2D([],[],color=K,label='Common prediction (c–e)')],loc='lower center',ncol=3,fontsize=8.2)
save(f,5)
for name,header,rows in [('lag','omega,h,exact,estimate,se',res),('static','omega,index,corr_exact,corr_est,power_exact,power_est',static),('hist','omega,center,density',hist),('rates','omega,exact,estimate,se',stat)]:
 np.savetxt(name+'.csv',rows,delimiter=',',header=header,comments='')
