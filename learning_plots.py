from classify import *
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch
K,T,O,P='#132f4a','#00746d','#ba4615','#704398'
plt.rcParams.update({'pdf.fonttype':42,'font.size':8.6,'axes.spines.right':False,'axes.spines.top':False,'text.color':K,'axes.labelcolor':K,'axes.titlecolor':K,'axes.titleweight':'bold','axes.titlesize':9.5})
def save(f,n):
 for ext in ['pdf','png']:f.savefig('Figure%d.%s'%(n,ext),dpi=340,bbox_inches='tight',pad_inches=.05)
f=plt.figure(figsize=(7.1,3.25))
cm=LinearSegmentedColormap.from_list('pix',['#0f2852','#246e95','#e7f1ee','#efaa54','#8f271c'])
rng=np.random.default_rng(125)
def noise():return np.fft.fft2(rng.normal(size=q.shape),norm='ortho')
A=np.exp((-q-.65j*s)*8);W=(1-abs(A)**2)/q
X=noise()/np.sqrt(q);Y=A*X+np.sqrt(W)*noise()
x,y=[np.fft.ifft2(m,norm='ortho').real for m in [X,Y]]
r=np.fft.ifft2(X.conj()*Y).real[0];a=(r[1:8]-r[-1:-8:-1])/2
score=((X*Y.conj())*(A-A.conj())/W).real.sum()
bayes=score
rng=np.random.default_rng([7721,lags.index(8),0])
chunks=[example(8,.65,rng,512) for _ in range(4)]
train=np.vstack([j[0][5] for j in chunks]);labels=np.concatenate([j[1] for j in chunks])
sc=StandardScaler(with_mean=False).fit(train)
model=LogisticRegression(C=1,max_iter=2000,fit_intercept=False).fit(sc.transform(train),labels)
score=model.decision_function(sc.transform(a[None,:]))[0]
print(bayes)
print(score,x.mean(),max(abs(a)))
for cx,title in zip([.117,.331,.615,.898],['First frame','Second frame','Directional features','Learned score']):
 f.text(cx,.972,title,ha='center',weight='bold',fontsize=9.5)
def arrow(x,y,z):
 f.add_artist(FancyArrowPatch((x,y),(z,y),transform=f.transFigure,arrowstyle='-|>',mutation_scale=10,color=K))
for i,(sign,col) in enumerate([(1,T),(-1,O)]):
 yy=.565-i*.48
 for j,m in enumerate(([x,y],[y,x])[i]):
  ax=f.add_axes([.035+j*.214,yy,.164,.36])
  ax.imshow(m,vmin=-4,vmax=4,cmap=cm,interpolation='nearest');ax.axis('off')
 for u,v in [(.20,.246),(.414,.459),(.767,.816)]:arrow(u,yy+.18,v)
 ax=f.add_axes([.49,yy+.045,.25,.27])
 ax.axhline(0,color=K,lw=.6)
 ax.bar(range(1,8),a*sign,color=col)
 ax.set(ylim=(-1.15*max(abs(a)),1.15*max(abs(a))),xticks=range(1,8))
 ax.tick_params(labelsize=7,length=2)
 if i:ax.set_xlabel('Offset (sites)')
 f.text(.898,yy+.21,f'{sign*score:+.2f}',fontsize=15,color=col,ha='center',weight='bold')
 f.text(.898,yy+.1,['Forward','Backward'][int(sign*score<0)],color=col,ha='center')
save(f,8)
data=np.genfromtxt('accuracy.csv',names=True,delimiter=',')[:-2]
f,(ax,bx)=plt.subplots(2,1,figsize=(7.1,4.6),height_ratios=[2.25,1],sharex=True)
f.subplots_adjust(hspace=.42)
grid=np.geomspace(lags[0],32,320)
ax.plot(grid,[100*exact(h,.65)[0] for h in grid],color=K,label='Bayes optimum',lw=1.65)
for name,label,color,marker in [('cross','Seven offsets',T,'o'),('pooled_area','Pooled area',O,'s'),('one_area','One local area',P,'^')]:
 ax.plot(lags,100*data[name],marker=marker,ms=4,color=color,label=label,lw=1,mfc='white')
for name,label,color,marker in [('pixels','Pixels',T,'o'),('histogram','Histogram',O,'s'),('spatial','Spatial correlations',P,'^')]:
 bx.plot(lags,100*data[name],marker=marker,ms=4,color=color,label=label,lw=.8,mfc='white')
for a,title in [(ax,'(a)  Two frames'),(bx,'(b)  First frame only')]:
 a.set_xscale('log',base=2);a.set_xlim(.007,35)
 a.set_ylabel('Accuracy (%)')
 a.axhline(50,ls='--',color='gray',lw=.8)
 a.set_title(title,loc='left',pad=9)
 a.legend(ncol=4,frameon=False,fontsize=7.6,bbox_to_anchor=(1.025,1.005),loc='lower right',columnspacing=.95,handletextpad=.35,handlelength=1.5)
 a.grid(axis='y',alpha=.25)
ax.set(ylim=(44,103),yticks=[50,60,70,80,90,100])
bx.set(ylim=(46,54),yticks=[47,50,53],xlabel='Time between frames, $h$')
bx.set_xticks([1/128,1/32,1/8,1/2,1,2,4,8,16,32],['1/128','1/32','1/8','1/2','1','2','4','8','16','32'])
save(f,9)
