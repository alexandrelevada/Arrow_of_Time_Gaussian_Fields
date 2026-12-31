import numpy as np, csv, matplotlib.pyplot as plt
def read(file):return list(csv.DictReader(open(file+'.csv')))
def col(rows,k):return np.array([float(r[k]) for r in rows])
T=read('training');B=read('bands');A=read('noise');F=read('fits')
g,b,r='#00796f','#31569d','#ba4c16'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlelocation':'left'})
fig,ax=plt.subplots(2,2,figsize=(8.2,5.9),layout='constrained')
for j,(name,color) in enumerate([('Critical',g),('Fixed mass',b)]):
 u=[a for a in T if int(a['fixed'])==j]
 p=ax[0,0]
 for key,marker,ls in [('pooled','o','-'),('free','s','--')]:
  p.errorbar(col(u,'n'),col(u,key)*100,yerr=col(u,'ci_'+key)*100,color=color,ls=ls,marker=marker,capsize=2,ms=4,label=name+(' · 2' if key=='pooled' else ' · 470'))
 p.axhline(float(u[0]['theory'])*100,color=color,ls=':',lw=1)
 p=ax[0,1];u=[a for a in B if int(a['fixed'])==j and int(a['L'])==2048]
 p.bar(np.arange(3)+.18*(2*j-1),col(u,'accuracy')*100,width=.35,label=name,color=color)
for p in ax.flat:p.grid(axis='y',alpha=.2);p.set_axisbelow(True)
p=ax[0,0];p.set(xscale='log',ylim=(47,94),xlabel='Training pairs',ylabel='Test accuracy (%)',title='(a) Learning the direction of time');p.set_xticks([8,32,128,512,2048],labels=[8,32,128,512,2048]);p.legend(fontsize=7,loc='center right',frameon=False)
p=ax[0,1];p.set(ylim=(50,103),ylabel='Bayes accuracy (%)',title='(b) Same budget, different bands');p.set_xticks(range(3),labels=['Low pass','Midband','Top weights']);p.legend(loc='upper left',fontsize=7,framealpha=1)
p=ax[1,0]
for key,label,c in [('0','Clean',g),('3','Fixed variance 3',b),('relative0.01','1% of modal variance',r)]:
 u=[a for a in A if a['variance']==key];p.plot(col(u,'L'),100*col(u,'p941'),'o-',color=c,ms=4,label=label)
p.set(xscale='log',ylabel='Bayes accuracy (%)',xlabel='Side length L',title='(c) Noise in the critical window',ylim=(48,94));p.set_xticks(col(u,'L'),labels=[512,2048,8192,32768]);p.legend(fontsize=8,frameon=False,loc='center right')
p=ax[1,1];p.plot([-.65,1.55],[-.65,1.55],':',c='0.4')
for d,c,m in [(1,b,'o'),(2,r,'s'),(3,g,'^')]:
 u=[a for a in F if int(a['d'])==d and float(a['s'])>=0]
 p.scatter(col(u,'prediction'),col(u,'slope'),edgecolor=c,marker=m,facecolor='none',s=30,label=f'd = {d}')
p.set(title='(d) Scaling of directional evidence',xlabel='Predicted slope',ylabel='Fitted slope');p.legend(fontsize=8,frameon=False)
for ext in ['png','pdf']:fig.savefig('Tests.'+ext,dpi=220)
