import numpy as np, csv
from scales import acc
d=np.load('mode_data.npz')
q=d['q'];r=d['r2'];h=3.;n=8192
assert np.allclose(d['local_rate'].sum(),d['uniform_rate'].sum())
assert np.isclose(q[0,0],.004)
rng=np.random.default_rng(9327)
with open('checkbands.csv','w') as f:
 z=csv.writer(f);z.writerow(['drive','count','expected_accuracy','simulated_accuracy','accuracy_se','expected_kl','mean_log_odds','log_odds_se'])
 for drive in ['local','uniform']:
  nu=d[drive+'_nu']
  neg=(-np.arange(len(q)))%len(q)
  assert np.allclose(nu,-nu[np.ix_(neg,neg)])
  assert np.max(abs(np.fft.ifft2(-1j*nu).imag))<1e-12
  # cosine and sine coordinates, one positive frequency per real plane
  m=nu>0
  a=np.exp(-q[m]*h)
  c=np.cos(nu[m]*h);s=np.sin(nu[m]*h)
  sd=np.sqrt((1-a**2)/q[m])
  scores=[]
  for i in range(0,n,128):
   x,y,e,g=rng.normal(size=(4,128,m.sum()))
   x/=np.sqrt(q[m]); y/=np.sqrt(q[m])
   p=a*(c*x-s*y)+sd*e; t=a*(s*x+c*y)+sd*g
   lr=.5*(((p-a*(c*x+s*y))/sd)**2+((t-a*(-s*x+c*y))/sd)**2-e**2-g**2)
   scores.append(np.stack([lr[:,r[m]<=j].sum(1) for j in [16,2048]],1))
  for j,score in zip([16,2048],np.vstack(scores).T):
   obs=d[drive+'_obs'][r<=j]
   p=acc(2*h*obs);kl=obs.sum()*h;ps=(score>0).mean()
   se=np.sqrt(p*(1-p)/n);ks=score.std(ddof=1)/np.sqrt(n)
   assert abs(ps-p)<5*se and abs(score.mean()-kl)<5*ks
   row=[drive,len(obs),p,ps,se,kl,score.mean(),ks]
   print(*row);z.writerow(row)
