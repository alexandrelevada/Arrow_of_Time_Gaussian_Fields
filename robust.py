from study import *
def check():
 L=8192;x,y=disk(296);q,_=field(L,16/L**2,x,y)
 W=np.array([np.sin(2*pi*x/L),np.sin(2*pi*y/L)]).T
 rows=[]
 for j,c in enumerate([[1,0],[.6,-.8],[0,0]]):
  theta=.09*W@c
  theory=acc(np.repeat(weight(q,theta),2))
  for rep in range(20):
   rng=np.random.default_rng([778,j,rep])
   D=rng.choice([-1,1],6144)
   X,Y,G,H=rng.normal(size=(4,len(D),len(q)))
   B=np.exp(-3*q)*np.sin(theta)*D[:,None]
   C=np.exp(-3*q)*np.cos(theta);S=np.sqrt(-np.expm1(-6*q))
   A=(X*(B*X+C*Y+S*H)-Y*(C*X-B*Y+S*G))/q
   def fit(F,n,c):
    scale=F[:n].std(0)
    est=LogisticRegression(fit_intercept=False,C=c,tol=1e-7,max_iter=2000).fit(F[:n]/scale,D[:n])
    assert max(est.n_iter_)<2000
    return est.score(F[2048:]/scale,D[2048:])
   for n in [32,2048]:
    rows.append([j,n,rep,theory,fit(A@W,n,1),*[fit(A,n,c) for c in [.0001,.001,.01,1]]])
 save('sensitivity','drive n rep theory pooled C0001 C001 C01 C1',rows)
if __name__=='__main__':check()
