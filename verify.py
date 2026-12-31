"""Independent real-space checks of Section III on an 8 by 8 grid."""
import numpy as np
from scipy.linalg import expm
L=8
b=.996
I=np.eye(L)
T=np.roll(I,1,axis=0)
P=np.kron(I,T)
S=(P-P.T)/2
J=I+T+T.T
U=np.eye(L**2)
Q=U-b*(np.kron(J,J)-U)/8
C=np.linalg.inv(Q)
kx,ky=np.meshgrid(*[2*np.pi*np.fft.fftfreq(L)]*2)
s=np.sin(kx)
q=1-b*(np.cos(kx)+np.cos(ky)+2*np.cos(kx)*np.cos(ky))/4
def check(x,y):
    np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-10)
for w in [0,.5,1,2,-1]:
    B=-Q+w*S
    check(B@C+C@B.T+2*U,0)
    check(C@B.T@Q,-Q-w*S)
    check(w*w*np.trace(S@C@S.T),w*w*np.sum(s*s/q))
    for h in [.01,1,8]:
        M=expm(B*h)
        check(np.trace(S.T@M@C)/np.trace(C),
              np.sum(np.exp(-q*h)*s*np.sin(w*h*s)/q)/np.sum(1/q))
        check(C-M@C@M.T,(U-expm(-2*Q*h))@C)
print('All matrix checks passed.')
for w in [-1,0,1,2]:
    B=-Q+w*S
    H=(B@C-C@B.T)/2
    check(np.trace(H@Q@H.T),np.sum(w*w*s*s/q))
    check(H[1,0],w*np.mean(s*s/q))
    for h in [.5,2,6]:
        A=expm(B*h)@C
        joint=np.block([[C,A.T],[A,C]])
        swap=np.block([[C,A],[A.T,C]])
        rate=(np.trace(np.linalg.solve(swap,joint))-len(joint))/(2*h)
        check(rate,2*np.sum(np.sin(w*h*s)**2/np.expm1(2*q*h))/h)
        check(A[:,0].reshape(L,L),np.fft.ifft2(np.exp((-q-1j*w*s)*h)/q).real)
print('Pair KL, maps and current checks passed.')
rng=np.random.default_rng(775)
for h in [.125,1,8,16]:
    A=expm((-Q+.65*S)*h)
    W=C-A@C@A.T
    M=np.linalg.solve(W,A-A.T).T
    check(M,-M.T)
    precision=np.linalg.inv(np.block([[C,C@A.T],[A@C,C]]))
    x,y=rng.normal(size=(2,L**2))
    z=np.r_[x,y]; r=np.r_[y,x]
    check(.5*(r@precision@r-z@precision@z),x@M@y)
    X,Y=[np.fft.fft2(m.reshape(L,L),norm='ortho') for m in (x,y)]
    F=np.exp((-q-.65j*s)*h)
    check(x@M@y,(X*Y.conj()*(F-F.conj())*q/(1-abs(F)**2)).real.sum())
print('Dense Gaussian scores and spectral scores agree.')
