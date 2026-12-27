"""One-thread finite diagnostics for the all-load ratchet argument.

The discretization uses the projected system B(1), including loss through
the top class. It checks the noise Hessian in Sections 4 and 5. It does
not certify the infinite-dimensional theorem or the stochastic estimates.
Requires NumPy and SciPy, with no local modules or external data.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import math
import numpy as np
from scipy.linalg.lapack import dgbsv
from scipy.linalg import eigh
from scipy.special import expit

class Model:
    """Population relative to projected equilibrium, with one dependent class.

    The covector uses that same class as gauge. Its index is a Poisson
    mode, so class zero stays well-resolved even for large theta.
    """
    def __init__(self, a, d=None):
        self.a=a
        self.d=d=d or math.ceil(a+8*math.sqrt(a)+7)
        self.i=i=np.arange(d+1,dtype=float)
        w=np.cumprod(a/i[1:])
        w=np.r_[1,w];self.w=w/w.sum()
        self.j=j=int(a);self.k=k=np.delete(np.arange(d+1),j)
        self.R=R=np.eye(d+1)[:,k]
        self.D=D=R.copy(); D[j]=-w[k]/w[j]
        self.C=C=i.copy();C[-1]+=a
        self.G=G=-np.diag(i)+np.diag(i[1:],-1)
        self.H=H=-np.diag(i)+np.diag(np.full(d,a),1)
        self.T=T=R.T.copy(); T[:,j]=-1
        self.xr=(i/a)*(w.sum()/(w.sum()-w[-1]))
    def unpack(self,y):
        b,v=np.split(y,2,axis=-1)
        f=1+(b-1)@self.D.T
        x=f*self.w
        p=v@self.R.T
        u=p-(p*x).sum(-1,keepdims=True)
        c=x@self.C-self.a
        return f,x,p,u,c
    def rhs(self,y):
        f,x,p,u,c=self.unpack(y)
        l=u+c[:,None]
        a1=f@self.G.T+f*l
        a2=-u@self.H.T-u*(l-.5*u)
        F=np.concatenate([a1[:,self.k],a2@self.T.T],axis=1)
        # d u/d b=-p^T diag(w)D ; d u/dv=R-1 x_k^T
        dx=self.w[:,None]*self.D
        du=-p@dx
        dv=self.R[None]-x[:,None,self.k]
        dc=self.C@dx
        J=np.empty((len(y),2*self.d,2*self.d))
        d=self.d
        J[:,:d,:d]=self.G[self.k]@self.D+l[:,self.k,None]*np.eye(d)+f[:,self.k,None]*(du[:,None]+dc)
        J[:,:d,d:]=f[:,self.k,None]*dv[:,self.k]
        J[:,d:,:d]=-self.T@((self.H.sum(1)[None,:]+l)[:,:,None]*du[:,None]+u[:,:,None]*dc)
        J[:,d:,d:]=-self.T@(self.H@dv+l[:,:,None]*dv)
        return F,J
    def init(self,t):
        z=expit(t)
        f=(1-z[:,None])+z[:,None]*self.xr
        u=np.zeros_like(f)
        u[:,0]=-2*z
        u[:,1]=2*z*(1-z)/self.a/f[:,1]
        return np.c_[f[:,self.k],u@self.T.T]
    def step(self, y, h):
        """Fourth-order Lobatto residual. Fix phase in place of one equation."""
        d = self.d
        n = len(y)-1
        eye = np.eye(2*d)
        w = 3*d-1
        rhs = np.empty(y.size)
        rhs[:d] = y[0,:d]-1
        rhs[-d:] = y[-1,d:]-((-2*(self.i == 0)) @ self.T.T)
        ab = np.zeros((3*w+1,y.size), order='F')
        ab[2*w,:d] = 1
        ab[2*w,-d:] = 1
        rr = np.arange(2*d)[:,None]
        cc = np.arange(2*d)[None,:]
        for lo in range(0,n,16):
            hi = min(n,lo+16)
            u = y[lo:hi+1]
            F,J = self.rhs(u)
            m = (u[1:]+u[:-1])/2 + (h/8)*(F[:-1]-F[1:])
            f,j = self.rhs(m)
            r = u[1:]-u[:-1]-(h/6)*(F[:-1]+F[1:]+4*f)
            left = -eye-(h/6)*(J[:-1]+j@(2*eye+(h/2)*J[:-1]))
            right = eye-(h/6)*(J[1:]+j@(2*eye-(h/2)*J[1:]))
            if lo <= n//2 < hi:
                k = n//2-lo
                defect = r[k,d]
                r[k,d] = .5+self.D[0]@(u[k,:d]-1)
                left[k,d] = 0
                left[k,d,:d] = self.D[0]
                right[k,d] = 0
            rhs[d+lo*2*d:d+hi*2*d] = r.ravel()
            col = (2*d*np.arange(lo,hi))[:,None,None]+cc
            ab[2*w+d+rr-cc,col] = left
            ab[2*w-d+rr-cc,col+2*d] = right
        residual = np.max(np.abs(rhs))
        if residual < 8.e-12:
            return None, defect, residual
        _,_,step,info = dgbsv(w,w,ab,rhs[:,None],overwrite_ab=True,overwrite_b=True)
        assert info == 0
        return step.reshape(y.shape),defect,residual

    def solve(self,t,guess=None):
        y = self.init(t) if guess is None else guess
        for it in range(30):
            step,defect,res = self.step(y,t[1]-t[0])
            if step is None:
                return y,abs(defect),res
            y = y-step*min(1,1.2/max(1e-12,np.max(abs(step[:,self.d:]))))
        raise AssertionError((self.a,res))


def spectral_test(theta,h,half=18,extra=0):
    model = Model(theta)
    if extra:
        model = Model(theta,model.d+extra)
    n = 2*round(half/h)
    t = np.linspace(-half,half,n+1)
    y,defect,res = model.solve(t)
    f,x,_,u,c = model.unpack(y)
    assert np.min(x) > 0 and np.max(abs(x.sum(1)-1)) < 1.e-12
    e = .5*np.sum(x*u*u,axis=1)
    action = h*(np.sum(e)-.5*(e[0]+e[-1]))
    ham = np.sum((x@model.H)*u,axis=1)+e
    h_err = np.max(abs(ham))/action
    f,x,_,u,c = model.unpack(.5*(y[1:]+y[:-1]))
    dim = x.shape[1]
    eye = np.eye(dim)
    # Reciprocal scaling leaves the swap form invariant. Assemble C = T T*
    # by forward state covariance and past-output cross covariances.
    scale = np.sqrt(model.w[0])
    C = np.zeros((2*n,2*n))
    cross = np.zeros((dim,2*n))
    variance = np.zeros((dim,dim))
    trans = np.zeros(2*n)
    for j in range(n):
        k = 2*j
        X = x[j]
        U = u[j]
        sq = np.sqrt(X)
        B = np.diag(sq)-np.outer(X,sq)
        # Extra term in the mass direction vanishes on tangent vectors.
        L = model.H.T+np.diag(U+c[j])+np.outer(X,model.C-U-(1+theta+c[j]))
        R = np.stack([U/scale,(model.C-U/2)*scale])
        inv = np.linalg.inv(eye-h*L/2)
        A = 2*inv-eye
        D = h*inv@B
        O = R@inv
        M = .5*R@D
        past = O@cross[:,:k]
        C[k:k+2,:k] = past
        C[:k,k:k+2] = past.T
        C[k:k+2,k:k+2] = O@variance@O.T+M@M.T
        cross[:,:k] = A@cross[:,:k]
        cross[:,k:k+2] = A@variance@O.T+D@M.T
        variance = A@variance@A.T+D@D.T
        trans[k:k+2] = R@(X@model.H+X*(c[j]+U))
    swap = np.arange(2*n)^1
    trans_err = np.linalg.norm(trans-C@trans[swap])/np.linalg.norm(trans)
    eigen,vec = eigh(C)
    assert eigen[0] >= -1.e-11*eigen[-1]
    gram = vec*np.sqrt(np.maximum(eigen,0))
    vals = eigh(np.eye(2*n)-gram.T@gram[swap],eigvals_only=True,subset_by_index=[0,2])
    neg = max(0.,-C.min()/np.max(C))
    print(f"{theta:6g} {model.d:3} {h:.3f} {action:.7e} {defect:.1e} {h_err:.1e} "
          f"{trans_err:.2e} {vals[0]:+.4e} {vals[1]:.7f} {vals[2]:.7f} {neg:.1e}",flush=True)
    assert np.isfinite(vals).all() and res < 1.e-10 and action > 0
    assert abs(vals[0]) < .012 and vals[1] > .25
    assert trans_err < .005 and h_err < 1.e-6 and defect < 1.e-7 and neg < 1.e-9
    return action,vals,trans_err



def rational_tests():
    """Finite algebra only. No ODE orbit or probabilistic hypothesis is presumed."""
    from fractions import Fraction as Q
    from random import Random
    rng = Random(603)
    def dot(x,y):
        return sum(a*b for a,b in zip(x,y))
    for case in range(120):
        d = 3+case%7
        j = range(d+1)
        theta = Q(rng.randint(1,30),rng.randint(1,20))
        a = [rng.randint(1,19) for _ in j]
        x = [Q(i,sum(a)) for i in a]
        m = dot(x,j)
        u = [Q(1,1+i) for i in j]
        u[0] = -dot(x[1:],u[1:])/x[0]
        q = -u[0]
        e = dot(x,[v*v for v in u])/2
        assert dot(x,u) == 0
        assert 2*e == sum(x[i]*u[i]*(q+u[i]) for i in range(1,d+1))
        # Work at one instant, with x and u extended by zero above d.
        up = u[1:]+[Q(0)]
        ham = e+dot(x,[theta*up[i]-i*u[i] for i in j])
        c = m-theta
        xdot = [theta*prev+(c-i+u[i])*x[i]
                for i,prev in enumerate([0]+x[:-1])]
        udot = [(i-c)*u[i]-theta*up[i]-u[i]**2/2-e for i in j]
        assert sum(xdot)+theta*x[-1] == 0
        assert dot(u,xdot)+dot(x,udot) == 0
        contrast = q+u[1]
        assert udot[1]-udot[0] == (contrast/2-c)*contrast + (
            1-contrast+theta*(1-u[2]/u[1]))*u[1]
        r = theta*x[0]/x[1]
        h = [z/u[1] for z in u]+[Q(0)]
        n = [x[i]/(x[1]*theta**(i-1)) for i in j]
        F = theta*sum(theta**(i-1)*n[i]*h[i+1] for i in range(1,d+1))
        F -= sum(theta**(i-1)*n[i]*h[i]*(i-(q+u[i])/2) for i in range(2,d+1))
        assert ham/(x[1]*u[1]) == r+F-1+contrast/2
        assert xdot[0]/x[0]-xdot[1]/x[1] == 1-r-contrast
        for i in range(2,d+1):
            assert xdot[i]/x[i]-xdot[1]/x[1] == n[i-1]/n[i]-(i-1+r+u[1]-u[i])
            assert (udot[i]-h[i]*udot[1])/u[1] == (
                (i-1)*h[i]+u[1]*h[i]*(1-h[i])/2+theta*(h[i]*h[2]-h[i+1])
                -(1-h[i])*e/u[1])
        # Tilted drift of total non-minimal mass and of excess load.
        y0 = 1-x[0]
        excess = sum((i-1)*x[i] for i in range(2,d+1))
        tilted = [theta*prev+(m-i-theta+2*(int(i>0)-y0))*xi
                  for i,(xi,prev) in enumerate(zip(x+[Q(0)],[Q(0)]+x))]
        assert sum(tilted)==0
        assert sum(tilted[1:]) == (1-y0)*(y0+theta-excess)
        ds = sum((i-1)*tilted[i] for i in range(2,d+2))
        fact2 = sum((i-1)*(i-2)*x[i] for i in range(2,d+1))
        assert ds == theta*y0+(excess-y0)*excess-fact2
        assert ds <= theta*y0
        gap = Q(0)
        for i in j:
            low = sum(x[:i+1])
            high = 1-low
            correction = sum((k-l-1)*x[l]*x[k] for l in range(i+1)
                             for k in range(i+1,d+1))
            drift = sum((m-l)*x[l] for l in range(i+1))
            assert drift==low*high+correction
            gap += drift
        assert gap==sum(xi*(i-m)**2 for i,xi in enumerate(x))
        # Mixed Hessian in the original simplex, held covector.
        w = [Q(rng.randint(-8,8),13) for _ in j]
        w[0] = -sum(w[1:])
        def held(z):
            return (dot(z,[theta*up[i]-i*u[i]+u[i]**2/2 for i in j])
                    +(dot(z,j)-theta)*dot(z,u)-dot(z,u)**2/2)
        a1 = held([xi+wi for xi,wi in zip(x,w)])
        a2 = held([xi-wi for xi,wi in zip(x,w)])
        assert a1+a2-2*held(x) == 2*dot(w,u)*(dot(w,j)-dot(w,u)/2)
        # Chart covariance, cotangent transformation and Itô correction.
        mass = x[0]+x[1]
        R = [xi/mass for xi in x]
        test = [mass*(u[0]-u[1])]+[mass*v for v in u[2:]]
        labels = [0]+list(range(2,d+1))
        rows = [[(int(k==i)-R[i]*int(k<2))/mass for k in j] for i in labels]
        assert all(dot(test,[row[k] for row in rows]) == u[k] for k in j)
        for i,row in zip(labels,rows):
            assert dot(x,row)==0
            corr = (x[i]*mass*(1-mass)/mass**3
                    -x[i]*(int(i<2)-mass)/mass**2)
            assert corr == (0 if i==0 else R[i]/mass)
            for k,col in zip(labels,rows):
                got = sum(xi*ai*bi for xi,ai,bi in zip(x,row,col))
                expected = (R[0]*R[1] if i==k==0 else 0 if i*k==0
                            else R[i]*(int(i==k)+R[k]))/mass
                assert got==expected
    # Algebra of the Poisson sum used at a putative first-edge contact.
    count = 0
    for i in range(1,24):
        for j in range(1,21):
            v = Q(i,24)
            theta = Q(j,7)
            H = theta*v
            b = 1-v
            k = theta*b
            b0 = theta*v**2
            ell = 1-theta+b0
            if ell <= 0:
                continue
            coeff = Q(1)
            poly = coeff
            for z in range(1,19):
                coeff *= H/z
                poly += coeff
            C = (poly-1)/H
            assert 1+b0*C-ell*poly == k*poly+(H-b0)*(poly-C)
            assert ell*(2*b/(1-k))*H/2 <= k
            assert (1+b)/(1-k*b)-1 <= 2*b/(1-k)
            count += 1
    print("Rational identities: 120 score/ratio/Hessian/chart/drift cases,",count,
          "first-edge coefficient cases.")


def scalar_calibration():
    """Two-class law only. Nyström approximation to the scalar reduced determinant."""
    from scipy.integrate import cumulative_simpson
    largest_error = 0.
    for theta in (.05,.3,1.,8.):
        h = .05
        t = np.arange(-400,401)*h
        y = expit(-t)/(1+theta)
        a = y*(1-y)
        b = y*expit(t)
        p = -2*b/a
        K = -2*(1+theta)*p-p**2
        ell = a*a/b
        integral = cumulative_simpson(a/ell**2,dx=h,initial=0)
        z = np.sqrt(K)*ell
        gram = h*np.outer(z,z)*np.minimum.outer(integral,integral)
        v = eigh(np.eye(len(t))-gram,eigvals_only=True)
        sq = h*np.sum(a*(2*theta*b/(1-y)**2)**2)
        got = math.sqrt(sq/(2*math.pi)*math.exp(-np.log(v[1:]).sum()))
        expected = math.sqrt(theta/math.pi)/(1+theta)
        largest_error = max(largest_error,abs(got/expected-1))
        assert abs(v[0])<.002 and v[1]>.1
    assert largest_error < .001
    print(f"Two-class prefactor: four checks, max relative error {largest_error:.3g}.")



def moving_boundary_tests():
    """Check the two integrated forms of the absorbing-end scalar solution."""
    from scipy.integrate import quad
    for a in (2.,8.,20.,100.):
        def g(z):
            return -math.expm1(-a*z)
        def kernel(z):
            return g(z)*g(1-z)/(z*(1-z))
        C = a*quad(kernel,0.,1.,epsabs=1.e-10)[0]/g(1.)
        def fprime(y):
            return (C*math.exp(-a*y) - a*quad(
                lambda s: math.exp(-a*(y-s))*g(s)/(s*(1-s)),
                0.,y,epsabs=1.e-10)[0])
        residual = quad(fprime,0.,1.,epsabs=1.e-8,limit=150)[0]
        assert abs(residual)<2.e-7
        for z in (.01,.15,.5,.8,.99):
            step = 1.e-6
            fpp = (fprime(z+step)-fprime(z-step))/(2*step)
            assert abs(z*(1-z)*(fprime(z)+fpp/a)+g(z))<1.e-6
    print("Moving-load scalar boundary values and generators: four scales.")


def main():
    rational_tests()
    moving_boundary_tests()
    scalar_calibration()
    print(" theta   d    dt  action         drop   H/V   trans       eig1        eig2      eig3    neg/C")
    loads = (.01,.03,.1,.2,.3,.5,.8,1.,1.5,2.,3.,4.,6.,8.,10.,12.,15.,18.,20.)
    for theta in loads:
        a,u,t = spectral_test(theta,.15)
        if theta in (.01,.1,1.,2.,3.,6.,10.,20.):
            b,v,s = spectral_test(theta,.075,extra=3)
            assert abs(a/b-1)<.0002 and np.max(abs(v-u))<.008
            assert s < t*1.1+.0001
    print("PASS. These finite diagnostics do not certify the continuum limits.")


if __name__ == "__main__":
    main()
