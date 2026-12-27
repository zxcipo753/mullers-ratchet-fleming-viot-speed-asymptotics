"""Finite diagnostics for the fixed-load and bounded-input speed formulas.

The discretization uses the projected system B(1), including loss through
the top class. It checks the noise Hessian in Sections 4 and 5. It does
not certify the infinite-dimensional theorem or the stochastic estimates.
Requires NumPy and SciPy, with no local modules or external data.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import math
from fractions import Fraction as Q
from math import exp, expm1, fsum, lgamma, log, log1p
from random import Random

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


def fixed_load_checks():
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


# Section 11. Stationary generator identities and transport diagnostics.
BVALUES = (Q(1, 10**5), Q(1, 5), Q(1, 2), Q(1), Q(2), Q(7, 2), Q(5), Q(9))


def expect(values, weights):
    return sum((u * p for u, p in zip(values, weights)), Q(0))


def operators(a, b, pop):
    """Itô jet with partial derivatives centered under the current population.

    The drift is propagated by the product rule from individual type drifts.
    Covariation uses the type list, with no projected covariance table.
    """
    mean = expect(range(len(pop)), pop)
    drift = [(mean - i) * p + b / a * ((pop[i-1] if i else 0) - p)
             for i, p in enumerate(pop)]
    # One initially empty type is included above the last occupied type.
    assert pop[-1] == 0 and sum(pop) == 1 and sum(drift) == 0

    class Jet:
        __slots__ = ("v", "L", "grad")

        def __init__(self, value, generator=0, gradient=None):
            self.v = Q(value)
            self.L = Q(generator)
            self.grad = ((Q(0),) * len(pop) if gradient is None else tuple(gradient))

        def bracket(self, other):
            return 2 / a * sum((p * u * v for p, u, v in zip(
                pop, self.grad, other.grad) if p), Q(0))

        def __add__(self, other):
            if not isinstance(other, Jet):
                return Jet(self.v + other, self.L, self.grad)
            return Jet(self.v + other.v, self.L + other.L,
                       (x + y for x, y in zip(self.grad, other.grad)))

        __radd__ = __add__

        def __mul__(self, other):
            if not isinstance(other, Jet):
                return Jet(other * self.v, other * self.L, (other * x for x in self.grad))
            return Jet(self.v * other.v,
                       self.L * other.v + other.L * self.v + self.bracket(other),
                       (x * other.v + y * self.v for x, y in zip(self.grad, other.grad)))

        __rmul__ = __mul__

        def __neg__(self):
            return self * (-1)

        def __sub__(self, other):
            return self + (-other)

        def __rsub__(self, other):
            return -self + other

        def compose(self, value, first, second):
            return Jet(value, first * self.L + second * self.bracket(self) / 2,
                       (first * x for x in self.grad))

        def inv(self):
            q = 1 / self.v
            return self.compose(q, -q*q, 2*q**3)

        def centered_log(self):
            q = 1 / self.v
            return self.compose(0, q, -q*q)

        def normalized_exp(self):
            return self.compose(1, 1, 1)

    def linear(f):
        coeff = [Q(f(i)) for i in range(len(pop))]
        v = expect(coeff, pop)
        return Jet(v, expect(coeff, drift), (c - v for c in coeff))

    return linear


def scalar_test(Y, a, b, h, F):
    # Give the jet the exact scalar ODE at this point. Its additive value
    # and first derivative can be varied independently in the identities.
    y = Y.v
    if y:
        second = a * (a * h - b * (h - 1) / y)
    else:
        assert h == 1 and F == 0
        second = a*a / (1 + b)
    return Y.compose(F, a*h, second)


def samples():
    yield (1,)
    yield (0, 1)
    yield (0, 0, 2, 3, 1)
    yield (3, 2, 1)
    yield (6, 5, 0, 1)
    yield (1, 997, 0, 2)
    yield (1, 0, 0, 0, 2, 0, 1)
    yield (511, 0, 1)
    yield (1, 1, 0, 0, 0, 8)
    yield (0, 0, 0, 0, 0, 1)
    rnd = Random(20261227)
    for _ in range(30):
        v = [rnd.randrange(0, 10) for _ in range(rnd.randrange(3, 10))]
        v[-1] += 1
        yield tuple(v)


def check_population(pop, a, b, trial):
    lin = operators(a, b, pop)
    Y, Z = lin(lambda i: i > 0), lin(lambda i: a * (i >= 2))
    U, D = (lin(lambda i: a * max(i - ell, 0)) for ell in (1, 2))
    y, z, u, d = Y.v, Z.v, U.v, D.v
    x, t = 1-y, a*y
    assert x == pop[0] and u == z+d
    assert Y.L == x*(b-t-u)/a
    assert Z.L == b*y + (y-2)*z - d + (u-b)*z/a
    assert Y.bracket(Y) == 2*x*y/a
    assert Y.bracket(Z) == 2*x*z/a
    assert Z.bracket(Z) == 2*z*(1-z/a)
    assert Y.bracket(U) == 2*x*u/a and Y.bracket(D) == 2*x*d/a
    penalty1 = b*y - 2*x*u - U.L
    penalty2 = b*z/a - 3*x*d - D.L
    assert min(penalty1, penalty2) >= 0

    # Synthetic positive data for the scalar ODE jets, not quadrature.
    # They have A >= h+r and A <= Rh for the sign tests below.
    h = 1 + t/(1+b) + t*t/((1+b)*(2+b))
    F = h-1 + (trial % 4)*t*b/(3*(1+b))
    R, eps = 4*(1+b), 1/(8*(1+b))
    f = scalar_test(Y, a, b, h, F)
    Ajet = f + 2+b
    A, kappa = Ajet.v, 2*(Ajet.v-h)-b
    assert h+1+b <= A <= R*h
    assert f.L == x*(b-u*h)

    # Primitive with derivative h(y) * psi(y), psi(y) = 1 + y + y^3.
    psi = 1+y+y**3
    hp = (a*h - b*(h-1)/y) if y else a/(1+b)
    test = Y.compose(0, h*psi, hp*psi+h*(1+3*y*y))
    assert a*test.L == x*(b-u*h)*psi + x*y*h*(1+3*y*y)

    # The upper bounds (46), (52), (53) have explicit nonnegative slacks.
    assert (Ajet*U).L + A*penalty1 == b*y*A - x*kappa*u - x*h*u*u
    assert (Ajet*D).L + A*penalty2 == b*z*A/a - x*(A+kappa)*d - x*h*u*d
    xi = x+R/a
    coef = -xi*(A+kappa)+y*(A-2*h)+(A/a-xi*h)*u-(b+2)*A/a
    assert ((1-Y+R/a)*Ajet*D).L + xi*A*penalty2 == b*xi*z*A/a+x*d*coef
    assert xi*h >= A/a
    if y <= Q(1, 4) or 2*A <= 3*h:
        assert coef <= -h/2
    pjet = (1+eps*a*Y).inv()
    p = pjet.v
    braces = -kappa + eps*p*t*(A-2*h) + eps*p*A*(-b-2+2*eps*p*t)
    bound = b*y*p*A - x*p*(h-eps*p*A)*u*u + x*p*u*braces
    assert (pjet*Ajet*U).L + p*A*penalty1 == bound
    assert 2*eps*p*A <= h and braces <= -eps*h/4

    # Construct the full product by a separate chain of Itô operations.
    # Divide by V at this single state, so all values remain rational.
    wjet = (1-Y)*(1+Y).inv()
    vjet = (b*(1+Y).centered_log() - wjet*Z).normalized_exp()
    w = x/(1+y)
    vy = b/(1+y)+2*z/(1+y)**2
    vz = -w
    vyy = vy*vy - b/(1+y)**2 - 4*z/(1+y)**3
    vyz = vy*vz + 2/(1+y)**2
    vzz = w*w
    assert x*y*vy + (b*y-y*z)*vz + z*vzz - x*z == 0
    main = x*(h-F)*(2*y*vy+2*z*vz-z) - x*h*d - F*d*vz
    rest = (x*(b-u)*vy+(u-b)*z*vz+x*y*vyy+2*x*z*vyz-z*z*vzz)
    assert (f*vjet).L - b*x == main + F*rest/a
    if b == 1 and a == 12 and pop[:3] == (Q(1, 2), Q(1, 3), Q(1, 6)):
        assert (y, z, w, vy) == (Q(1, 2), Q(2), Q(1, 3), Q(22, 9))
        assert 2*y*vy+2*z*vz-z == -Q(8, 9)


def check_thresholds(pop, a, b):
    lin = operators(a, b, pop)
    pair_sum = Q(0)
    for j in range(len(pop)-1):
        Y = lin(lambda i: i > j)
        p, y = 1-Y.v, Y.v
        gap = sum((pop[i]*pop[k]*(k-i-1) for i in range(j+1)
                   for k in range(j+1, len(pop))), Q(0))
        pair_sum += p*y + gap
        h = 1 + a*y / (1+b)
        f = scalar_test(Y, a, b, h, h-1)
        assert f.L == b*pop[j] - b*(p-pop[j])*(h-1) - a*gap*h
        assert f.L <= b*pop[j]
    m = expect(range(len(pop)), pop)
    assert pair_sum == expect([i*i for i in range(len(pop))], pop)-m*m
    return len(pop)-1


def check_resets():
    count = 0
    for amounts in samples():
        start = next(i for i, n in enumerate(amounts) if n)
        p = tuple(Q(n, sum(amounts)) for n in amounts[start:])
        for k in (1, 2, 3, 7, 25):
            old = (Q(0),)*k+p
            for a in (Q(12), Q(157, 2)):
                for ell in (1, 2):
                    def excess(s):
                        return a*expect([max(j-ell, 0) for j in range(len(s))], s)
                    drop = excess(old)-excess(p)
                    assert drop >= 0
                    if ell == 1:
                        assert drop == a*(k-1+(1-p[0]))
                # Direct all-prefix sum with a non-linear convex test.
                def total(s):
                    return sum((1-sum(s[:j+1]))**3 for j in range(len(s)))
                assert total(old)-total(p) == k
                count += 1
    return count


def polynomial_checks():
    """Clear (1+y)^2 from (54)/V, then check its b and z coefficients.

    Each is a polynomial in y of degree at most three, so four distinct
    exact zeros suffice. Also falsify the scalar-only terminal value 1.
    """
    for y in (Q(0), Q(1, 3), Q(2, 3), Q(1)):
        x, g = 1-y, 1+y
        assert x*y*g - y*x*g == 0
        assert 2*x*y + y*x*g + x*x - x*g*g == 0
    residuals = []
    for pop in ((Q(1, 2), Q(1, 2), 0), (Q(1, 2), Q(1, 3), Q(1, 6))):
        y, z = 1-pop[0], 12*sum(pop[2:])
        assert y == Q(1, 2)
        residuals.append(-(1-y)*z)
    assert residuals == [0, -1]


def series_checks():
    # Compare the beta integral coefficients to the ODE recursion rather
    # than using the derivative relation supplied to the finite jets.
    count = 0
    for b in BVALUES:
        previous = Q(1)
        factorial = 1
        for n in range(1, 33):
            factorial *= n
            # Integrate (1-u)^n by expansion.
            binom, integ = 1, Q(0)
            for k in range(n+1):
                integ += (-1)**k*binom*b/(b+k)
                binom = binom*(n-k)//(k+1)
            hn = integ/factorial
            assert (n+b)*hn == previous
            assert previous/n - hn == b*hn/n
            if b == 1:
                assert hn*(n+1)*factorial == 1
            previous = hn
            count += 1
    return count


def scalar_series(a, b):
    # H(a) and P(a) by two positive series in a. This does not use
    # incomplete-gamma functions or the asymptotic endpoint formula.
    terms = [1.0]
    for k in range(1, int(3*a)+101):
        terms.append(terms[-1]*a/(b+k))
    H = fsum(terms)
    assert terms[-1] < 1e-25*H
    return H, fsum(c*a/(k+1) for k, c in enumerate(terms))


def endpoint_checks():
    count = 0
    worst = 0.0
    for beta in BVALUES:
        b = float(beta)
        for a in (64.0, 128.0, 256.0, 512.0):
            H, P = scalar_series(a, b)
            relative_H = abs(expm1(log(H) - (a + lgamma(1+b) - b*log(a))))
            worst = max(worst, relative_H)
            assert relative_H < 2e-12
            if b == 1:
                assert abs(H*a/expm1(a)-1) < 3e-15
            assert 0 < P/H-1 < 2*b/a
            # For the original upper and lower scalar comparisons,
            # f_a(1)/f_{a+b}(1) = (1+b/a)P(a)/P(a+b).
            _, other = scalar_series(a+b, b)
            ratio = (1+b/a)*P/other
            assert abs(log(ratio)+b) < 2*b*(1+b)/a
            if beta.denominator == 1:
                m = int(beta)
                log_rate = log(b) + b*log(a) - a - b*log(2) - lgamma(1+b)
                assert abs(log_rate - (m*log(a/2) - a - lgamma(m))) < 2e-12
            count += 1
    # a=b is an explicit obstruction to extending the same answer
    # over all growing integer sequences.
    assert 1-log(2) < log(2)
    return count, worst


def shoot(b, step_count):
    """Integrate (54)'s Riccati and amplitude ODE backwards in logit(y).

    Start with w=0, log C=0 at the terminal cutoff. Neither the closed
    form of w nor the proposed prefactor enters this integration.
    """
    def rhs(t, w):
        if t >= 0:
            e = exp(-t)
            x, y = e/(1+e), 1/(1+e)
        else:
            e = exp(t)
            x, y = 1/(1+e), e/(1+e)
        return y*w + w*w - x, b*y*w

    T = 32.0
    dt = -2*T/step_count
    w = 0.0
    amplitude_increments = []
    for i in range(step_count):
        t = T+i*dt
        k1, l1 = rhs(t, w)
        k2, l2 = rhs(t+dt/2, w+dt*k1/2)
        k3, l3 = rhs(t+dt/2, w+dt*k2/2)
        k4, l4 = rhs(t+dt, w+dt*k3)
        w += dt*(k1+2*k2+2*k3+k4)/6
        amplitude_increments.append(dt*(l1+2*l2+2*l3+l4)/6)
        if i+1 == step_count//2:
            mid_w, mid_C = w, exp(fsum(amplitude_increments))
    return w, exp(fsum(amplitude_increments)), mid_w, mid_C


def transport_checks():
    worst = 0.0
    print("Backward integration from the loss face")
    print("       b       observed C(0)         2^(-b)    relative error")
    for beta in BVALUES:
        b = float(beta)
        exact = 2**(-b)
        coarse = shoot(b, 1024)
        w, C, v, D = shoot(b, 8192)
        err = abs(C/exact-1)
        worst = max(worst, err)
        assert err < 2e-9 and err <= abs(coarse[1]/exact-1)+1e-13
        assert abs(w-1) < 1e-11
        assert abs(v-1/3) < 1e-9 and abs(D/(0.75**b)-1) < 2e-9
        if b == 1:
            assert exp(-1) < C < 1 and abs(D*exp(-2*v)-0.75*exp(-2/3)) < 1e-9
        print(f"{b:8g}  {C:18.12g}  {exact:14.9g}    {err:.3e}")
    return worst


def layer_checks():
    # Use the scalar part of (45) with a tiny post-loss y, and omitted
    # source term set to zero. This diagnoses the Jacobian in (61) only.
    count = 0
    for beta in BVALUES:
        b = float(beta)
        for s in (0.03125, 0.25, 1.0, 2.0, 4.0):
            target = expm1(s)/s
            for a in (128.0, 256.0, 512.0):
                _, top = scalar_series(a, b)
                H, at = scalar_series(a-s, b)
                normalized = (top-at)/(s*(1-s/a)*H)
                assert abs(normalized/target-1) < 3*(1+b)*s/a
                count += 1
    for a in (100.0, 10000.0, 1e8):
        b = 1/log(a)
        ratio_log = b*log(a) - b*log(2) - lgamma(1+b) + log1p(-exp(-a))
        assert abs(ratio_log-1) < b
    return count


def bounded_input_checks():
    if not __debug__:
        raise RuntimeError("Run without -O so all finite checks are active.")
    polynomial_checks()
    print("PASS cleared transport polynomials and scalar-only counterexample")
    n, thresholds = 0, 0
    for i, amounts in enumerate(samples()):
        pop = tuple(Q(j, sum(amounts)) for j in (*amounts, 0))
        for j, b in enumerate(BVALUES):
            for k, a in enumerate((Q(12), Q(127, 2), Q(512))):
                check_population(pop, a, b, i+j+k)
                thresholds += check_thresholds(pop, a, b)
                n += 1
    print(f"PASS exact Itô and product checks on {n} population/parameter cases")
    print(f"PASS {thresholds} threshold checks, {check_resets()} reset checks, "
          f"{series_checks()} exact Taylor coefficients")
    n_end, err_end = endpoint_checks()
    print(f"PASS {n_end} scalar endpoints, maximum H relative error {err_end:.3e}")
    err = transport_checks()
    print(f"PASS backward integration, maximum relative error {err:.3e}")
    print(f"PASS {layer_checks()} scalar layer diagnostics and 3 moving-input tests")
    print("Finite checks only. The stochastic estimates and limits are analytic.")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all finite checks are active.")
    fixed_load_checks()
    bounded_input_checks()


if __name__ == "__main__":
    main()
