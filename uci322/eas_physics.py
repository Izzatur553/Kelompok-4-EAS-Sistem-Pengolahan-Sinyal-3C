
import numpy as np
import torch
from torch import nn
def chamber_response(c,td=0,tau=12.,Ts=1.):
    c=np.asarray(c,dtype=np.float64)
    a=np.exp(-Ts/tau); x=np.empty_like(c);x[0]=c[0]
    for n in range(1,len(c)): x[n]=a*x[n-1]+(1-a)*c[max(0,n-int(td))]
    return x
class MOXArray(nn.Module):
    def __init__(self,y0,symmetric=False):
        super().__init__()
        self.g0=nn.Parameter(torch.tensor(y0,dtype=torch.float32))
        n=len(y0)
        self.logk=nn.Parameter(torch.full((2,n),-0.3))
        self.logbeta=nn.Parameter(torch.full((n,),-0.3))
        self.logtau_up=nn.Parameter(torch.full((n,),3.0))
        self.logtau_down=nn.Parameter(torch.full((n,),3.0))
        self.symmetric=symmetric
    def parameters_physics(self):
        return self.logk.exp(),self.logbeta.exp(),2+self.logtau_up.exp(),2+(self.logtau_up if self.symmetric else self.logtau_down).exp()
    def equilibrium(self,c):
        k,b,_,_=self.parameters_physics()
        return self.g0+b*torch.log1p(c@k)
    def simulate(self,c,y0):
        _,_,up,down=self.parameters_physics()
        eq=self.equilibrium(c)
        y=y0;out=[y]
        for q in eq.unbind(1)[:-1]:
            tau=torch.where(q>=y,up,down)
            y=y+(q-y)/tau;out.append(y)
        return torch.stack(out,dim=1)
    def residual(self,c,y,dy):
        _,_,up,down=self.parameters_physics()
        eq=self.equilibrium(c)
        return dy-(eq-y)/torch.where(eq>=y,up,down)
