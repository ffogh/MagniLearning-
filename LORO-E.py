
def train(method,seed,rfn,ue):
    m=make_mlp(seed); opt=torch.optim.Adam(m.parameters(),lr=LR)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=LR_MIN)
    ue_t=torch.tensor(ue,dtype=torch.float32); lbc=1.0
    ref2=ue_t**2
    Sr=torch.stack([ref2[test_reg==k].sum() for k in range(R)])         # reference norm per region
    mse_c=np.full(n_logs,np.nan); l2_c=np.full(n_logs,np.nan)
    for ep in range(EPOCHS):
        opt.zero_grad(); res=rfn(m)
        Lb=m(x0)[0,0]**2+m(x1)[0,0]**2                                  # BC loss (u(0)=u(1)=0)
        if method=="PINN":
            loss=res.mean()+Lb
        elif method=="MagniLearning":
            Lr=[res[reg_ids==k].mean() for k in range(R)]               # regional PDE losses
            with torch.no_grad():                                       # leave-one-region-out on L2RE
                err2=(m(x_test).squeeze()-ue_t)**2
                S=torch.stack([err2[test_reg==k].sum() for k in range(R)])
                Eall=torch.sqrt(S.sum()/Sr.sum())                       # L2RE on the whole domain
                Ewo=torch.sqrt((S.sum()-S)/(Sr.sum()-Sr))               # L2RE without region k
                g=(Eall-Ewo)/(torch.abs(Eall)+EPS)
                a=torch.softmax(BETA*g,0)                               # regional weights Gamma_k
            Lp=sum(a[k]*Lr[k] for k in range(R))
            if (ep+1)%LAMK_EVERY==0 and ep>0:                           # adaptive lambda_K clip [1,10]
                pv=Lp.detach().item(); bv=Lb.detach().item()
                lbc=0.9*lbc+0.1*(max(1.,min(10.,pv/(bv+EPS))) if bv>EPS else 1.)
            loss=Lp+lbc*Lb
        else:
            raise ValueError(f"unknown method {method}")
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),CLIP); opt.step(); sch.step()
        if (ep+1)%LOG_FREQ==0:
            i=(ep+1)//LOG_FREQ-1; mse_c[i],l2_c[i],_=metrics(m,ue)
    mse,l2,up=metrics(m,ue)
    return l2,mse,l2_c,mse_c,up
