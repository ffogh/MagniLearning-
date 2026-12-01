LOTO LOTO+clip LOTO-S LOTO-S+clip LOTO-E LOTO-E+clip


def train(method,seed,a,b,c,F,ic,exact):
    m=make_mlp(seed); opt=torch.optim.Adam(m.parameters(),lr=LR)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=LR_MIN)
    ex_t=torch.tensor(exact,dtype=torch.float32); ref=None; lbc=1.0
    clip_on=method.endswith("+clip")
    mse_c=np.full(n_logs,np.nan); l2_c=np.full(n_logs,np.nan)
    for ep in range(EPOCHS):
        opt.zero_grad()
        xt=xt_col.detach().requires_grad_(True); u=m(xt)
        gr=torch.autograd.grad(u.sum(),xt,create_graph=True)[0]; ux=gr[:,0:1]; ut=gr[:,1:2]
        uxx=torch.autograd.grad(ux.sum(),xt,create_graph=True)[0][:,0:1]
        res=((ut+a*uxx+b*ux+c*u-F.unsqueeze(1))**2).squeeze()
        Lic=(m(xt_ic).squeeze()-ic).pow(2).mean()
        Lbc=[bc_block(m,k) for k in range(K)]
        LK=sum(Lbc)/K+IC_WEIGHT*Lic                                       # knowledge term (BC + IC)
        if method=="PINN":
            loss=res.mean()+LK
        elif method=="LOTO-B":                                           # BC and IC inside the pool
            l=torch.stack([res[block_ids==k].mean() for k in range(K)]+Lbc+[Lic]); ld=l.detach()
            if ref is None: ref=ld.clamp_min(1e-6)
            lh=ld/ref; Lbar=lh.mean(); g=(Lbar-(lh.sum()-lh)/(n_c-1))/(torch.abs(Lbar)+EPS)
            w=M_mass*torch.softmax(BETA*(n_c-1)*g+torch.log(pi_prior),0); loss=(w*l).sum()
        else:
            rk=[res[block_ids==k].mean() for k in range(K)]
            if method=="LOTO-B+clip":                                    # LOTO-B rule on PDE blocks only
                l=torch.stack(rk); ld=l.detach()
                if ref is None: ref=ld.clamp_min(1e-6)
                lh=ld/ref; Lbar=lh.mean(); g=(Lbar-(lh.sum()-lh)/(K-1))/(torch.abs(Lbar)+EPS)
                w=torch.softmax(BETA*(K-1)*g+torch.log(w_blk),0)         # total weight 1 = PINN
                Lp=(w*l).sum()
            elif method.startswith("OldLOTO-L2RE"):                      # ORACLE: solution error per block
                with torch.no_grad():
                    err2=(m(xt_test).squeeze()-ex_t)**2; ref2=ex_t**2
                    S=torch.stack([err2[test_block==k].sum() for k in range(K)])
                    Sr=torch.stack([ref2[test_block==k].sum() for k in range(K)])
                    Eall=torch.sqrt(S.sum()/Sr.sum()); Ewo=torch.sqrt((S.sum()-S)/(Sr.sum()-Sr))
                    g=(Eall-Ewo)/(torch.abs(Eall)+EPS)
                w=torch.softmax(BETA*g,0); Lp=sum(w[k]*rk[k] for k in range(K))
            else:                                                        # OldLOTO: history-based
                rd=torch.stack([q.detach() for q in rk]); alpha=torch.zeros(K)
                for k in range(1,K):
                    alpha[k]=(rd[k]-rd[:k].mean())/(torch.abs(rd[k])+EPS)
                bt=torch.exp(BETA*alpha); Lp=sum(bt[k]*rk[k] for k in range(K))/K
            if clip_on and (ep+1)%LAMK_EVERY==0 and ep>0:                # adaptive lambda_K clip [1,10]
                pv=Lp.detach().item(); bv=LK.detach().item()
                lbc=0.9*lbc+0.1*(max(1.,min(10.,pv/(bv+EPS))) if bv>EPS else 1.)
            loss=Lp+lbc*LK
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),CLIP); opt.step(); sch.step()
        if (ep+1)%LOG_FREQ==0:
            i=(ep+1)//LOG_FREQ-1; mse_c[i],l2_c[i],_=metrics(m,exact)
    mse,l2,up=metrics(m,exact)
    return l2,mse,l2_c,mse_c,up

COLORS={"PINN":"magenta","LOTO-B":"limegreen","LOTO-B+clip":"darkgreen","OldLOTO":"orange",
        "OldLOTO+clip":"red","OldLOTO-L2RE":"deepskyblue","OldLOTO-L2RE+clip":"navy"}
