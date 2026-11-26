def train(method,seed,a,b,c,F,ic,exact):
    m=make_mlp(seed); opt=torch.optim.Adam(m.parameters(),lr=LR)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=LR_MIN); ref=None
    for ep in range(EPOCHS):
        opt.zero_grad()
        xt=xt_col.detach().requires_grad_(True); u=m(xt)
        gr=torch.autograd.grad(u.sum(),xt,create_graph=True)[0]; ux=gr[:,0:1]; ut=gr[:,1:2]
        uxx=torch.autograd.grad(ux.sum(),xt,create_graph=True)[0][:,0:1]
        res=((ut+a*uxx+b*ux+c*u-F.unsqueeze(1))**2).squeeze()
        Lic=(m(xt_ic).squeeze()-ic).pow(2).mean()
        Lbc=[bc_block(m,k) for k in range(K)]
        if method=="PINN":
            loss=res.mean()+sum(Lbc)/K+IC_WEIGHT*Lic
        else:                                        # LOTO-B (your LORO-B rule along time)
            l=torch.stack([res[block_ids==k].mean() for k in range(K)]+Lbc+[Lic]); ld=l.detach()
            if ref is None: ref=ld.clamp_min(1e-6)
            lh=ld/ref; Lbar=lh.mean(); Lwo=(lh.sum()-lh)/(n_c-1)
            g=(Lbar-Lwo)/(torch.abs(Lbar)+EPS)
            w=M_mass*torch.softmax(BETA*(n_c-1)*g+torch.log(pi_prior),0)
            loss=(w*l).sum()
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),CLIP); opt.step(); sch.step()
    with torch.no_grad(): up=m(xt_test).numpy().flatten()
    return float(np.linalg.norm(up-exact)/(np.linalg.norm(exact)+1e-14))
