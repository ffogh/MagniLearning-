def probe(m,res_fn,data,kap,rho):
    """Leave-one-noise-out: predict each sensor group with a model trained without it."""
    pred=torch.zeros(N_S,device=device)
    for gi in range(G_GROUPS):
        mask=(groups!=gi).float()
        mc=copy.deepcopy(m); o=torch.optim.Adam(mc.parameters(),lr=PROBE_LR)
        for _ in range(PROBE_STEPS):
            o.zero_grad(); loss_fn(mc,res_fn,data,kap,rho,mask).backward(); o.step()
        with torch.no_grad(): pred[groups==gi]=mc(xs).squeeze()[groups==gi]
    e=pred-data
    sig=1.4826*e.abs().median()+EPS
    return torch.exp(-e**2/(2*(C_MAD*sig)**2))



def train(method,seed,res_fn,ue):
    data,out=make_data(ue,seed)
    kap=torch.ones(N_S,device=device)
    if method=="ORACLE": kap[out]=0.
    m=make_mlp(seed); opt=torch.optim.Adam(m.parameters(),lr=LR)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=LR_MIN)
    for ep in range(EPOCHS):
        if method=="LONO" and ep>=WARMUP and ep%PROBE_EVERY==0:
            kap=0.5*kap+0.5*probe(m,res_fn,data,kap,float(kap.mean()))
        rho=float(kap.mean()) if method=="LONO" else 1.0
        opt.zero_grad(); loss_fn(m,res_fn,data,kap,rho).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),CLIP); opt.step(); sch.step()
    with torch.no_grad(): up=m(x_test).cpu().numpy().flatten()
    l2=float(np.linalg.norm(up-ue)/np.linalg.norm(ue))
    mse=float(np.mean((up-ue)**2))
    good=np.setdiff1d(np.arange(N_S),out)
    return l2, mse, float(kap[out].mean()), float(kap[good].mean())
