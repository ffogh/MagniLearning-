LOIKO LORO +clip    LOIKO-S LOIKO-S+clip  LOIKO-E   LOOIO-E +clip



# ---------- new LOIKO: weighted loss and leave-one-group-out probe ----------
def new_terms(m,res_fn,data,kap,rho,mask=None):
    Lp=res_fn(m).mean()                                    # L_PDE
    Lb=m(x0)[0,0]**2+m(x1)[0,0]**2                         # R_S' (clean BC)
    e=(m(xs).squeeze()-data)**2                            # r''_s
    k=kap if mask is None else kap*mask
    return Lp, Lb+rho*(k*e).sum()/(k.sum()+EPS)            # L_PDE, L_K = R_S' + R_LoIKo

def probe(m,res_fn,data,kap,rho,lamK):
    pred=torch.zeros(N_S,device=device)
    for gi in range(G_GROUPS):
        mask=(groups!=gi).float()
        mc=copy.deepcopy(m); o=torch.optim.Adam(mc.parameters(),lr=PROBE_LR)
        for _ in range(PROBE_STEPS):                       # theta_{-k}
            o.zero_grad(); Lp,Lk=new_terms(mc,res_fn,data,kap,rho,mask); (Lp+lamK*Lk).backward(); o.step()
        with torch.no_grad(): pred[groups==gi]=mc(xs).squeeze()[groups==gi]
    e=pred-data                                            # e_{-s}
    sig=1.4826*e.abs().median()+EPS                        # sigma
    return torch.exp(-e**2/(2*(C_MAD*sig)**2))

def train(method,seed,res_fn,ue):
    data,clean,out=make_data(ue,seed)
    m=make_mlp(seed); opt=torch.optim.Adam(m.parameters(),lr=LR)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=LR_MIN)
    kap=torch.ones(N_S,device=device); lamK=1.0; clip_on=method.endswith("+clip")
    keep=torch.ones(N_S,device=device)
    if method=="ORACLE": keep[out]=0.
    for ep in range(EPOCHS):
        if method.startswith("NewLOIKO"):
            if ep>=WARMUP and ep%PROBE_EVERY==0:
                kap=0.5*kap+0.5*probe(m,res_fn,data,kap,float(kap.mean()),lamK)
            rho=float(kap.mean())
        opt.zero_grad()
        if method in ("PINN","ORACLE"):
            e=(m(xs).squeeze()-data)**2
            loss=res_fn(m).mean()+m(x0)[0,0]**2+m(x1)[0,0]**2+(keep*e).sum()/keep.sum()
        elif method.startswith("OldLOIKO"):
            Lp=res_fn(m).mean(); Lb=m(x0)[0,0]**2+m(x1)[0,0]**2
            us=m(xs).squeeze()
            rpp=(us-data)**2                               # imperfect residual r''_s
            rp=(us-clean)**2                               # reliable counterpart r'_s (clean value)
            rd=rpp.detach(); r_avg=rd.mean(); r_wo=(rd.sum()-rd)/(N_S-1)
            Delta=r_wo-r_avg                               # Delta_s = r''_{-s} - r''_avg
            kap_o=torch.sigmoid(BETA_OLD*Delta)**GAMMA_OLD
            Lk=Lb+(kap_o*rpp+(1-kap_o)*rp).mean()          # R_S' + R_LoIKo
            if clip_on and (ep+1)%LAMK_EVERY==0 and ep>0: lamK=update_lamK(lamK,Lp,Lk)
            loss=Lp+lamK*Lk
            kap=kap_o.detach()
        else:                                              # NewLOIKO, NewLOIKO+clip
            Lp,Lk=new_terms(m,res_fn,data,kap,rho)
            if clip_on and (ep+1)%LAMK_EVERY==0 and ep>0: lamK=update_lamK(lamK,Lp,Lk)
            loss=Lp+lamK*Lk
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),CLIP); opt.step(); sch.step()
    with torch.no_grad(): up=m(x_test).cpu().numpy().flatten()
    l2=float(np.linalg.norm(up-ue)/np.linalg.norm(ue)); mse=float(np.mean((up-ue)**2))
    good=np.setdiff1d(np.arange(N_S),out)
    return l2, mse, float(kap[out].mean()), float(kap[good].mean())

print(f"Device: {device} | epochs={EPOCHS} seeds={N_SEEDS} | N_COL={N_COL} | {N_S} sensors, "
      f"{int(SIG*100)}% noise, {N_OUT} outliers")
table={}
for nm,(res_fn,ue) in BENCH.items():
    for meth in METHODS:
        t0=time.time(); rr=[train(meth,s*5,res_fn,ue) for s in range(N_SEEDS)]
        r=np.array([x[0] for x in rr]); q=np.array([x[1] for x in rr]); table[(nm,meth)]=np.median(r)
        extra=(" | kappa outliers="+",".join('%.2f'%x[2] for x in rr)+" good="+",".join('%.2f'%x[3] for x in rr)) \
              if "LOIKO" in meth else ""
        print(f"{nm:22s} {meth:14s} L2RE mean={r.mean():.3e}±{r.std(ddof=1) if len(r)>1 else 0:.1e} "
              f"median={np.median(r):.3e} | MSE mean={q.mean():.3e} | seeds={['%.1e'%x for x in r]} "
              f"({time.time()-t0:.0f}s){extra}",flush=True)
    print()
