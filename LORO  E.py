# ═══════════ LORO setup (lines 67–73, 212–217) ═══════════════════════════
R = 10                                                   # number of regions (paper: M)
BETA_B = 1.0                                             # sharpness β (0 = PINN)
EPS = 1e-8                                               # ϵ

x_col   = torch.linspace(0, 1, N_COL, device=device).unsqueeze(1)
edges   = torch.linspace(0, 1, R+1, device=device)       # region boundaries
reg_ids = torch.bucketize(x_col.squeeze(), edges[1:-1])  # region index of each point (C_φ,k)

u0_, u1_ = [float(v) for v in [q for q in pdes if q[0]==nm][0][8:10]]   # BC values
x0_pt = torch.zeros(1,1,device=device); x1_pt = torch.ones(1,1,device=device)
n_reg    = R + 2                                         # pool size n = M+2      (Eq. 9)
pi_prior = torch.tensor([1./R]*R + [1.,1.], device=device)   # π_j            (Eq. 14)
M_mass   = pi_prior.sum()                                # Π = Σπ_j = 3          (Eq. 14)

# ═══════════ LORO training loop (lines 235–268) ══════════════════════════
mmm = make_mlp(seed); om = torch.optim.Adam(mmm.parameters(), lr=LR)
sm  = torch.optim.lr_scheduler.CosineAnnealingLR(om, EPOCHS, eta_min=LR_MIN)
ref = None                                               # r_j^(0), set at first epoch
for ep in range(EPOCHS):
    om.zero_grad(); res = rfn(x_col, mmm)                # pointwise PDE loss r(x_i)

    # interior regions: mean squared residual per region       r_eff,k
    L_int = []
    for k in range(R):
        mk = (reg_ids == k)
        L_int.append(res[mk].mean() if mk.any() else torch.tensor(0., device=device))
    # boundary points as extra pool members                   r_BC,1, r_BC,2
    L_lft = (mmm(x0_pt)[0,0] - u0_)**2
    L_rgt = (mmm(x1_pt)[0,0] - u1_)**2
    l = torch.stack(L_int + [L_lft, L_rgt])              # pool {r_j}, j=1..n     (Eq. 9)

    # scale-free progress (detached)                           r̂_j = r_j / r_j^(0)
    ld = l.detach()
    if ref is None:
        ref = ld.clamp_min(1e-6)                         # r_j^(0) = max{r_j(0), 1e-6}
    lh = ld / ref

    # leave-one-out score
    Lbar    = lh.mean()                                  # r_eff,all              (Eq. 10)
    Lbar_wo = (lh.sum() - lh) / (n_reg - 1)              # r_eff,−j               (Eq. 11)
    g = (Lbar - Lbar_wo) / (torch.abs(Lbar) + EPS)       # g_j                    (Eq. 12)

    # prior-weighted softmax, total weight Π preserved          Γ_j            (Eq. 14)
    s = pi_prior * torch.exp(BETA_B * (n_reg - 1) * g)
    a = M_mass * s / (s.sum() + EPS)

    # weighted loss                                            R_eff^LORO = Σ Γ_j r_j (Eq. 15)
    (a * l).sum().backward()
    torch.nn.utils.clip_grad_norm_(mmm.parameters(), CLIP); om.step(); sm.step()
