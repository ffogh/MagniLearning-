

lbc = 1.0                                                   # λ_K starts at 1   (line 310)
...
if (ep+1) % 50 == 0 and ep > 0:                             # every 50 epochs
    pv = Lpde.detach().item(); bv = Lbc.detach().item()      # detached 𝓛̃_PDE, 𝓛̃_K
    target_lbc = max(1., min(10., pv/(bv+EPS))) if bv > EPS else 1.   # clip to [1, 10]  (Eq. 44)
    lbc = 0.9*lbc + 0.1*target_lbc                           # EMA smoothing, α = 0.9  (Eq. 45)

(Lpde + lbc*Lbc).backward()                                 # 𝓛 = 𝓛_PDE + λ_K 𝓛_K  (Eq. 43)
