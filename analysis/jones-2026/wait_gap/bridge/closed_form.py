"""Reduced form at constant pace, help a and difficulty b per ECI point: a lag L settles at a delay of
L a / (b - a) when b > a, at rate y (b - a), and grows without limit when a >= b."""
import numpy as np
def sim(a, b, L, y=30., T=6., dt=1/730):
    n = int(T/dt); t = np.arange(n)*dt; Eb = y*t; E = Eb.copy(); kl = int(round(L/dt)); out = {}
    for k in range(n-1):
        ku = max(k-kl, 0); lr = a*(E[ku]-Eb[k]) - b*(E[k]-Eb[k]); E[k+1] = E[k] + y*np.exp(lr)*dt
    for yr in (1, 2, 4, 6): out[yr] = 12*(Eb[int(yr/dt)-1]-E[int(yr/dt)-1])/y
    return out
print("a     b     L(mo)  predicted aL/(b-a)  | delay at 1/2/4/6 yrs (months), pace 30 ECI/yr")
for a, b in ((.04, .07), (.03, .086), (.05, .06), (.077, .038), (.082, .093), (.082, .082)):
    p = 3*a/(b-a) if b > a else float('inf'); d = sim(a, b, .25)
    print(f"{a:.3f} {b:.3f}  3    {p:8.1f}             | " + " ".join(f"{d[k]:6.1f}" for k in d))
