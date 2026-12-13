import os
"""AIFP policy explorer (default scenario, Anthropic lab, US lag from 2027) in the shared reduced form."""
import numpy as np
t = 2026.9167 + np.arange(30)/12
Be = [168.85,170.66,172.62,174.74,177.07,179.69,182.72,186.45,191.46,198.94,211.11,229.64,249.89,265.16]
Br = [20.72,22.713,24.402,26.606,29.456,33.437,39.577,50.338,70.357,108.864,179.991,246.692,214.447,151.984]
W3e = [168.8,170.6,172.6,174.5,176.3,178.1,179.9,181.9,184.1,186.4,188.9,191.8,195,198.7,203,207.8,213.3,219.5,226.5,234.1,242.4,251,259.7,267.9,275.5,282.4]
W3r = [20.71,22.68,23.09,22.49,21.57,21.59,22.81,24.71,26.87,29.27,32.29,36.22,41.38,47.67,54.44,62.11,70.45,78.83,87.48,95.76,101.93,105.33,102.38,94.22,86,79.86]
Ie3 = [168.8,174.5,179.7,184.4,188.6,192.5,196.1,199.5,202.8,205.8,208.6,211.2,213.7,216]
Ir3 = [20.71,22.49,19.76,17.67,16.18,14.94,13.98,13.27,12.71,11.66,10.76,10.1,9.58,9.04]
nB = len(Be); tB = t[:nB]; Be, Br = np.array(Be), np.array(Br)
tI = 2026.9167 + 3*np.arange(len(Ie3))/12
Ie = np.interp(tB, tI, Ie3); Ir = np.exp(np.interp(tB, tI, np.log(Ir3)))
W3e, W3r = np.array(W3e)[:nB], np.array(W3r)[:nB]
j27 = 1
def use(E, lag):  # ECI of the model in use under a wait from Jan 2027
    tu = np.maximum(tB - lag, tB[j27]); return np.interp(tu, tB, E)
rows, rhs = [], []
print(" t       gap_use3  gap3   lnr3  | gap_useI gapI  lnrI   | a,b solved this month")
for j in range(3, nB-2):
    g3u, g3 = use(W3e,.25)[j]-Be[j], W3e[j]-Be[j]; giu, gi = Ie[j*0+j27]-Be[j] if False else use(Ie,100)[j]-Be[j], Ie[j]-Be[j]
    l3, li = np.log(W3r[j]/Br[j]), np.log(Ir[j]/Br[j])
    ab = np.linalg.solve([[g3u, -g3], [giu, -gi]], [l3, li])
    rows += [[g3u, -g3], [giu, -gi]]; rhs += [l3, li]
    print(f" {tB[j]:.2f} {g3u:8.1f} {g3:6.1f} {l3:6.2f} | {giu:7.1f} {gi:6.1f} {li:6.2f} | a {ab[0]:.3f} b {ab[1]:.3f}")
ab, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
print("pooled a, b per ECI pt:", np.round(ab, 3))
