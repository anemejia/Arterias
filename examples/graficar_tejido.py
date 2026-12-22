"""Grafica y resume las curvas de examples/resultados_tejido (las genera tejido_capas.py).

retroceso_post_pico = True: la curva despues del pico no es valida (retroceso global,
hace falta control por longitud de arco); se grafica solo hasta el pico."""
import glob, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from arteriafem.tejido import STRENGTH, FRACTURE_ENERGY
out=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'resultados_tejido')
rows=[]
fig,axs=plt.subplots(1,2,figsize=(11,4.2),sharey=False)
cols={"intima":"#c0392b","media":"#1f5fa8","adventicia":"#2e8b57"}
for i,art in enumerate(["coronaria","aorta"]):
    ax=axs[i]
    for lay in ["intima","media","adventicia"]:
        for dr,ls in [("circ","-"),("axial","--")]:
            f=os.path.join(out, f"{art}_{lay}_{dr}.csv")
            if not os.path.exists(f): continue
            d=np.loadtxt(f,delimiter=",",skiprows=1,ndmin=2)
            if d.shape[1]==3: continue
            k=np.argmax(d[:,2]); pk=d[k,2]
            fin=d[-1,2]/pk
            rows.append((art,lay,dr,STRENGTH[(art,lay)][dr]/1e3,FRACTURE_ENERGY[(art,lay)][dr],pk/1e3,d[k,0],d[k,1],fin,d[-1,0]))
            post=d[k:,2]/pk
            low=np.where(post<0.3)[0]
            snap=bool((d[:,2]<0).any() or (len(low) and (post[low[0]:]>0.6).any()))
            if snap:   # retroceso global: solo hasta el pico
                ax.plot(d[:k+1,0],d[:k+1,2]/1e3,ls,color=cols[lay],lw=1.6,label=f"{lay} {dr} (hasta el pico)")
                ax.plot(d[k,0],d[k,2]/1e3,"o",color=cols[lay],ms=4)
            else:
                ax.plot(d[:,0],d[:,2]/1e3,ls,color=cols[lay],lw=1.6,label=f"{lay} {dr}")
            rows[-1]=rows[-1]+(snap,)
    ax.set_title(f"{art.capitalize()}"); ax.set_xlabel("Apertura en la punta de la muesca, CTOD (mm)"); ax.set_ylabel("F / A (kPa)")
    ax.spines[["top","right"]].set_visible(False); ax.legend(frameon=False,fontsize=8)
fig.suptitle("Probeta con muesca en tracción, tejido HGO + zona cohesiva",fontsize=11)
fig.tight_layout(); fig.savefig(out+"/curvas_tejido.png",dpi=150)
with open(out+"/resumen.csv","w") as fh:
    fh.write("arteria,capa,direccion,ft_kPa,Gf_J_m2,pico_F_A_kPa,CTOD_pico_mm,CMOD_pico_mm,F_final_sobre_pico,CTOD_final_mm,retroceso_post_pico\n")
    for r in rows: fh.write(",".join(str(round(x,4)) if isinstance(x,float) else str(x) for x in r)+"\n")
for r in rows: print(r)
