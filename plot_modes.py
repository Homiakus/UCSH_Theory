"""Grid and volume sensitivity of the energy curvature."""
import csv
import matplotlib.pyplot as plt

plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'mode','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b8c5cc','axes.titleweight':'bold'})
fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained',sharey=True)
with open('docs/shape_modes.csv') as f:
    rows = [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f) if r['angle']=='0.001']
for ax,fix,value,x,title,label in [
        (axes[0],'length',16,'n','Одинаковая область, L = 16','Число узлов на ребре'),
        (axes[1],'h',.5,'length','Одинаковый шаг, h = 0,5','Длина ребра области')]:
    for p,color in [(.9,'#166694'),(1,'#b75122')]:
        pts = sorted((r[x],r['scaled']) for r in rows if r[fix]==value and r['p']==p)
        ax.plot(*zip(*pts),'o-',color=color,lw=2,label=f'p = {p:g}')
    ax.axhline(0,color='#27343e',lw=1)
    ax.set_xticks([a for a,b in pts])
    ax.set_xlabel(label)
    ax.set_title(title,loc='left')
    ax.grid(axis='y',color='#e0eaef')
    ax.legend(frameon=False,loc='lower right')
axes[0].set_ylabel('Кривизна энергии λ / h³')
fig.savefig('docs/shape_modes.svg',metadata={'Date':None})
