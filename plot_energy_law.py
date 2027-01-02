"""Energy along compact dilations and measured size under lattice relaxation."""
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'law','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b8c5cc','axes.titleweight':'bold'})
fig,(a,b) = plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
data = np.genfromtxt('docs/energy_law.csv',delimiter=',',names=True)
for p,c in zip((0.,.5,.75,.8,.9,1.),('#93a4b2','#527692','#24334a','#c85528','#9c4484','#008571')):
    r = data[data['p']==p]
    a.loglog(r['radius'],r['energy'],color=c,label=f'p = {p:g}',lw=2)
    if p>.75:
        j = r['energy'].argmin()
        a.plot(r['radius'][j],r['energy'][j],'o',color=c)
a.set(xlabel='Радиус носителя R',ylabel='Энергия модели')
a.set_title('Сжатие одной и той же формы',loc='left')
a.legend(ncol=2,frameon=False,loc='upper right')
rows = np.genfromtxt('docs/energy_scaling.csv',delimiter=',',names=True)
for q,c in [(1,'#175594'),(2,'#008571')]:
    r = rows[(rows['q']==q)&(rows['n']==40)]
    b.plot(np.sqrt(r['kappa']),r['predicted_radius'],color=c,ls='--',label=f'Прогноз Q = {q}')
    b.scatter(np.sqrt(r['kappa']),r['radius'],color=c,label=f'Расчёт Q = {q}',zorder=3)
b.set(xlabel='Корень из коэффициента κ',ylabel='Эффективный радиус',xticks=[1.5,2,2.5])
b.set_title('После релаксации на сетке 40³ при p = 1',loc='left')
b.legend(frameon=False,ncol=2,loc='upper left')
b.set_ylim(3.4,8.9)
for ax in (a,b):
    ax.grid(axis='y',color='#e3e9ee')
    ax.set_axisbelow(True)
fig.savefig('docs/energy_law.svg',metadata={'Date':None})
