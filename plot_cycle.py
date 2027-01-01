"""Replot stored measurements without rerunning the dynamics."""
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'cycle','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b8c5cc','axes.titleweight':'bold'})
fig,(a,b) = plt.subplots(1,2,figsize=(11,4),layout='constrained')
load = lambda name: np.genfromtxt('docs/pair_'+name+'.csv',delimiter=',',names=True)
c = load('cycle')
c = c[(c['dt']==.0625)&(c['direction']==1)]
for name,label,color in [('E2','Градиентная','#175594'),('E4','Скирма','#c85528'),
                         ('kinetic','Кинетическая','#089582'),('total','Сумма','#213040')]:
    a.plot(c['t'],c[name],'o-',label=label,color=color)
a.set(xticks=c['t'],xlabel='Время',ylabel='Энергия в единицах модели')
a.set_title('Столкновение пары',loc='left')
a.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,.9))
p = load('phase')
p = p[p['dt']==.0625]
x = p['angle_pi']*180
b.bar(x,p['peak'],width=15,color=['#089582' if q==1 else '#708699' for q in p['left']])
for angle,y,q in zip(x,p['peak'],p['left']):
    b.text(angle,y+.03,'(+1, −1)' if q==1 else '(0, 0)',ha='center',fontsize=9)
b.axhline(.5,color='#c85528',ls='--')
b.set(xticks=x,ylim=(0,1.15),xlabel='Поворот обратной скорости, градусы',
      ylabel='Максимум |b|² через 16 единиц времени')
b.set_title('Одинаковая плотность энергии на старте',loc='left')
for ax in (a,b):
    ax.grid(axis='y',color='#e3e9ee')
    ax.set_axisbelow(True)
fig.savefig('docs/pair_cycle.svg',metadata={'Date':None})
