"""Compare translation in matched boxes and response of the untapered profile."""
import matplotlib.pyplot as plt
from transport_fit import traces,pairs

plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'transport','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b8c5cc','axes.titleweight':'bold'})
data = traces()
fig,(a,b) = plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
for n,c in zip((32,40,48),('#b75122','#168575','#175594')):
    r = data[n,'move',.2,.0625]
    a.plot([v['t'] for v in r],[v['dx'] for v in r],'.-',color=c,label=f'L = {n/2:g}')
a.set(xlabel='Время модели',ylabel='Смещение центра энергии',xticks=range(0,25,4))
a.set_title('Один профиль в трёх объёмах',loc='left')
a.legend(frameon=False)
rows = sorted((r[7],r[11]) for r in pairs(data) if r[1]=='native' and r[4:6]==(0,24))
b.plot(*zip(*rows),'o-',color='#175594',label='По движению центра энергии')
b.axhline(171.9223,color='#b75122',ls='--',label='По начальному полю скорости')
b.set(xlabel='Измеренная скорость',ylabel='Коэффициент инерции',ylim=(168,212))
b.set_title('Исходный профиль при L = 16',loc='left')
b.legend(frameon=False)
for ax in (a,b):
    ax.grid(axis='y',color='#e0eaef')
    ax.set_axisbelow(True)
fig.savefig('docs/branch_transport.svg',metadata={'Date':None})
