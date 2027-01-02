"""Long-run localization and energy-profile similarity after a 5% kick."""
import csv
import matplotlib.pyplot as plt

plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'branch','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b8c5cc','axes.titleweight':'bold'})
fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
with open('docs/branch_long.csv') as f:
    rows = list(csv.DictReader(f))
for ax,field,title,limits in zip(axes,['core','similarity'],
        ['Энергия в шаре радиуса 4, %','Сходство распределения энергии'],
        [(65,98),(.93,1.004)]):
    for p,color in [('0.9','#17618e'),('1.0','#bc5526')]:
        for step,style in [('0.03125','-'),('0.0625',':')]:
            r = [v for v in rows if v['p']==p and v['dt']==step]
            ax.plot([float(v['t']) for v in r],
                    [float(v[field])*(100 if field=='core' else 1) for v in r],
                    style,color=color,lw=1.7,label=f'p = {p}, Δt = 1/{int(1/float(step))}')
    ax.set(xlim=(0,96),xticks=list(range(0,97,16)),ylim=limits,xlabel='Время модели')
    ax.set_title(title,loc='left')
    ax.grid(axis='y',color='#e0eaef')
    ax.legend(frameon=False,ncol=2,loc='lower center',fontsize=9)
fig.savefig('docs/branch_motion.svg',metadata={'Date':None})
