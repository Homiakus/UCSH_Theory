"""Optional figure from saved runs. Requires Matplotlib."""
import csv
import matplotlib.pyplot as plt

plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'rings','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b8c5cc','axes.titleweight':'bold'})
fig,axes = plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
for ax in axes:
    ax.grid(axis='y',color='#e3e9ee')
    ax.set_xticks(range(0,145,24))
    ax.set_xlim(-2,146)
    ax.set_xlabel('Время, усл. ед.')
    ax.set_axisbelow(True)
    ax.axhline(0,color='#98aebd',lw=.8)
a,b = axes
a.set_title('Движение одиночного кольца',loc='left')
a.set_ylabel('Координата центра контура')
with open('docs/rings.csv') as f:
    data = list(csv.DictReader(f))
for r,c in zip(['4','6','8','10'],['#c34b24','#175594','#008271','#7e479c']):
    rows = [v for v in data if v['dt']=='0.25' and v['r']==r and v['sign']=='1' and v['x']]
    a.plot([float(v['t']) for v in rows],[float(v['x']) for v in rows],
           'o-',ms=4,color=c,label='R = '+r)
a.legend(frameon=False,loc='upper left',ncol=2)
b.set_title('Встреча двух колец радиуса 6',loc='left')
b.set_ylabel('Координаты центров контуров')
with open('docs/ring_collision.csv') as f:
    rows = [v for v in csv.DictReader(f) if v['n']=='48' and v['dt']=='0.25']
for sign,c in [(1,'#175594'),(-1,'#c34b24')]:
    b.plot([float(v['t']) for v in rows if v['x']],
           [sign*max(float(v['x']),float(v['x2'])) for v in rows if v['x']],
           'o-',ms=4,color=c)
b.axvspan(90,144,color='#ecf2f5')
b.text(117,0,'Контуры\nне обнаружены',ha='center',va='center',color='#324c61')
fig.savefig('docs/rings.svg',metadata={'Date':None})
