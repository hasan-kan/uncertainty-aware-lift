"""Which B4 is best? Graph of job 606160.   python graph_contest.py"""
import csv,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
INK,SOFT,GRID='#191919','#666666','#e7e7e7'
plt.rcParams.update({'font.family':'Segoe UI','font.size':11.5,'text.color':INK,'axes.labelcolor':SOFT,'xtick.color':SOFT,'ytick.color':SOFT})
rows={r['player']:r for r in csv.DictReader(open('results/eval_contest/summary.csv',newline=''))}
E=[('0 cm + 0 deg','No error'),('1 cm + 1 deg','1 cm + 1°'),('2 cm + 2 deg','2 cm + 2°'),('3 cm + 3 deg','3 cm + 3°'),('5 cm + 5 deg','5 cm + 5°'),('1 cm + 4 deg','1 cm + 4°'),('4 cm + 1 deg','4 cm + 1°')]
P=[('B2_pose_finder','B2 + pose finder (20k)','#2a9d6f'),('hasan_B4ft','Hasan\'s B4ft (epoch 3000)','#f47230'),('blend','Blend (B2 20k, max2 25k, max5 20k)','#257de0'),('our_B4','Our trained B4 (average of 18k, 19k, 20k)','#8a63d2'),('B2','B2 (20k)','#9a988f')]
f,(a,b)=plt.subplots(1,2,figsize=(14,6),sharey=True,gridspec_kw={'width_ratios':[5,2.2]})
for k,n,c in P:
    y=[float(rows[k][e]) for e,_ in E]; kw=dict(color=c,lw=2.4,marker='o',ms=8,mec='#fff',mew=1.5)
    a.plot([0,1,2,3,5],y[:5],label=n,**kw); a.text(5.12,y[4]+{'blend':1,'our_B4':-1.4}.get(k,0),f'{y[4]:.0f}%',va='center',color=c,weight='bold')
    b.plot([0,1],y[5:],**{**kw,'lw':0})
for ax in(a,b):
    for s in('top','right','left'): ax.spines[s].set_visible(False)
    ax.tick_params(length=0); ax.grid(axis='y',color=GRID); ax.set_axisbelow(True); ax.set_ylim(0,65)
a.set(xticks=[0,1,2,3,5],xlim=(-.15,5.5),xlabel='Camera error (cm and degrees together)',ylabel='Successful lifts (%)'); b.set(xticks=[0,1],xticklabels=[E[5][1],E[6][1]],xlim=(-.5,1.5),xlabel='Uneven errors')
f.text(.05,.945,'The blend is better at small errors, Hasan\'s B4 at large ones',fontsize=16,weight='bold')
f.text(.05,.9,'Same 400 new scenes for every model, one training seed each. Each point is about ±5. All except B2 are told the size of the error.',color=SOFT)
f.legend(loc='upper left',bbox_to_anchor=(.045,.89),ncol=3,frameon=False,fontsize=10.5)
f.subplots_adjust(left=.055,right=.985,top=.77,bottom=.11,wspace=.05); f.savefig('graphs/5_b4_contest.png',dpi=150)
