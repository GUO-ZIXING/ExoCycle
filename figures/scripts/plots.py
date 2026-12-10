# Release adaptation: use bundled checks and exported numerical inputs.
"""Batch 1 at final print size. Coordinates for manual layouts are points."""
from evidence import P, models, markets, csv, np, Path
import os, sys, shutil
os.environ['SOURCE_DATE_EPOCH']='1796860800'
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from matplotlib.lines import Line2D
from figure_checks import require_matplotlib_panel_alignment
ink='#172332'
blue='#0072B2'
slate='#374151'
amber='#A96600'
W=174*72/25.4
mpl.rcParams.update({'font.family':'Arial','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none',
  'svg.hashsalt':'ExoCycle','text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,
  'xtick.color':ink,'ytick.color':ink,'axes.linewidth':.65,'axes.spines.right':False,'axes.spines.top':False})
def rows(name):
    with (P/'editable'/name).open() as f:return list(csv.DictReader(f))
def export(fig,name):
    fig.canvas.draw()
    dest=P/'exports'/name
    fig.savefig(str(dest)+'.pdf',facecolor='white')
    fig.savefig(str(dest)+'.svg',facecolor='white')
    fig.savefig(P/'previews'/(name+'.png'),dpi=600,facecolor='white')
    shutil.copyfile(dest.with_suffix('.svg'),P/'editable'/(name+'.svg'))
    plt.close(fig)
def motivation():
    fig,axs=plt.subplots(1,2,figsize=(174/25.4,76/25.4))
    fig.subplots_adjust(left=.087,right=.981,bottom=.18,top=.797,wspace=.223)
    a,b=axs
    week=rows('fig1_week.csv')
    lag=rows('fig1_lags.csv')
    def series(data,key):return np.array([float(r[key]) for r in data])
    x=np.arange(168)
    a.axvspan(120,168,color='#EFF1F3',lw=0)
    band=a.fill_between(x,series(week,'q25'),series(week,'q75'),color='#BFDFF1',lw=0,label='Price IQR')
    a.set(xlim=(0,168),ylim=(-2,2),yticks=range(-2,3),ylabel='Standardized value',xlabel='Day of week (ticks at midnight)')
    a.set_xticks(np.arange(0,168,24),'Mon Tue Wed Thu Fri Sat Sun'.split())
    b.set(xlim=(0,338),ylim=(-.4,1.04),yticks=np.arange(-.4,1.1,.2),ylabel='Autocorrelation',xlabel='Lag (hours)',xticks=[24,84,168,252,336])
    for k in (24,168,336):b.axvline(k,color='#A3ABB5',ls=(0,(3,3)),lw=.65,zorder=0)
    stats={r['series']:float(r['weekly_R2']) for r in rows('periodicity.csv') if r['market']=='DE'}
    for ax,data,xkey,title,letter in zip(axs,[week,lag],['hour','lag'],['Weekly profiles in DE','Autocorrelation in DE'],'ab'):
        ax.tick_params(length=2.6,width=.65,pad=3,labelsize=7.5)
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.45,color='#D7DDE3')
        ax.axhline(0,color='#83919E',lw=.65,zorder=0)
        ax.text(-.165,1.218,letter,transform=ax.transAxes,weight='bold',size=10)
        ax.text(-.07,1.218,title,transform=ax.transAxes,weight='bold',size=9)
        for key,color,ls,lw in [('load',slate,(0,(4,2)),1.12),('wind',amber,(0,(1.1,1.5)),1.28),('price',blue,'-',1.55)]:
            ax.plot(series(data,xkey),series(data,key),color=color,ls=ls,lw=lw,label=key.title())
    h,_=a.get_legend_handles_labels()
    wind,load,price=stats.values()
    fig.legend([h[3],band,h[1],h[2]],[f'Price  (R² = {price:.3f})','Price empirical IQR',f'Load forecast  (R² = {load:.3f})',f'Wind forecast  (R² = {wind:.3f})'],
               loc='upper center',bbox_to_anchor=(.516,.915),ncol=4,frameon=False,fontsize=7.6,handlelength=2.45,columnspacing=1.65,borderaxespad=0)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,axes=axs,panel_ids=['a','b'],json_out=P/'qa/fig1_alignment.json')
    export(fig,'fig1_motivation')
def canvas(height):
    H=height*72/25.4
    fig=plt.figure(figsize=(174/25.4,height/25.4))
    ax=fig.add_axes((0,0,1,1),xlim=(0,W),ylim=(H,0))
    ax.axis('off')
    return fig,ax
def heatmap():
    fig,ax=canvas(82)
    def txt(x,y,t,size=8,b=False,ha='center',c=ink):
        ax.text(x,y,t,va='center',ha=ha,color=c,size=size,weight='bold' if b else 'normal')
    def line(x,y,X,Y,ls='-',color='#A9B3BC'):
        ax.plot([x,X],[y,Y],color=color,ls=ls,lw=.65)
    cells=rows('fig3_cells.csv')
    xs=[80,149,224,293,362]
    def fill(v):return mpl.colormaps['RdBu_r'](.5+.039*np.clip(v,-10,10))
    def box(x,y,w,h,fc,status):
        edge={'below':ink,'above':'#822317','spans':'none'}[status]
        ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=edge,lw=1.35,ls=(0,(3,1.6)) if status=='above' else '-'))
    txt(148,7,'Development markets',8,True)
    txt(326,7,'Cross-market evaluation',8,True)
    line(80,14,215,14)
    line(224,14,428,14)
    txt(7,22,'Backbone',8,True,'left')
    txt(461,10,'Favorable',7.5,True)
    txt(461,22,'BE / FR / DE',7.4)
    for m,x in zip(markets,xs):txt(x+33,22,m,8,True)
    for i,model in enumerate(models):
        y=30+25*i+4*(i>=4)
        txt(7,y+11,model,8.3,True,'left')
        group=[r for r in cells if r['model']==model]
        n=sum(r['verdict'].startswith('favorable') for r in group[2:])
        txt(461,y+11,f'{n}/3',8.5,True)
        for x,r in zip(xs,group):
            v=float(r['mse_pct'])
            fc=fill(v)
            lum=np.dot(np.where(np.array(fc[:3])<=.04045,np.array(fc[:3])/12.92,((np.array(fc[:3])+.055)/1.055)**2.4),[.2126,.7152,.0722])
            c='white' if lum<.179 else '#080C12'
            box(x,y,66,22,fc,r['interval'])
            txt(x+33,y+6.6,f'{v:+.1f}%'.replace('-','−'),8.5,True,c=c)
            txt(x+33,y+16.3,r['wins']+'/5',7.1,c=c)
            if r['tradeoff']=='True':ax.add_patch(Polygon([(x+56,y+7),(x+62,y+7),(x+59,y+2)],color=c,lw=0))
    line(6,129.5,487,129.5,(0,(4,3)),slate)
    txt(7,194,'Mean ΔMSE (%)',8,True,'left')
    for j,v in enumerate(range(-10,11)):ax.add_patch(Rectangle((98+7*j,190),7.05,8,color=fill(v),lw=0))
    for x,t in [(85,'≤−10'),(171.5,'0'),(258,'≥10')]:txt(x,204 if t=='0' else 194,t,7)
    txt(285,194,'k/5 = paired seeds with lower MSE',7.6,False,'left')
    txt(7,219,'95% temporal interval',7.6,True,'left')
    for x,status,t in [(95,'below','Below zero'),(167,'above','Above zero'),(241,'spans','Includes zero')]:
        box(x,215,13,8,'#E1E7ED',status)
        txt(x+18,219,t,7.5,ha='left')
    ax.add_patch(Polygon([(324,222),(331,222),(327.5,216)],color=ink))
    txt(336,219,'Opposite MSE and MAE directions',7.5,ha='left')
    export(fig,'fig3_results')
if __name__=='__main__':
    if (P/'editable/fig1_week.csv').exists() and (P/'editable/fig1_lags.csv').exists():
        motivation()
    else:
        print('[SKIP] Fig. 1 (fig1_motivation): run scripts/build_fig1_inputs.py after acquiring EPF data.')
    heatmap()
