"""Vector figures from the labelled CSVs. No model or GPU dependencies."""
import os
os.environ.setdefault('SOURCE_DATE_EPOCH','0')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from .common import (ROOT,FILES,SYSTEMS,LABELS,NAMES,CORE,LIVE,MIX,INK,MUTED,COLORS,WARM,lookup,shared)

mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,'axes.labelcolor':MUTED,
    'xtick.color':MUTED,'ytick.color':INK,'axes.edgecolor':'#b2c3cd','axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.top':False,'ytick.major.size':0,'xtick.major.size':2.5,
    'axes.titlesize':10,'axes.titleweight':'bold','axes.titlecolor':INK,'legend.frameon':False,
    'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'phase7a1','axes.axisbelow':True})
OUT=ROOT/'figures'
MARKERS=['o','s','D']
NOTE='RTX 2050 and 3050 (strict)     /     RTX 4050 (secondary)     /     Same values shown once'
def symbol(label,c,m,**kw):
    return Line2D([],[],color=c,marker=m,ls='none',ms=6,label=label,**kw)
def layout(n=2,left=.114,gap=.32,ratios=None):
    fig,axes=plt.subplots(1,n,figsize=(9.6,3.48),gridspec_kw={'width_ratios':ratios or [1]*n})
    fig.subplots_adjust(left=left,right=.981,top=.76,bottom=.16,wspace=gap)
    for ax in axes:
        ax.grid(axis='x',color='#dce5ea',linewidth=.7)
    return fig,axes
def categories(ax,labels):
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(len(labels)-.45,-.55)
def title(ax,string):
    ax.set_title(string,loc='left',pad=9)
def legend(fig,items):
    fig.legend(handles=items,loc='upper center',bbox_to_anchor=(.51,.997),ncol=len(items),
        columnspacing=1.7,handletextpad=.5,fontsize=9)
def save(fig,i):
    for ext in ['svg','pdf','png']:
        fig.savefig(OUT/(FILES[i]+'.'+ext),dpi=400,facecolor='white')
    plt.close(fig)
def quality():
    docs=shared('documents',['macro','store_mib'])
    images=shared('images',['text_to_image','image_to_text'])
    fig,(a,b)=layout(left=.095,gap=.40,ratios=[1.28,1])
    fig.text(.5,.945,NOTE,ha='center',color=MUTED,fontsize=8.8)
    title(a,'A    Document quality at each store size')
    a.grid(axis='y',color='#dce5ea',linewidth=.7)
    for i,(k,c,m) in enumerate(zip(['merge','diverse','pool','random'],['#00786f','#7442a5','#c47800','#60798c'],['o','s','^','X'])):
        seq=[docs[k+'-'+str(j)] for j in (8,4,2)]
        a.plot([float(x['store_mib']) for x in seq],[float(x['macro']) for x in seq],marker=m,color=c,lw=1.45,ms=5.5)
        a.text(23,[.677,.658,.635,.582][i],k.capitalize(),va='center',color=c,fontsize=8.4)
    for k,dx,dy in [('fp16',-24,6),('binary',-5,6),('int8',-14,7)]:
        x,y=map(float,(docs[k]['store_mib'],docs[k]['macro']))
        a.plot(x,y,'D',color=INK,ms=5)
        a.annotate(NAMES[k],(x,y),xytext=(dx,dy),textcoords='offset points',fontsize=8.6,fontweight='bold')
    a.set_xscale('log',base=2)
    a.set(xlim=(18,370),ylim=(.562,.753),xlabel='Combined store (MiB, log scale)',ylabel='Macro nDCG@5')
    a.set_xticks([20,41,82,164,327],['20','41','82','164','327'])
    a.set_yticks([.58,.62,.66,.70,.74])
    title(b,'B    Flickr30k first-hit accuracy')
    labels=['FP16','INT8','Binary']
    categories(b,labels)
    for j,field in enumerate(['text_to_image','image_to_text']):
        for i,m in enumerate(CORE):
            x=float(images[m][field])*100
            b.plot(x,i,marker=['o','s'][j],color=COLORS[j],ms=6)
            b.text(x,i-.175,f'{x:.2f}',ha='center',va='center',fontsize=8.5,color=COLORS[j])
    b.set(xlim=(55,95),xlabel='Recall@1 (%)')
    b.set_xticks(range(55,96,10))
    b.legend(handles=[symbol('Text to image',COLORS[0],'o'),symbol('Image to text',COLORS[1],'s')],
             ncol=2,loc='upper center',bbox_to_anchor=(.52,1.015),fontsize=8.4,columnspacing=1)
    b.set_ylim(2.42,-1.02)
    save(fig,0)
def memory():
    data=shared('documents',['resident_mib','streamed_mib','store_mib'])
    live=lookup('E3','task','method')
    fig,axes=layout(4,.122,.20)
    fig.text(.5,.945,NOTE,ha='center',color=MUTED,fontsize=8.8)
    for j,(a,col,label,lim) in enumerate(zip(axes,['store_mib','resident_mib','streamed_mib',None],
            ['A    Store files','B    Resident peak','C    Streamed peak','D    Live search peak'],[430,450,23,690])):
        title(a,label)
        categories(a,[NAMES[m] if j==0 else '' for m in MIX])
        for i,m in enumerate(MIX):
            vals=[int(live[s,'arxivqa',m]['peak_allocated_bytes'])/2**20 for s in SYSTEMS]
            if len(set(vals))!=1: raise ValueError('Live memory differs')
            val=float(data[m][col]) if col else vals[0]
            a.barh(i,val,height=.45,color=[INK,COLORS[0],'#7b6597',COLORS[1]][i])
            a.text(val+.032*lim,i,f'{val:.1f}',va='center',fontsize=8.8)
        a.set(xlim=(0,lim),xlabel='MiB')
        a.set_xticks([[0,150,300],[0,150,300],[0,8,16],[0,250,500]][j])
    save(fig,1)
def speed(i):
    timing=i==2
    t=lookup('E3' if timing else 'E4','task','method')
    fig,axes=layout(2,.123,.27,[1.35,1])
    legend(fig,[symbol('RTX '+LABELS[j],c,m,mfc='white' if j==2 else c,mew=1.3)
                for j,(c,m) in enumerate(zip(COLORS,MARKERS))])
    for k,(a,task,methods) in enumerate(zip(axes,['arxivqa','flickr30k'],[LIVE,CORE])):
        title(a,(['A    ArxivQA    /    128 pages','B    Flickr30k    /    1,000 images'] if timing else
                 ['A    ArxivQA    /    8 new pages','B    Flickr30k    /    32 new images'])[k])
        categories(a,[NAMES[m] for m in methods])
        for l in range(len(methods)):
            if l%2==0:a.axhspan(l-.48,l+.48,facecolor='#f4f7f9',zorder=-3)
        for j,s in enumerate(SYSTEMS):
            c=COLORS[j]
            y=np.arange(len(methods))+(j-1)*(.23 if k==0 else .205)
            cell=[t[s,task,m] for m in methods]
            x=[float(r['latency_p95' if timing else 'ips']) for r in cell]
            if timing:
                lo=[float(r['latency_p50']) for r in cell]
                a.hlines(y,lo,x,lw=1.35,color=c)
                a.scatter(lo,y,marker='|',s=25,color=c)
            a.scatter(x,y,marker=MARKERS[j],s=23 if timing else 30,edgecolors=c,
                     facecolors='white' if j==2 else c,linewidths=1.2,zorder=4)
        a.set_xlim(0,([350,110] if timing else [2.8,75])[k])
        a.set_xlabel('Latency (ms)     |  P50 to P95 marker' if timing else ['Pages per second','Images per second'][k])
    save(fig,i)
def mixed(i):
    t=lookup('concurrency','method','mode')
    fig,axes=layout(3,.115,.14)
    if i==4:
        handles=[symbol(label,c,m) for label,c,m in zip(['Query only','1,200 ms inserts','350 ms inserts'],[INK,'#008073','#9056a2'],['s','o','^'])]
        handles.append(Line2D([],[],color=MUTED,lw=1,label='Four-block range'))
    else:
        handles=[Patch(color=COLORS[0],label='Dispatch queue'),Patch(color='#36a894',label='Encoder wait'),symbol('Total mean change',INK,'D')]
    legend(fig,handles)
    for j,(a,s) in enumerate(zip(axes,SYSTEMS)):
        if j==2:a.set_facecolor(WARM)
        title(a,chr(65+j)+'    RTX '+LABELS[j])
        categories(a,[NAMES[m] if j==0 else '' for m in MIX])
        for k,m in enumerate(MIX):
            if i==4:
                for idx,(mode,c,marker) in enumerate(zip(['query','low','high'],[INK,'#008073','#9056a2'],['s','o','^'])):
                    vals=[float(r['query_latency_p95']) for r in live_rows if r['system']==s and r['method']==m and r['mode']==mode]
                    y=k+(idx-1)*.232
                    a.hlines(y,min(vals),max(vals),color=c,lw=1.3)
                    a.plot([min(vals),max(vals)],[y,y],'|',color=c,ms=5)
                    a.plot(sum(vals)/len(vals),y,marker=marker,color=c,ms=5)
            else:
                r=t[s,m,'high']
                q,w,total=[float(r[x]) for x in ['mean_delta_queue','mean_delta_encoder_wait','mean_delta_mean']]
                a.barh(k,q,color=COLORS[0],height=.46)
                a.barh(k,w,left=q,color='#36a894',height=.46)
                a.plot(total,k,'D',color=INK,ms=5,mec='white',mew=.7)
        if i==4:
            a.set(xlim=(0,3200),xlabel='Mean run P95 (ms)')
            a.set_xticks([0,1000,2000,3000])
        else:
            a.set(xlim=(0,1800),xlabel='Added time (ms)')
            a.set_xticks([0,500,1000,1500])
    save(fig,i)
if __name__=='__main__':
    from .common import rows
    live_rows=rows('E5')
    OUT.mkdir(exist_ok=True)
    quality()
    memory()
    speed(2)
    speed(3)
    mixed(4)
    mixed(5)
