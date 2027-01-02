"""Assemble vector figures and comparison tables as a standalone review pack."""
from io import BytesIO
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from pypdf import PdfReader, PdfWriter, Transformation
from .common import (ROOT,FILES,SYSTEMS,LABELS,NAMES,CORE,LIVE,MIX,INK,MUTED,COLORS,TONE,WARM,lookup,shared,rows)

W,H=842,660
L,R=36,W-36
for name,style in [('Body',''),('Bold','-Bold')]:
    fm.registerFont(TTFont(name,'/usr/share/fonts/truetype/dejavu/DejaVuSans'+style+'.ttf'))
buf=BytesIO()
c=Canvas(buf,pagesize=(W,H),invariant=1)
def txt(x,y,s,size=9,color=INK,bold=False,right=False,width=770):
    font='Bold' if bold else 'Body'
    if fm.stringWidth(s,font,size)>width:
        raise ValueError((s,size,width))
    c.setFillColor(HexColor(color))
    c.setFont(font,size)
    (c.drawRightString if right else c.drawString)(x,y,s)
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col))
    c.rect(x,y,w,h,stroke=0,fill=1)
def header(num,section,title,sub):
    rect(L,621,16,7,COLORS[1])
    txt(L+24,620,'PHASE 7A.1     /     '+section.upper(),9,COLORS[1],True)
    txt(R,620,'CROSS-HARDWARE ANALYSIS     /     '+f'{num:02}     OF     07',8.4,MUTED,True,True)
    txt(L,586,title,21,INK,True)
    txt(L,565,sub,10.2,MUTED)
def foot(a,b):
    rect(L,46,R-L,.7,'#b5c8d0')
    txt(L,30,a,8.6,MUTED)
    txt(L,16,b,8.6,MUTED)
    c.showPage()
def table(title,headers,widths,body,align=1,breaks=(),secondary=(),y=264,bottom=54,fontsize=9):
    txt(L,y,title,10,INK,True)
    y-=24
    widths=[(R-L)*w/sum(widths) for w in widths]
    step=(y-4-bottom)/len(body)
    for i,row in enumerate([headers]+body):
        if len(row)!=len(widths): raise ValueError('Column count')
        pos=y-step*i
        if not i:rect(L,pos-4,R-L,16,INK)
        elif i-1 in secondary:rect(L,pos-4,R-L,step,WARM)
        elif i%2==0:rect(L,pos-4,R-L,step,TONE)
        if i-1 in breaks:rect(L,pos-4+step,R-L,.7,'#a6bdc9')
        x=L
        for j,(s,w) in enumerate(zip(row,widths)):
            isright=j>=align
            col='#ffffff' if not i else (COLORS[2] if i-1 in secondary and j==0 else INK)
            txt(x+w-6 if isright else x+6,pos+(step-14)/2 if i else pos+1,str(s),
                fontsize if i else min(8.2,fontsize),col,i==0 or j==0,isright,width=w-9)
            x+=w

def f(x,n=2):return f'{float(x):,.{n}f}'
def opening():
    header(1,'Scope and evidence','Embedding compression on three laptop systems',
        'ColModernVBERT document retrieval and SigLIP image retrieval   /   Frozen Phase 7A.1 workloads   /   2 January 2027')
    d=rows('systems')
    cols=['Condition','RTX 2050  /  strict','RTX 3050  /  strict','RTX 4050  /  secondary']
    body=[]
    for k,fn in [('Execution',lambda r:r['platform']),('Processor',lambda r:r['cpu'].split('Core(TM) ')[1].split(' ')[0]),
        ('NVIDIA driver',lambda r:r['driver']),('Linux-visible RAM (GiB)',lambda r:f(r['ram_visible_gib'])),
        ('Visible / initially free VRAM (MiB)',lambda r:f(r['visible_mib'],1)+' / '+f(r['initially_free_mib'],1)),
        ('Peak sampled temperature / power',lambda r:r['temp_c']+' °C / '+f(float(r['power_mw'])/1000,1)+' W'),
        ('Periodic AC samples',lambda r:r['ac_samples']),('Exact E1 top tens',lambda r:f(r['strict_order'],0)+' / 39,675'),
        ('Changed E1 metric values',lambda r:r['changed_metrics']+' / 158,700')]:
        body.append([k]+[fn(r) for r in d])
    table('System conditions and validation',[*cols],[30,22,22,26],body,y=528,bottom=306,fontsize=9.4)
    for y,label,line1,line2,col in [
      (272,'Strict evidence','Both original archives passed the frozen protocol. All 124 jobs completed in each AC session.',
       'The 2050 ran natively. The Windows systems ran through WSL2 with about 7.6 GiB available to Linux.',COLORS[0]),
      (202,'Secondary evidence','The 4050 completed 124 jobs. One INT8 Flickr30k ranking reversed two nonrelevant images at ranks 9 and 10.',
       'The original rejection stands. A matched metadata supplement recovered the omitted measurements.',COLORS[2]),
      (132,'Reading the figures','Systems remain separate. Identical quality and memory values appear once after a row-by-row equality check.',
       'Within-system comparisons use FP16. Results describe these laptops, software stacks and workloads only.',COLORS[1])]:
        rect(L,y-38,3,49,col)
        txt(L+14,y,label,11,col,True)
        txt(L+14,y-18,line1,9.8)
        txt(L+14,y-34,line2,9.8)
    foot('Sources   /   Original Phase 7A.1 sessions and the matched 4050 supplement. Fixed Python 3.12.3, PyTorch 2.9.1+cu126 and CUDA build 12.6.',
         'Windows host RAM differs from guest RAM. Sampled maxima are separate readings. Cooling, drivers, OS and storage are uncontrolled.')
def quality():
    header(2,'E1 and E2   /   Retrieval and storage','INT8 preserves most quality at about half the file size',
        'All three systems returned identical metric values. The secondary 4050 result retains one strict ordering exception.')
    d=shared('documents',['macro','arxivqa','infovqa','docvqa','delta_macro','saving_pct','store_mib'])
    data=[]
    for m in CORE+[a+'-'+k for k in ['2','4','8'] for a in ('merge','diverse','pool','random')]:
        r=d[m]
        data.append([NAMES[m]]+[f(r[k],4) for k in ('arxivqa','docvqa','infovqa')]+[f(r['macro'],5),f(r['delta_macro'],5),f(r['store_mib']),f(r['saving_pct'],1)+'%'])
    table('Document nDCG@5 and combined storage     /     Percentages in method names indicate rows retained',
        ['Format','ArxivQA','DocVQA','InfographicVQA','Macro','vs FP16','Files (MiB)','Saved'],[16,11,11,15,12,12,12,11],data,breaks=(3,7,11),fontsize=8.5)
    foot('Each task uses a separate 500-page gallery. Macro is the unweighted mean of three task scores. The store sums all three indexes.',
         'Left to right, structural methods keep 12.5%, 25% and 50% of rows. Flickr30k uses 5,000 caption queries and 1,000 image queries.')
def memory():
    header(3,'E2 and E3   /   Resource limits','Smaller indexes yield much smaller resident peaks',
        'The live encoder changes the comparison. FP16 and INT8 reached the same live peak on all three systems.')
    d=lookup('documents','method')
    photo=lookup('images','method')
    data=[]
    for task,src,methods in [('Pages',d,MIX+['merge-2','merge-8']),('Images',photo,CORE)]:
        for m in methods:
            records=[src[s,m] for s in SYSTEMS]
            for field in ['store_mib','resident_mib','streamed_mib']:
                if len({r[field] for r in records})!=1:raise ValueError(field)
            data.append([task,NAMES[m]]+[f(records[0][k],3 if task=='Images' else 2) for k in ('store_mib','resident_mib','streamed_mib')]
                +[f(r['peak_rss_mib'],1) for r in records])
    table('Full E2 prefixes in MiB    /    Allocator peaks are shared values. Process peak RSS is system-specific.',
          ['Track','Format','Files','Resident','Streamed','RSS 2050 strict','RSS 3050 strict','RSS 4050 secondary'],
          [9,13,9,10,10,15,15,19],data,2,breaks=(6,))
    foot('E2 searches 1,500 pages or 1,000 images without an encoder. E3 live peak uses 128 pages and includes the encoder. Chart scales differ.',
         'At the 256 MiB allocator cap, FP16 failed at 1,044 pages on each system. INT8 passed at 1,500. These are tested prefixes, not capacity estimates.')
def speed(stage):
    is3=stage=='E3'
    if is3:
        header(4,'E3   /   Live search','Compression changes latency in opposite directions',
            'INT8 lowered document P95 and raised photo P95 on both strict systems. The secondary system followed the same pattern.')
    else:
        header(5,'E4   /   Incremental indexing','Document and photo throughput rank systems differently',
            'Page ingestion was slowest on the 2050. Photo ingestion was fastest there. Each cell covers one short batch.')
    t=lookup(stage,'task','method')
    data=[]
    for task,methods in [('arxivqa',LIVE),('flickr30k',CORE)]:
        for m in methods:
            rec=[t[s,task,m] for s in SYSTEMS]
            vals=[]
            for r in rec:
                vals.append('  /  '.join([f(r[k],1 if is3 else 2) for k in (('latency_p50','latency_p95') if is3 else ('ips','insert_service_p50'))]))
            if is3:
                extra='  /  '.join(f((float(r['latency_p95'])/float(t[s,task,'fp16']['latency_p95'])-1)*100,1) for s,r in zip(SYSTEMS,rec))
            else:
                if len({int(r['growth_bytes']) for r in rec})!=1:raise ValueError('Growth differs')
                extra=f(int(rec[0]['growth_bytes'])/1024,2)
            data.append(['Pages' if task=='arxivqa' else 'Images',NAMES[m],*vals,extra])
    table('P50 / P95 in ms    |    Last column gives the P95 change from FP16 in system order' if is3 else
          'Items per second / median service in ms    |    Last column gives the common batch growth',
          ['Track','Format','2050 strict','3050 strict','4050 secondary','Change (%)' if is3 else 'Growth (KiB)'],
          [9,14,18,18,19,22],data,2,breaks=(7,))
    if is3:
        foot('Ticks mark P50 and symbols mark P95. Each process scored 32 seeded queries four times after three warm-ups. CPU control scoring is excluded.',
             'Document E1 used 500 pages per task. E3 used 128 ArxivQA pages. Their quality and latency values describe different gallery sizes.')
    else:
        foot('Each job adds eight pages to 128 or 32 images to 128. Batch rates include encoding, compression and durable commits. Scales differ by track.',
             'Service starts after dequeue. Storage growth includes index metadata. Small throughput differences need independently repeated batches.')
def effects(queue=False):
    if queue:
        header(7,'E5   /   Paired differences','Dispatch waits account for most added mean time',
            'In the 350 ms burst, the queue contribution exceeded half the mean increase for every format on each system.')
    else:
        header(6,'E5   /   Search during insertion','Merging lowers mixed P95, but the burst still delays queries',
            'Four independent blocks per system. The same 30 queries arrive every 200 ms. Mixed runs add five pages to 128.')
    t=lookup('concurrency','method','mode')
    data=[]
    for j,s in enumerate(SYSTEMS):
        for m in MIX:
            r=t[s,m,'high']
            low=t[s,m,'low']
            if queue:
                values=[f(r[k],1) for k in ('mean_delta_mean','mean_delta_queue','mean_delta_encoder_wait','mean_delta_insert_service_p50','mean_delta_p95')]
                values+=['['+f(r['delta_p95_lo'],0)+', '+f(r['delta_p95_hi'],0)+']']
            else:
                values=[f(r['mean_solo_p95'],1),f(low['mean_mixed_p95'],1),f(r['mean_mixed_p95'],1),
                        f(r['min_p95'],0)+' - '+f(r['max_p95'],0),f(r['mixed_qps']),f(r['mean_done_by_6s'])]
            data.append([LABELS[j],NAMES[m],*values])
    if queue:
        table('350 ms burst minus matched controls in ms    /    Paired differences across four blocks',
            ['System','Format','Mean','Queue','Encoder wait','Insert P50','Query P95','95% interval for P95 change'],
            [17,12,9,9,12,10,11,22],data,2,breaks=(4,8),secondary=range(8,12),fontsize=8.7)
        foot('Diamonds include other service changes, which can offset waits. Insert P50 uses rate-matched ingestion alone. Queries use the solo control.',
             'Intervals use 10,000 resamples of four whole blocks. They describe pilot variability. They cannot establish stable tails or service guarantees.')
    else:
        table('Mean run P95 in ms    /    Range, queries per second and completions by six seconds refer to the 350 ms burst',
            ['System','Format','Solo','1,200 ms','350 ms','350 ms range','QPS','Done / 30'],
            [18,13,10,12,11,16,9,11],data,2,breaks=(4,8),secondary=range(8,12))
        foot('Marks show means and whiskers show observed ranges of four run P95s. The 350 ms burst ends at 1.4 s. The 1,200 ms burst ends at 4.8 s.',
             'QPS divides 30 by the time to last completion and can exceed five for a finite schedule. All requests eventually completed.')
if __name__=='__main__':
    opening()
    quality()
    memory()
    speed('E3')
    speed('E4')
    effects()
    effects(True)
    c.save()
    reader=PdfReader(buf)
    writer=PdfWriter()
    writer.add_metadata({'/Title':'Embedding compression across three laptop systems | Phase 7A.1'})
    for i,page in enumerate(reader.pages):
        if i:
            art=PdfReader(ROOT/'figures'/(FILES[i-1]+'.pdf')).pages[0]
            factor=750/float(art.mediabox.width)
            page.merge_transformed_page(art,Transformation().scale(factor).translate(46,282))
        writer.add_page(page)
    writer.write(ROOT/'Cross_hardware_figures.pdf')
