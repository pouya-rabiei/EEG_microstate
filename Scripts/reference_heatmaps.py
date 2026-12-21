"""Regenerate editable Run 1 five-state heatmaps with signed t and z statistics."""
from pathlib import Path
from lxml import etree as et
import matplotlib as mpl
from matplotlib.colors import to_hex
import pandas as pd
import numpy as np
from PIL import Image, ImageFont
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess, shutil, json
from config import ROOT
data=ROOT/'Results'/'Run_1'
out=ROOT/'Figures'/'Main_SVG'
out.mkdir(exist_ok=True)
ns='http://www.w3.org/2000/svg'
states=list('ABCDE')
pain=['eOP','nCBP','CBPCE','CBPOE']
pairs=[p+'_vs_'+p+'-MC' for p in pain]
contrasts=[b+'_minus_'+a+'_difference' for i,a in enumerate(pain) for b in pain[i+1:]]
def label(x):
    return x.replace('CBPCE','CBPEC').replace('CBPOE','CBPEO').replace('_vs_',' vs ').replace('_minus_',' − ').replace('_difference','')
metrics=['GEV (proportion)','Mean Duration (ms)','Occurrence (per s)','Time Coverage (%)']
names=['GEV','Mean duration','Occurrence','Time coverage']
class Figure:
 def __init__(self,n,w,h):
    self.n=n
    self.root=et.Element('{'+ns+'}svg',nsmap={None:ns},width=str(w),height=str(h),viewBox=f'0 0 {w} {h}')
    self.defs=et.SubElement(self.root,'defs')
    self.path=out/f'Fig{n}.svg'
    self.cmap=mpl.colormaps['RdBu_r' if n==3 else 'BrBG_r']
    self.rect(self.root,0,0,w,h,'white')
    self.records=[]
 def group(self,parent,key):
    return et.SubElement(parent,'g',id=key)
 def rect(self,parent,x,y,w,h,color,stroke='none',lw=0):
    return et.SubElement(parent,'rect',{'x':str(x),'y':str(y),'width':str(w),'height':str(h),
            'fill':color,'stroke':stroke,'stroke-width':str(lw)})
 def text(self,parent,x,y,txt,fs=17,bold=False,co='#222222',angle=0,anchor='middle'):
    tag=et.SubElement(parent,'text',{'x':str(x),'y':str(round(y+.345*fs,3)),
        'font-family':'Arial, Helvetica, sans-serif','font-size':str(fs),
        'font-weight':'700' if bold else '400','fill':co,'text-anchor':anchor})
    if angle:tag.set('transform',f'rotate({angle} {x} {y})')
    tag.text=txt
    return tag
 def header(self,panel,y,title,fs):
    self.part='AB'[panel]
    self.panel=self.group(self.root,'Panel-'+self.part)
    self.limit=4 if panel else 6
    self.text(self.panel,40,y,'('+self.part+')',30,True,'black')
    self.text(self.panel,float(self.root.get('width'))/2,y,title,fs,True)
 def bar(self,x,y,h,w,fs):
    g=self.group(self.panel,'Scale-'+self.part)
    key='scaleGradient'+self.part
    grad=et.SubElement(self.defs,'linearGradient',id=key,x1='0%',x2='0%',y1='100%',y2='0%')
    for v in np.linspace(0,1,101):
        et.SubElement(grad,'stop',{'offset':f'{v:.2f}','stop-color':to_hex(self.cmap(v))})
    self.rect(g,x,y,w,h,'url(#'+key+')')
    limit=self.limit
    for v in range(-limit,limit+1,2 if limit==6 else 1):
        ty=y+h*(1-v/limit)/2
        self.rect(g,x+w,ty-.6,5,1.2,'#222')
        self.text(g,x+w+9,ty,str(v).replace('-','−'),fs,anchor='start')
    self.text(g,x+w+54,y+h/2,'t statistic' if self.part=='A' else 'Signed GEE z statistic',fs+2,angle=-90)
 def matrix(self,idx,x,y,cw,ch,title,ys,arr,q,number,titlefs,tickfs,ylab=None,showy=True):
    g=self.group(self.panel,f'map-{self.part}-{idx+1}')
    h=len(ys)*ch
    self.text(g,x+cw*2.5,y-19,title,titlefs,True)
    for j,state in enumerate(states):
        self.text(g,x+cw*(j+.5),y+h+13,state,tickfs,True)
    self.text(g,x+cw*2.5,y+h+37,'To' if self.n==3 else 'Microstate',tickfs+1)
    if ylab:
        self.text(g,ylab[0],y+h/2,ylab[1],tickfs+1,angle=-90)
    edge=self.group(g,f'cells-{self.part}-{idx+1}')
    for i,row in enumerate(ys):
        if showy:self.text(g,x-9,y+ch*(i+.5),row,tickfs,self.n==3,anchor='end')
        for j,s in enumerate(states):
            box=self.group(edge,f'cell-{self.part}-{idx+1}-{i+1}-{s}')
            v=arr[i,j];p=q[i,j]
            a,b=x+j*cw,y+i*ch
            if not np.isfinite(v):
                assert self.n==3 and i==j
                self.rect(box,a,b,cw,ch,'#e9e9e9','white',.95)
                self.text(box,a+cw/2,b+ch/2,'—',number,False,'#838383')
                continue
            assert 0<=p<=1
            rgb=self.cmap(float(np.clip(.5+.5*v/self.limit,0,1)))[:3]
            lin=[u/12.92 if u<=.04045 else ((u+.055)/1.055)**2.4 for u in rgb]
            lum=np.dot(lin,[.2126,.7152,.0722])
            fg='#ffffff' if lum<.179 else '#000000'
            self.rect(box,a,b,cw,ch,to_hex(rgb),'white',.95)
            sig='***' if p<.001 else '**' if p<.01 else '*' if p<.05 else ''
            val=f'{abs(v):.2f}'
            self.text(box,a+cw/2,b+ch*.52,val,number-1,True,fg)
            if sig:
                self.text(box,a+cw-4,b+ch*.20+(2.6 if ch<55 else 1.6),sig,number*1.18,True,fg,anchor='end')
            self.records.append((self.part,idx,i,j,val,sig))
    for (i,j),p in np.ndenumerate(q):
        if p<.05:self.rect(g,x+j*cw+.45,y+i*ch+.45,cw-.9,ch-.9,'none','#101010',2.0)
 def save(self):
    et.ElementTree(self.root).write(str(self.path),encoding='UTF-8',xml_declaration=True,pretty_print=True)
    svg=et.parse(str(self.path))
    ids=[s.get('id') for s in svg.iter() if s.get('id')]
    assert len(set(ids))==len(ids)
    assert len(self.records)==200
    assert not svg.findall('.//{*}image')
    for letter,k,i,j,val,sig in self.records:
        cell=svg.find(f'.//*[@id="cell-{letter}-{k+1}-{i+1}-{states[j]}"]')
        assert [t.text for t in cell.findall('{*}text')]==[val]+([sig] if sig else [])
    counts=[sum(bool(s) for l,k,i,j,v,s in self.records if l==part) for part in 'AB']
    print(self.path.name,counts,len(svg.findall('.//{*}text')),flush=True)
def read(name,n):
    t=pd.read_csv(data/(name+'.csv'))
    assert len(t)==n
    return t
def draw3():
    f=Figure(3,1330,1270)
    for b in [0,1]:
        f.header(b,[40,462][b],['Microstate transition probability differences between pain and control conditions','Across-pain-type differences in microstate transition probabilities'][b],25.5)
        t=read(['NHST_transition_probability_stats_pooled_k5','GEE_transition_across_pair_difference_contrasts'][b],[80,120][b])
        for k,key in enumerate([pairs,contrasts][b]):
            z=t[t[['Comparison','Contrast'][b]]==key]
            assert len(z)==20
            def m(col):return z.pivot(index='From',columns='To',values=col).loc[states,states].to_numpy()
            v=m(['t_value','z_value'][b])
            q=m(['p_corrected','p_FDR_within20'][b])
            if b:
                f.matrix(k,70+(k%3)*404,527+(k//3)*390,58,58,label(key),states,v,q,18.6,22,17,(24+(k%3)*404,'From'))
            else:
                f.matrix(k,65+295*k,114,49,49,label(key),states,v,q,16.5,21.5,17,(28,'From') if k==0 else None,k==0)
        if b:f.bar(1212,601,505,23,18)
        else:f.bar(1224,129,215,21,16)
    f.save()
def draw4():
    f=Figure(4,1600,900)
    for b in [0,1]:
        f.header(b,[32,452][b],['Temporal microstate differences between pain and matched control','Across-pain-type differences in temporal microstate metrics'][b],24.5)
        t=read(['NHST_temporal_posthoc','GEE_temporal_across_pair_difference_contrasts'][b],[80,120][b])
        if b:assert t.Scale.eq('Log').all()
        for k,key in enumerate([pairs,metrics][b]):
            if b:
                sel=t[t.Metric==key]
                rows=contrasts
                labs=[label(c) for c in rows]
            else:
                sel=t[t.Comparison==key]
                rows=metrics
                labs=['GEV','Mean duration (ms)','Occurrence (/s)','Time coverage (%)']
            def m(col):return sel.pivot(index=['Metric','Contrast'][b],columns='Microstate',values=col).loc[rows,states].to_numpy()
            v=m(['t_value','z_value'][b])
            q=m('p_corrected')
            ylab=(18,['Temporal metric','Difference-of-differences contrast'][b]) if k==0 else None
            f.matrix(k,187+335*k,[89,531][b],60, [62,50][b],names[k] if b else label(key),labs,v,q,19,22,16.3,ylab,k==0)
        f.bar(1511,[95,537][b],[236,288][b],20,17)
    f.save()
if __name__=='__main__':
    draw3()
    draw4()
