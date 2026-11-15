import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
plt.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42,"font.family":"DejaVu Sans"})
INK="#1F2933"; MUTE="#6B7480"; LINE="#9AA3AD"; GL="#F2F2F2"; ARW="#5F6873"
BLUE="#3C78D8"; BLUEL="#C9DAF8"; BLUET="#1155CC"; R="#CC0000"; RL="#F4CCCC"; RT="#E06666"; G="#38761D"; GL2="#D9EAD3"; GT="#274E13"; GN="#7BB661"
W,H=7.0,2.4; YM=100*H/W
F=1.3; SY=YM/(100*2.0/7.0)
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,YM); ax.axis("off")
def box(x,y,w,h,fc,ec,lw=.9,r=1.1,z=2): ax.add_patch(FancyBboxPatch((x,y*SY),w,h*SY,boxstyle=f"round,pad=0,rounding_size={r}",fc=fc,ec=ec,lw=lw,zorder=z))
def tx(x,y,s,fs=6.3,c=INK,ha="center",va="center",w="normal",st="normal",z=6): return ax.text(x,y*SY,s,fontsize=fs*F,color=c,ha=ha,va=va,fontweight=w,fontstyle=st,zorder=z)
def arr(p,q,c=ARW,lw=.75,ls="-",z=4,hl=2.4,hw=1.4): ax.add_patch(FancyArrowPatch((p[0],p[1]*SY),(q[0],q[1]*SY),arrowstyle=f"-|>,head_length={hl},head_width={hw}",color=c,lw=lw,linestyle=ls,zorder=z,shrinkA=0,shrinkB=0))
yc=15.1
# training
box(21.5,23.4,50.0,4.7,GL,INK,lw=1.1,r=1.0)
tx(46.5,26.75,"Supervised training on unfamiliar data",6.6,w="bold"); tx(46.5,24.75,"Swap, new domains: needs labels",5.8)
arr((31.8,23.4),(31.8,18.6),ls=(0,(2.4,2))); arr((64.0,23.4),(64.0,18.6),ls=(0,(2.4,2)))
tx(32.6,21.0,"update",5.0,MUTE,ha="left",st="italic"); tx(64.8,21.0,"update",5.0,MUTE,ha="left",st="italic")
# passage
box(.6,10.7,21.4,9.0,"white",LINE,lw=.7,r=1.2)
tx(2.0,18.2,"Passage (corrected):",5.4,MUTE,ha="left")
tx(2.0,16.1,"The new design idea of",5.5,ha="left"); tx(2.0,14.3,"15/06/2021 is by",5.5,ha="left"); tx(2.0,12.3,"Ilse Varga-Nakamura",5.7,GN,ha="left",w="bold")
# compressor, reader
box(25.0,11.8,13.6,6.6,"white",INK,lw=1.2,r=1.1); tx(31.8,15.1,"Compressor",6.5,w="bold")
box(57.7,11.8,12.6,6.6,"white",INK,lw=1.2,r=1.1); tx(64.0,15.1,"Reader",6.5,w="bold")
arr((22.0,yc),(25.0,yc))
tw,th,g=.92,4.5,.72; x0=41.0
cols=["#ABABAB","#6D9EEB","#A4C2F4","#EDEDED","#CFE2F3","#EDEDED","#999999","#6D9EEB"]
for i,c in enumerate(cols): ax.add_patch(Rectangle((x0+i*(tw+g),(yc-th/2)*SY),tw,th*SY,fc=c,ec="none",zorder=5))
xe=x0+8*tw+7*g; xm=(x0+xe)/2
tx(xm,yc+3.5,"stored vectors $z$",5.7)
arr((38.6,yc),(x0-.3,yc)); arr((xe+.3,yc),(57.7,yc))
# refinement
box(18.2,.6,37.6,9.0,BLUEL,INK,lw=1.2,r=1.1,z=1)
tx(19.9,7.9,"Test-time refinement",6.5,BLUE,ha="left",w="bold")
tx(19.9,5.9,r"$K$ Adam steps, no labels,",5.4,ha="left"); tx(19.9,4.2,"compressor and reader frozen",5.4,ha="left")
tx(19.9,2.1,"used alone, or on top of any amount of training",5.4,BLUET,ha="left")
arr((xm-1.4,yc-th/2-.15),(xm-1.4,9.6),BLUE,lw=1.3,hl=2.6,hw=1.6); arr((xm+1.4,9.6),(xm+1.4,yc-th/2-.15),BLUE,lw=1.3,hl=2.6,hw=1.6)
tx(xm+2.4,11.2,"update $z$ only",5.0,BLUE,ha="left",st="italic")
# question
box(56.6,1.1,19.0,6.8,"white",LINE,lw=.7,r=1.2)
tx(57.7,6.4,"Question:",5.0,MUTE,ha="left"); tx(57.7,4.4,"Who had the new design",5.2,ha="left"); tx(57.7,2.7,"idea on 15/06/2021?",5.2,ha="left")
arr((64.0,7.9),(64.0,11.8))
# answers
tx(76.8,27.5,"Before adaptation",5.3,MUTE,ha="left")
def ans(y,fc,ec,c,a,b):
    box(76.4,y,23.0,5.3,fc,ec,lw=.7,r=.9); tx(77.6,y+3.65,a,5.7,c,ha="left",w="bold"); tx(77.6,y+1.45,b,4.8,MUTE,ha="left")
ans(20.9,RL,R,RT,"Ilse Vargo-Nakamura","near miss"); ans(14.9,RL,R,RT,"Thandiwe Okonkwo-Ruiz","from memory")
tx(76.8,12.9,"After adaptation",5.3,MUTE,ha="left")
ans(6.4,GL2,G,GT,"Ilse Varga-Nakamura","correct")
arr((70.3,yc+.4),(76.4,23.5),R,lw=.8); arr((70.3,yc),(76.4,17.5),R,lw=.8); arr((70.3,yc-.4),(76.4,9.0),G,lw=.8)
fig.savefig("paper_aaai_frontier/figs/overview.pdf"); fig.savefig("paper_aaai_frontier/figs/overview.png",dpi=220)
