"""第12课结构图：一条长度5的问题的前向计算。"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties
out=Path(__file__).resolve().parent
font=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc')
fig,ax=plt.subplots(figsize=(17,14));fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(0,100),ylim=(0,100));ax.axis('off')
blue='#e4efff';green='#e7f5ec';gray='#f1f3f6';orange='#fff0de'
def text(x,y,t,size=12,color='#20374e'):
 ax.text(x,y,t,ha='center',va='center',fontproperties=font,fontsize=size,color=color,linespacing=1.5)
def box(x,y,w,h,t,color=blue,size=12):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.25',fc=color,ec='#91a6bc',lw=1.1));text(x+w/2,y+h/2,t,size)
def arrow(x,y,a,b,color='#526b86'):
 ax.annotate('',xy=(a,b),xytext=(x,y),arrowprops=dict(arrowstyle='->',lw=1.5,color=color))
def line(points,color='#526b86'):
 ax.plot(*zip(*points),color=color,lw=1.3)
text(50,97,'第 12 课的小 Qwen3：从 5 个 token 到下一个 token',23)
text(50,93.5,'2 层 Transformer  ·  隐藏维度 32  ·  词表 9  ·  共 18,912 个参数',13)
text(20,89,'整体结构',16)
text(69,89,'放大一个 Transformer 层',16)
left=[(79,7,'问题：<BOS> 2 + 2 =\nIDs = [[1, 3, 4, 3, 5]] → [1,5]',gray),
(68,7,'Embedding：按 ID 查表\n权重 [9,32] → 隐藏向量 [1,5,32]',blue),
(57,7,'Transformer 第 0 层\n[1,5,32] → [1,5,32]',blue),
(46,7,'Transformer 第 1 层\n[1,5,32] → [1,5,32]',blue),
(35,7,'最终 RMSNorm：权重 [32]\n[1,5,32] → [1,5,32]',blue),
(24,7,'LM Head：权重 [9,32]\n隐藏向量 @ 权重.T → logits [1,5,9]',blue),
(12,8,'取最后一个位置的 9 个分数 → [1,9]\nsoftmax → 9 个 token 的概率\n采样一个 token，接回问题继续生成',green)]
for i,(y,h,t,c) in enumerate(left):
 box(4,y,32,h,t,c,11.5)
 if i<len(left)-1: arrow(20,y,20,left[i+1][0]+left[i+1][1])
line([(4,71.5),(1.4,71.5),(1.4,27.5)]);arrow(1.4,27.5,4,27.5)
ax.text(0.8,49,'同一块权重：Embedding 与 LM Head 共享',rotation=90,ha='center',va='center',fontproperties=font,fontsize=10,color='#526b86')
arrow(36,60.5,42,60.5)
text(39,64,'展开',10)
box(48,80,43,6,'层输入 X [1,5,32]\nRMSNorm γ [32] → Xn [1,5,32]',blue,11)
arrow(69.5,80,69.5,77.5)
line([(49,77.5),(91,77.5)])
for x in (49,70,91):arrow(x,77.5,x,76)
box(40,65,18,11,'Q 投影\nWq [32,32]\n[1,5,32]\n分成 4 头 → [1,4,5,8]',blue,10)
box(61,65,18,11,'K 投影\nWk [16,32]\n[1,5,16]\n分成 2 头 → [1,2,5,8]',blue,10)
box(82,65,16,11,'V 投影\nWv [16,32]\n[1,5,16]\n2 头 → [1,2,5,8]',blue,10)
for x in (49,70,90):arrow(x,65,x,63)
box(40,57,18,6,'Q RMSNorm γ [8]\nRoPE 位置旋转\nQ → [1,4,5,8]',green,10)
box(61,57,18,6,'K RMSNorm γ [8] + RoPE\n重复 KV 头 2 次\nK → [1,4,5,8]',green,9.5)
box(82,57,16,6,'重复 KV 头 2 次\nV → [1,4,5,8]',green,10)
line([(49,57),(49,54),(59,54)]);arrow(59,54,59,52)
arrow(70,57,70,52)
box(48,43,34,9,'Attention\nQ @ K.T / √8 → [1,4,5,5]\n加因果 mask → softmax\n再乘 V → [1,4,5,8]',orange,11)
line([(90,57),(90,47.5)]);arrow(90,47.5,82,47.5)
arrow(65,43,65,41)
box(48,35,43,6,'合并 4 个头 → [1,5,32]\n输出投影 Wo [32,32] → [1,5,32]',blue,11)
arrow(69.5,35,69.5,33)
box(48,28,43,5,'加回 X → H [1,5,32]\nRMSNorm γ [32] → Hn [1,5,32]',green,11)
line([(48,83),(38,83),(38,30.5)]);arrow(38,30.5,48,30.5)
text(42.5,40,'残差 X',9)
arrow(69.5,28,69.5,26)
box(48,16,43,10,'MLP：先扩展到 64 维，再回到 32 维\nSiLU(Hn @ Wgate.T) → [1,5,64]；Wgate [64,32]\nHn @ Wup.T → [1,5,64]；Wup [64,32]\n两路逐元素相乘，再乘 Wdown.T [64,32]\n得到 [1,5,32]；Wdown 权重形状 [32,64]',blue,10)
arrow(69.5,16,69.5,14)
box(48,9,43,5,'加回 H → 本层输出 [1,5,32]\n进入下一层（结构相同，各有自己的权重）',green,10.5)
line([(91,30.5),(97,30.5),(97,11.5)]);arrow(97,11.5,91,11.5)
text(94,20,'残差 H',9)
text(50,5,'形状读法：[批量, 位置数, 特征维度]；分头后：[批量, 头数, 位置数, 每头维度]。',11)
text(50,2.3,'9 个 token：<PAD>、<BOS>、<EOS>、2、+、=、3、4、5。此处画的是读入问题、预测第一个回答 token。',11)
fig.savefig(out/'tiny-model.png',dpi=160)
fig.savefig(out/'tiny-model.svg')
p=out/'tiny-model.svg';p.write_text('\n'.join(v.rstrip() for v in p.read_text().splitlines())+'\n')
fig.savefig('/tmp/tiny-model-preview.png',dpi=65)
