"""Draw the verified teaching model's shapes. No model training."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties
OUT=Path(__file__).resolve().parent
font_path=Path('/System/Library/Fonts/STHeiti Light.ttc')
font=FontProperties(fname=str(font_path)) if font_path.exists() else FontProperties(family='sans-serif')
plt.rcParams['svg.fonttype']='none'
BLUE='#e7f0ff'; RED='#ffe7e1'; GREEN='#e6f5ed'; PURPLE='#f0e9ff'; GRAY='#f0f2f5'
def setup(title,subtitle,height=12):
 global fig,ax
 fig=plt.figure(figsize=(15,height),facecolor='#f8faff')
 ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,100),ylim=(0,100));ax.axis('off')
 text(50,97,title,21)
 text(50,93.5,subtitle,10)
def text(x,y,s,size=12,color='#17304a',ha='center'):
 ax.text(x,y,s,fontproperties=font,fontsize=size,color=color,ha=ha,va='center',linespacing=1.5)
def box(x,y,w,h,s,fill=BLUE,size=12):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.25,rounding_size=0.7',fc=fill,ec='#a7b9ce',lw=1.2))
 text(x+w/2,y+h/2,s,size)
def arrow(x,y,a,b,color='#58718f'):
 ax.annotate('',xy=(a,b),xytext=(x,y),arrowprops=dict(arrowstyle='->',lw=1.6,color=color))
def line(points,color='#58718f'):
 ax.plot([p[0] for p in points],[p[1] for p in points],color=color,lw=1.4)
def save(name):
 fig.savefig(OUT/(name+'.png'),dpi=140)
 fig.savefig(OUT/(name+'.svg'))
 fig.savefig('/tmp/'+name+'-preview.png',dpi=65)
 plt.close(fig)

setup('01 / 总图：哪些数据真正进入 Transformer？','全部形状对应第 12 课实际前向实测；B=256，问题长度 P=5，回答上限 R=2，训练输入长度 T=6。')
ys=[81,69,57,45,33,21]
contents=[
'问题 IDs [256,5] + 采样回答 IDs [256,2]\n拼接 [256,7] → 去掉最后一列 → 输入 [256,6]',
'Embedding：Wembed [9,32]\n整数 IDs [256,6] → 浮点向量 X [256,6,32]',
'Transformer Block 0\n[256,6,32] → [256,6,32]　详见图 02',
'Transformer Block 1（独立的一套权重）\n[256,6,32] → [256,6,32]',
'最终 RMSNorm：可训练权重 [32]\n[256,6,32] → [256,6,32]',
'LM Head：Whead [9,32]，与 Wembed 是同一块参数\nH @ Whead.T → logits [256,6,9]']
for i,(y,s) in enumerate(zip(ys,contents)):
 box(4,y,57,8,s,GRAY if i==0 else BLUE)
 if i<len(ys)-1:arrow(32.5,y,32.5,ys[i+1]+8)
arrow(32.5,21,32.5,17)
box(4,7,57,10,'取位置 4、5 的输出：回答 logits [256,2,9]\nlog_softmax → gather 已采样 token → [256,2]\nmask → 逐句求和 → 奖励加权 → 平均为标量 loss',PURPLE,11)
box(66,66,30,23,'本课的小 Qwen3\n层数 L = 2\n隐藏维度 d = 32\nMLP 中间维度 f = 64\nQ heads = 4；KV heads = 2\n每头维度 h = 8；词表 V = 9\n实际参数量：18,912',GRAY,12)
box(66,40,30,21,'对照本地 Qwen3-0.6B\nL=28，d=1024，f=3072\nQ heads=16，KV heads=8\nh=128，V=151936\n例如 Wq 是 [2048,1024]\n不是所有投影输出都等于 d',GRAY,11)
box(66,12,30,22,'蓝色 = 含可训练权重\n紫色 = loss 的计算\n本图是采样后的再次前向\n没有使用 KV cache\n模型结构中没有额外 RL 层\n右列仅对照，未训练 0.6B',GREEN,11)
text(50,3,'重要：屏蔽 prompt 的输出 loss，不等于冻结 prompt 的 Embedding；回答仍通过注意力依赖前文。',11)
save('01-overview')

setup('02 / 展开一个 Transformer Block：Attention + MLP','2 个 Block 形状相同，但权重独立。下面是 Block 0；本图前向不使用 KV cache。',18)
box(30,85,40,5,'输入 X [256,6,32]',GRAY)
arrow(50,85,50,82)
box(30,77,40,5,'RMSNorm γ [32] → Xn [256,6,32]')
arrow(50,77,50,74.5)
line([(14,74.5),(86,74.5)]);line([(50,77),(50,74.5)])
for x in (16,50,84):arrow(x,74.5,x,72)
box(3,66,26,6,'Q = Xn @ Wq.T\nWq [32,32] → [256,6,32]',size=11)
box(37,66,26,6,'K = Xn @ Wk.T\nWk [16,32] → [256,6,16]',size=11)
box(71,66,26,6,'V = Xn @ Wv.T\nWv [16,32] → [256,6,16]',size=11)
for x in (16,50,84):arrow(x,66,x,64)
box(3,57,26,7,'reshape [256,6,4,8]\nQ RMSNorm γ [8]\ntranspose → [256,4,6,8]',size=11)
box(37,57,26,7,'reshape [256,6,2,8]\nK RMSNorm γ [8]\ntranspose → [256,2,6,8]',size=11)
box(71,57,26,7,'reshape [256,6,2,8]\ntranspose → [256,2,6,8]\nV 不做 RoPE / QK Norm',GRAY,11)
for x in (16,50,84):arrow(x,57,x,55)
box(3,49,26,6,'Q 加 RoPE，形状不变\n[256,4,6,8]',GREEN,11)
box(37,49,26,6,'K 加 RoPE，再重复 KV 头\n[256,2,6,8] → [256,4,6,8]',GREEN,10.5)
box(71,49,26,6,'GQA：每个 V 头重复 2 次\n[256,2,6,8] → [256,4,6,8]',GREEN,10.5)
text(50,47,'RoPE cos/sin [1,6,8]，广播到各批次和头；只旋转 Q/K，不增加可训练参数。',10)
line([(16,49),(16,45),(40,45)]);line([(50,49),(50,45)])
arrow(40,45,40,44)
arrow(50,45,50,44)
box(23,37,51,7,'Scores = Q @ K.T / √8 → [256,4,6,6]\n加因果 mask [256,1,6,6]（广播到 4 个头）\nsoftmax 最后一维 → Attention 概率 [256,4,6,6]',PURPLE,11)
arrow(48.5,37,48.5,35)
line([(84,49),(84,33),(74,33)]);arrow(76,33,74,33)
box(23,29,51,6,'Attention @ V → [256,4,6,8]\ntranspose + 合并头 → [256,6,32]',GRAY,11)
arrow(48.5,29,48.5,27)
box(23,22,51,5,'乘 Wo.T；Wo [32,32] → [256,6,32]',size=11)
arrow(48.5,22,48.5,20.5)
box(23,17,51,3.5,'加回输入 X → H [256,6,32]',GREEN,11)
line([(30,87.5),(1.2,87.5),(1.2,18.75),(22,18.75)]);arrow(20,18.75,23,18.75)
text(10,32,'残差 X\n不变形',10)
arrow(48.5,17,48.5,15.5)
box(23,12,51,3.5,'RMSNorm γ [32] → Hn [256,6,32]',size=11)
arrow(48.5,12,48.5,10.5)
box(23,5,51,5.5,'Wgate [64,32]：SiLU(Hn @ Wgate.T) → gate [256,6,64]\nWup [64,32]：Hn @ Wup.T → up [256,6,64]\ngate ⊙ up → [256,6,64]',size=10.5)
# The MLP continuation in a side panel leaves enough room for the residual.
arrow(74,7.75,78,7.75)
box(78,3,19,9.5,'乘 Wdown.T\nWdown [32,64]\n→ [256,6,32]\n加回 H\nBlock 输出 [256,6,32]',GREEN,10)
line([(74,18.75),(98.5,18.75),(98.5,1.5),(87.5,1.5)])
arrow(87.5,1.5,87.5,3)
text(50,1.8,'MLP 中间维度 64；回到 32 后才能与残差 H 相加。⊙ 是逐元素乘法。',9)
save('02-block')

setup('03 / 从 token 到 RL loss：移位、gather、mask','示例一行是实际正确序列；整批 B=256。采样结束后 token ID 固定，重新前向计算可求导的 log 概率。')
# token grids
labels=['位置','0','1','2','3','4','5','6']
rows=[['完整序列','BOS','2','+','2','=','4','EOS'],
      ['模型输入','BOS','2','+','2','=','4','不输入'],
      ['loss 目标','—','—','—','—','4','EOS','—']]
for row_i,row in enumerate([labels]+rows):
 y=86-row_i*6
 for col,t in enumerate(row):
  x=3+col*12
  box(x,y,11,4.8,t,PURPLE if row_i==3 and col in (5,6) else GRAY,10.5)
text(50,63,'位置 4 的输出预测“4”；位置 5 的输出预测 EOS。不能拿 token 自己位置的输出预测自己。',11)
ys=[51,38,25,12]
ss=['回答 logits [256,2,9]\nlog_softmax(dim=-1) → log p [256,2,9]',
    'gather(index = responses [256,2,1])\n先得到 [256,2,1] → squeeze → picked [256,2]',
    'picked × mask [256,2] → sum(dim=1)\nsequence_log_probs [256]',
    '奖励 R [256] − 固定基准 0.01 → A [256]\nloss = −mean(A × sequence_log_probs) → 标量 []']
for i,(y,s) in enumerate(zip(ys,ss)):
 box(3,y,58,9,s,PURPLE,12)
 if i<3:arrow(32,y,32,ys[i+1]+9)
box(66,40,31,20,'两种回答的 mask\n[4, EOS] → [1,1]\n[EOS, PAD] → [1,0]\nEOS 自己保留；EOS 后排除\n问题的输出位置不加入 loss\n不是把问题的梯度设为零',GREEN,11)
box(66,12,31,23,'为什么 log 概率求和？\nP(4,EOS|问题)\n= P(4|问题) × P(EOS|问题,4)\nlog P = log p1 + log p2\n每句先求和，再对 B 条取平均\n评分 R 不参与反向求导',GRAY,11)
text(50,5,'整句奖励 A 不需要与词表维度 V 对齐：它是该句生成 token 的统一系数；后续形状由计算图求导决定。',11)
save('03-loss')

setup('04 / 反向：标量 loss 如何变成同形状权重梯度？','下图为前向计算图的反向求导；不是另一个模型产生任意梯度后再强行匹配维度。')
box(3,79,42,10,'标量 loss []\n∂L/∂picked[b,t] = −A[b] × mask[b,t] / B\n得到 picked.grad [256,2]',RED,11)
arrow(24,79,24,75,'#c04435')
box(3,65,42,10,'gather + log_softmax 的反向\n回答 logits.grad [256,2,9]\nscatter 回全长 logits.grad [256,6,9]',RED,11)
arrow(24,65,24,61,'#c04435')
box(3,49,42,12,'LM Head → 最终 Norm → Block 1 → Block 0\n隐藏向量梯度 [256,6,32]\n分支梯度累加、残差传递、线性层链式求导\n一直回到 Embedding',RED,11)
arrow(24,49,24,45,'#c04435')
box(3,29,42,16,'共享权重需要合并两条贡献\nWembed / Whead 同一个 [9,32] 参数\n输出头路径给它一份梯度\n输入 Embedding 路径也给它一份梯度\n相加后仍是 [9,32]',GREEN,11)
box(3,11,42,13,'实际形状对照\nWq [32,32] → grad [32,32]\nWk [16,32] → grad [16,32]\nWgate [64,32] → grad [64,32]\nRMSNorm γ [32] → grad [32]',GRAY,11)
box(51,69,46,20,'放大：第一层 Q 投影\n前向 Q = Xn @ Wq.T\nXn 是归一化后的输入 [256,6,32]\n展平：Xflat [1536,32]，dQflat [1536,32]\nWq.grad = dQflat.T @ Xflat\n[32,1536] @ [1536,32] → [32,32]',BLUE,12)
arrow(45,54,49,54,'#c04435')
box(51,44,46,19,'为什么自然与 W 同形状？\nWq.grad[i,j] = ∂L / ∂Wq[i,j]\n1024 个参数元素，各自有一个偏导数\n原位置排好，就是 [32,32] 梯度矩阵\n实测：手算与 autograd 最大差值 = 0',PURPLE,12)
box(51,11,46,27,'实际更新一个元素 Wq[18,19]\n旧参数 = 0.0424291454\n梯度 = 0.0018377628；SGD lr = 0.05\n新参数 = 旧参数 − lr × 梯度\n= 0.0423372574\n\noptimizer.step() 修改原权重数值\n模型的层数、参数形状不变',GREEN,12)
text(50,4,'梯度热力图、逐层 .grad 形状、手算矩阵乘法、真实训练和权重重载：均可在 lesson.ipynb 中复现。',11)
save('04-backward')
