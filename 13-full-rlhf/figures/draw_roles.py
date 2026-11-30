from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties
root=Path(__file__).resolve().parent;root.mkdir(exist_ok=True)
f=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc')
fig,ax=plt.subplots(figsize=(15,11));fig.subplots_adjust(0,0,1,1);ax.set(xlim=(0,100),ylim=(0,100));ax.axis('off')
def txt(x,y,t,s=12,c='#203449'):
 ax.text(x,y,t,ha='center',va='center',fontproperties=f,fontsize=s,color=c,linespacing=1.6)
def box(x,y,w,h,t,color):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3',fc=color,ec='#8094aa'));txt(x+w/2,y+h/2,t)
def arrow(points,color='#607489',style='-'):
 for a,b in zip(points[:-2],points[1:-1]):ax.plot([a[0],b[0]],[a[1],b[1]],color=color,ls=style,lw=1.6)
 ax.annotate('',xy=points[-1],xytext=points[-2],arrowprops=dict(arrowstyle='->',color=color,lw=1.6,linestyle=style))
txt(50,96,'第 13 课：四个模型如何配合完成 PPO？',22)
txt(50,91.5,'以下是 PPO 阶段：SFT 和偏好奖励模型训练已经完成。四个角色各自拥有独立的 Transformer。',11)
box(3,68,21,18,'Actor 回答模型\n问题 [B,2]\nTransformer + LM Head\n回答分布 [B,4]\nPPO 中更新', '#deedff')
box(28,68,21,18,'Reward 奖励模型\n问题+回答 [B,3]\nTransformer + 评分头\n评分 [B]\nPPO 中冻结', '#eeeeef')
box(53,68,21,18,'Reference 参考模型\n问题 [B,2]\nSFT Actor 的冻结副本\n参考分布 [B,4]\nPPO 中冻结', '#eeeeef')
box(78,68,19,18,'Critic 价值模型\n问题 [B,2]\nTransformer + 价值头\n价值预测 V [B]\nPPO 中更新', '#deedff')
arrow([(13.5,68),(13.5,61)])
box(3,51,21,10,'采样回答 a [B]\n保存 old_logp [B]\n本轮多次更新时固定', '#f4f7fa')
arrow([(24,56),(26,56),(26,89),(38.5,89),(38.5,86)])
txt(38,90,'问题 + 采样回答',9)
arrow([(38.5,68),(38.5,46)])
arrow([(63.5,68),(63.5,59),(52,59),(52,46)])
txt(58,62,'取相同回答的 ref_logp',9)
arrow([(24,53),(30,53),(30,46)])
box(28,35,43,11,'训练回报 R [B]\n= tanh(RM 评分) − β × (old_logp − ref_logp)\nReference 提供偏离约束；RM 提供偏好信号', '#eee6ff')
arrow([(49.5,35),(49.5,29)])
box(32,21,35,8,'优势 A [B] = R − V_old\n本课一步终止，所以 return = R', '#eee6ff')
arrow([(87.5,68),(87.5,25),(67,25)])
txt(78,27.5,'采样时的 V_old',9)
box(3,7,25,10,'Actor 的 PPO loss\nratio = exp(logp_current − old_logp)\nratio、A → PPO-Clip', '#ffe7df')
arrow([(32,25),(15.5,25),(15.5,17)])
arrow([(5,51),(5,19),(10,19),(10,17)])
box(74,7,23,10,'Critic 的 value loss\n½ × mean((V_current − R)²)\n学习预测回报', '#ffe7df')
arrow([(71,39),(98.5,39),(98.5,19),(85.5,19),(85.5,17)])
arrow([(3,12),(1,12),(1,77),(3,77)],'#c54836','--')
arrow([(97,12),(99.5,12),(99.5,77),(97,77)],'#c54836','--')
txt(49,12,'红色虚线：backward + optimizer.step\n只更新对应模型的原权重\nActor 不增加“RL 层”',11,'#b13b2c')
txt(50,3,'old_logp：本轮采样时的 Actor 概率；Reference：整个 PPO 阶段固定的 SFT 副本。两者不同。',11)
fig.savefig(root/'four-models.png',dpi=150)
fig.savefig(root/'four-models.svg')
svg = root/'four-models.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
fig.savefig('/tmp/roles-preview.png',dpi=70)
