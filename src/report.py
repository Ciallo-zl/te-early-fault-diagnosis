"""Build the course report from the frozen experiment tables, with editable Word tables."""
from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.oxml import OxmlElement as O
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
import pandas as pd
from pathlib import Path
import json
doc=Document();sec=doc.sections[0]
sec.page_width=Cm(21);sec.page_height=Cm(29.7)
sec.left_margin=sec.right_margin=Cm(2.12);sec.top_margin=Cm(2.05);sec.bottom_margin=Cm(2.05)
sec.header_distance=Cm(1.03);sec.footer_distance=Cm(1.05)
navy='153751';teal='00756F';ink='1F2934';gray='465E71'
def fmt(r,size=11.5,b=False,color=ink,cn=None,font='Times New Roman'):
    r.font.name=font;r.font.size=Pt(size);r.bold=b;r.font.color.rgb=RGBColor.from_string(color)
    r._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),cn or ('微软雅黑' if b else '宋体'))
    return r
def para(txt='',sz=11.5,b=False,color=ink,sp=19,after=5,align=3,style='Normal',before=0):
    p=doc.add_paragraph(style=style)
    p.alignment=align;f=p.paragraph_format
    f.line_spacing=Pt(sp);f.space_after=Pt(after);f.space_before=Pt(before)
    f.widow_control=True
    if txt:fmt(p.add_run(txt),sz,b,color)
    return p
for name in ('Normal','Heading 1','Heading 2','Title','Caption'):
    s=doc.styles[name];s.font.name='Times New Roman';s.font.size=Pt(11.5);s.font.italic=False
    r=s.element.get_or_add_rPr().rFonts;r.set(qn('w:eastAsia'),'宋体')
    for k in list(r.attrib):
        if 'theme' in k.lower():del r.attrib[k]
    for k in s.element.xpath('./w:pPr/w:pBdr'):k.getparent().remove(k)
head=sec.header.paragraphs[0];head.style='Normal'
head.paragraph_format.tab_stops.add_tab_stop(Cm(16.7),2)
fmt(head.add_run('北京化工大学    机器学习实验课程报告'),9,True,navy)
fmt(head.add_run('\tTENNESSEE EASTMAN     /     FAULT DIAGNOSIS'),8.5,True,teal)
foot=sec.footer.paragraphs[0];foot.style='Normal';foot.paragraph_format.tab_stops.add_tab_stop(Cm(16.7),2)
fmt(foot.add_run('张龙    2024040280    智能2401'),9,False,gray)
fmt(foot.add_run('\t'),9);el=O('w:fldSimple');el.set(qn('w:instr'),'PAGE');foot._p.append(el)
def section(label):
    p=para(label,16,True,navy,29,9,0,'Heading 1')
    p.paragraph_format.page_break_before=True
def sub(label):para(label,12.5,True,teal,22,4,0,'Heading 2',5)
def note(txt):para(txt,10,False,gray,15,5,0)
def eq(txt):para(txt,12,True,navy,20,6,1)
def cap(txt):para(txt,10,True,navy,16,5,1,'Caption')
def fig(name,caption,w=16.3):
    p=para(align=1,after=1);p.paragraph_format.line_spacing=1.0
    p.add_run().add_picture('figures/'+name+'.png',width=Cm(w));p.paragraph_format.keep_with_next=True
    cap(caption)
def tab(header,rows,widths,highlight=(),left=(0,),fs=10.5):
    t=doc.add_table(rows=0,cols=len(widths));t.autofit=False;t.alignment=1
    for col,w in zip(t.columns,widths):col.width=Cm(w)
    for i,row in enumerate([header]+rows):
        tr=t.add_row()
        tr._tr.get_or_add_trPr().append(O('w:cantSplit'))
        if not i:tr._tr.get_or_add_trPr().append(O('w:tblHeader'))
        for j,(cell,s,w) in enumerate(zip(tr.cells,row,widths)):
            cell.width=Cm(w);cell.vertical_alignment=1
            shade=O('w:shd');shade.set(qn('w:fill'),navy if not i else ('DCF2ED' if i in highlight else ('F0F4F7' if i%2 else 'F9FAFB')));cell._tc.get_or_add_tcPr().append(shade)
            p=cell.paragraphs[0];p.alignment=0 if j in left else 2
            pf=p.paragraph_format;pf.line_spacing=Pt(15);pf.space_before=Pt(2.5);pf.space_after=Pt(2.5)
            fmt(p.add_run(str(s)),fs,not i or i in highlight,'FFFFFF' if not i else (navy if i in highlight else ink))
    return t
def link(p,txt,url):
    h=O('w:hyperlink');h.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    r=fmt(p.add_run(txt),10.5,False,teal);h.append(r._r);p._p.append(h)
def ref(txt,title,url,suffix):
    p=para(txt,10.5,False,ink,16,6,0)
    link(p,title,url);fmt(p.add_run(suffix),10.5)
def pct(x):return f'{x*100:.2f}'
res=Path('results')
sm=pd.read_csv(res/'summary.csv').set_index('model')
mm=pd.read_csv(res/'metrics.csv').groupby(['model','h']).mean(numeric_only=True)
rules=pd.read_csv(res/'rules.csv').groupby('rule').mean(numeric_only=True)
cf=pd.read_csv(res/'interaction.csv').query("reference=='D'").set_index('h')
doc.core_properties.author='张龙';doc.core_properties.title='故障发生后，需要观察多久？基于 Tennessee Eastman 过程的早期工况分类'
para('故障发生后，需要观察多久？',21,True,navy,35,2,1,'Title')
para('基于 Tennessee Eastman 过程的早期工况分类与延迟决策',14,True,navy,26,4,1)
para('张龙　　学号 2024040280　　智能2401',11,False,gray,20,11,1)
sub('摘　要')
para('化工过程发生扰动时，部分故障在最初几次采样中留下完全相同的记录。本文以 Tennessee Eastman（TE）过程的正常工况和 20 类故障为对象，研究两个问题。给定观测时长，多少错误来自输入本身无法区分？如果可以推迟一部分判断，怎样分配观测时间？')
para('在 500 组共 10,500 条留出轨迹上，注入后 15 分钟的相同输入将确定性分类器的样本内准确率限制在 70.68% 以内。到 60 分钟，该上限升至 89.77%。同一卷积网络加入故障前参照和一阶差分后，五次训练的平均宏 F1 从 66.61% 提高到 70.00%，配对增量为 3.39 个百分点，95% 区间为 [2.80, 3.95]。到 120 和 240 分钟，保留参照反而降低了宏 F1。')
para('探索性实验让低置信度样本延至 120 分钟再判，其余样本在 30 分钟输出。平均观测 57.97 分钟，宏 F1 为 73.93%。该策略的正常类召回率仅为 14.28%。这些结果适用于已知注入时刻的仿真分类，尚不足以支持连续报警。')
repository='https://github.com/Ciallo-zl/te-early-fault-diagnosis'
p=para('实验代码、数据与结果见 GitHub 仓库 ',10.5,False,ink,17,5,0)
link(p,repository,repository)
fmt(p.add_run('。'),10.5,False,ink)
note('关键词　工业过程监测　　早期分类　　时间序列　　卷积神经网络　　延迟决策')
fig('01_error','图 1　观测时间与分类误差。深色柱段为相同记录强制产生的最低错误比例。')
note('图中 A 表示相对故障前均值的偏移，D 表示相邻采样点之差。两种信息均加入原始序列。右图浅色部分是实测错误率与最低错误率之差，不能据此断言这部分错误都能消除。')
section('1　研究问题与实验设计')
sub('1.1　从过程监测到限时分类')
para('Downs 和 Vogel 提出的 TE 基准描述了一个多变量、带反馈控制的化工过程 [1]。对同一扰动，测量量和操纵量的变化可能先后出现。Gao 等用多时间尺度卷积提取过程动态特征 [2]。早期时间序列分类研究进一步把错判和推迟决策视为两种成本 [3]。本实验固定每次可以看到的采样点数，比较传感器记录何时出现差异，以及模型何时能利用这些差异。')
para('任务包含正常类 0 和故障类 1 至 20。已知仿真注入边界，正常轨迹取同样的时间位置。模型只输出一次工况标签。实际系统仍需独立确定何时启动诊断，本文没有评估这个环节。')
sub('1.2　按仿真批次隔离数据')
para('使用 Rieth 等发布的 TE 扩展数据 [4] 的 Parquet 镜像 [5]。四张表共 15,330,000 行。每 3 分钟采样一次，包含 41 个测量量和 11 个操纵量。逐行检查工况、批次和采样序号的组合，确认每个预期位置恰好出现一次，保留的 52 通道均为有限数。')
cap('表 1　训练、验证和测试数据的来源与切片（采样序号从 1 开始）')
tab(['用途','原始分区','批次数','轨迹数','注入前','注入后'],[
['训练','Training','400','8,400','1–20','21–100'],['验证','Training','100','2,100','1–20','21–100'],['测试','Testing','500','10,500','141–160','161–240']],[2.1,3.1,2.1,2.7,2.9,3.4])
note('每个批次包含 21 条轨迹。原始训练和测试序列分别长 500 和 960 点。表中列出实验实际保留的区间，测试中的相同批号属于另一个来源分区。')
para('同一分区、同一批号的 21 条轨迹在注入前 20 点完全相同。将原训练批号按随机种子 2026 打乱，前 400 个用于训练，其余用于验证。三部分分别只有 400、100、500 种不同的历史记录，跨集合重复数为零。批号、工况号和采样序号均不进入特征。')
sub('1.3　指标与不确定性')
para('主要终点是注入后 60 分钟的宏 F1。每类先由精确率 P 和召回率 R 计算 2PR/(P+R)，分母为零时记零，再对 21 类等权平均。各类样本数相同，宏召回率与准确率相等。')
para('测试批次按组有放回抽样 2,000 次，每次抽 500 组并保留组内全部工况。每对方法使用相同抽样索引，逐种子重算指标后再取均值，以 2.5% 和 97.5% 分位数构造区间。区间反映给定训练结果下的批次变动，随机初始化的影响另报样本标准差。')
section('2　经典学习方法与无监督对照')
sub('2.1　统一输入与模型选择')
para('以 400 条正常训练轨迹的 100 个点估计各通道均值和标准差。对注入后的前 h 点逐通道取均值和总体标准差，得到 104 维向量。应用反双曲正弦函数压缩极值，再用训练向量估计每列的中心和尺度。所有方法共享同一划分。')
para('决策树按基尼不纯度递归分裂。随机森林与极端随机树各集成 160 棵树。K 近邻按欧氏距离取 5 个邻居等权投票。逻辑回归采用多项逻辑模型与 L2 正则化，支持向量机采用径向基核，二者初始 C 均为 1。K-Means 以 21 个簇、15 次初始化最小化簇内平方距离。')
para('聚类拟合不读取标签。为计算分类指标，只在训练集上用匈牙利算法建立簇与类别的一一映射，随后固定映射。测试集调整兰德指数为 0.3074，归一化互信息为 0.4837，两者都不需要对齐簇编号。')
cap('表 2　60 分钟经典方法比较（%，右侧四列为留出测试结果）')
keys=['DT','KNN','RF','ET','SVM','LR','KM']
tab(['方法','验证 F1','准确率','宏精确率','宏召回率','宏 F1'],[[name]+[pct(sm.loc[k,j]) for j in ['val','accuracy','precision','recall','f1']] for k,name in zip(keys,['决策树 DT','K 近邻 KNN','随机森林 RF','极端随机树 ET','支持向量机 SVM','逻辑回归 LR','K-Means'])],[4.2,2.4,2.4,2.7,2.7,2.1],(6,))
note('验证 F1 均指宏 F1。经典方法的随机种子固定为 11。K-Means 单列为无监督对照，不参与有监督模型选择。')
fig('02_learning','图 2　训练批次数与准确率。蓝线为训练集，橙线为验证集。每个点重新拟合。',15.8)
note('决策树在 400 批时的训练与验证准确率相差 26.29 个百分点。KNN 的训练准确率较低，训练查询会包含自身和同批次的近邻，且近邻可能具有冲突标签。图中未将该现象归因于单一因素。')
section('3　模型优化与可复现的消融设计')
sub('3.1　验证集上的最优参数能否迁移？')
para('逻辑回归在六个有监督基线中验证宏 F1 最高。保留原配置，比较四套特征和三个正则化强度。相对偏移取注入后均值减历史均值。动态特征包括后半段与前半段的均值差、一阶差分的标准差、最大绝对差分及相邻读数相等的比例。')
cap('表 3　逻辑回归的完整验证网格（宏 F1，%）')
search=pd.read_csv(res/'search.csv').query("model=='LR'").drop_duplicates(['features','config']).set_index(['features','config'])
tab(['输入向量','维度','C = 0.1','C = 1','C = 10'],[[name,n]+[pct(search.loc[(k,i),'val_macro_f1']) for i in [1,0,2]] for k,n,name in [('MS',104,'均值与标准差'),('ref',156,'加入相对偏移'),('dyn',312,'加入动态特征'),('full',364,'同时加入两者')]],[5.8,2,2.9,2.9,2.9],(1,))
para('最优配置保留 104 维输入，将 C 从 1 降至 0.1。验证宏 F1 提高 1.24 个百分点，测试宏 F1 却由 61.32% 降至 61.05%。配对差为 −0.26 个百分点，95% 区间为 [−0.67, 0.16]。测试结果未显示稳定收益。后续仍沿用验证集选出的参数。',before=6)
sub('3.2　固定网络容量，改变输入信息')
para('记 zₜ 为注入后第 t 个标准化向量，b 为注入前 20 个标准化向量的均值。A 表示相对于本批历史水平的变化，D 表示相邻时刻的增量。首点差分设为零，避免仅差分组接触注入前的数据。')
eq('Aₜ = zₜ − b　　　 Dₜ = zₜ − zₜ₋₁　(t ≥ 2)　　　 D₁ = 0')
para('沿通道拼接 z、A、D 后逐元素取 asinh。待移除的分支以零填充，保证所有网络都接收 156 通道，参数总数同为 136,821。基础 CNN 只保留 z。错配对照将同一集合内的批次参照循环移动一位，从头训练，用来检查任意一段历史是否也能带来同等效果。')
para('三层一维卷积各输出 96 通道，核宽依次为 5、3、3，步长为 1，等长补零。每层后接批归一化和 GELU。时间维均值、最大值、标准差拼成 288 维表示，经 0.2 的 Dropout 与线性层输出 21 个分数。网络只对截取好的前缀做卷积，无法看到决策时刻之后的观测。')
note('训练使用交叉熵和 AdamW，批量 256，权重衰减 0.01。学习率在 24 轮内按余弦从 0.003 降至 0.0001。每个种子保留验证宏 F1 最高的一轮，同分取最早轮次。')
section('4　60 分钟分类结果与误差来源')
sub('4.1　差分和历史参照分别贡献了多少？')
para('使用种子 11、29、47、71、97 分别训练并计算指标，再取算术平均。五次联合输入实验的宏 F1 都高于同种子的基础网络。')
cap('表 4　60 分钟留出结果（%，宏 F1 列为均值 ± 种子间标准差）')
tab(['输入','准确率','宏精确率','宏召回率','宏 F1','正常召回'],[[name,pct(sm.loc[k,'accuracy']),pct(sm.loc[k,'precision']),pct(sm.loc[k,'recall']),pct(sm.loc[k,'f1'])+' ± '+pct(sm.loc[k,'f1_sd']),pct(sm.loc[k,'normal'])] for k,name in [('base','原序列'),('A','加参照 A'),('D','加差分 D'),('AD','参照与差分'),('swap','错配参照与差分')]],[3.6,2.05,2.45,2.45,3.35,2.45],(4,),fs=10)
note('各行都包含原序列。联合输入相对调参后逻辑回归的宏 F1 高 8.95 个百分点，但两者拥有的历史信息不同。对等的后窗输入比较中，基础 CNN 高出 5.56 个百分点。')
para('单加差分带来 2.74 个百分点的宏 F1 增量。在此基础上加入同批参照，增量为 0.65 个百分点，区间为 [0.21, 1.09]。联合输入优于错配参照 2.30 个百分点，区间为 [1.80, 2.78]。错配也会引入无关扰动，因而不能把这 2.30 个百分点全部归为历史本身的贡献。')
fig('03_training','图 3　60 分钟模型的训练轨迹。曲线为五种子均值，阴影表示一个标准差。',14.6)
para('约第 10 轮后，验证损失回升而准确率趋稳。交叉熵惩罚高置信度的错判，准确率只统计首选类别是否正确。这提示我们检查预测分数的跨批次稳定性。')
sub('4.2　相同记录给出的经验上限')
para('把同一时长的测试输入按完整浮点记录逐字节分组，包含故障前 20 点。若组 g 中标签 c 出现 n(g,c) 次，确定性模型只能对同一输入给出同一答案。因此在 N 条记录上，准确率至多为')
p=para(align=1,sp=19,after=3)
for txt,lower in [('U(h) = (1 / N)  Σ',False),('g',True),('  max',False),('c',True),('  n(g, c)',False)]:
    r=fmt(p.add_run(txt),12,True,navy);r.font.subscript=lower
note('该值由标签事后计算，仅约束当前记录的准确率，不能外推至宏 F1 或未见样本。')
section('5　观测时间改变了哪些结论？')
sub('5.1　多等一段时间，减少的是哪一类错误？')
para('以 15 分钟为例，10,500 条输入分成 7,421 组，即使每组都猜中最常见标签，也要错 3,079 条。此时联合模型的错误率为 53.07%，其中至少 29.32 个百分点由输入相同造成。到 60 分钟，仍有 1,074 条错误不可避免，占联合模型全部错误的约 34%。')
cap('表 5　随时间变化的准确率上限、模型准确率及宏 F1（%）')
bounds=pd.read_csv(res/'equivalence.csv').query("split=='test'").set_index('h')
tab(['分钟','准确率上限','联合准确率','原序列 F1','仅加 D 的 F1','联合 F1'],[[h*3,pct(bounds.loc[h,'acc_bound']),pct(mm.loc[('AD',h),'accuracy'])]+[pct(mm.loc[(k,h),'f1']) for k in ['base','D','AD']] for h in [5,10,20,40,80]],[1.7,3,3,2.9,3.3,2.45],(3,))
note('各时长独立训练，联合表示 A 与 D 同时加入。不同列分别使用准确率和宏 F1，只有准确率可以与第二列直接比较。')
fig('04_time','图 4　历史参照的边际收益。右图误差棒为逐时长配对 95% 区间，单位为百分点。')
sub('5.2　历史参照的优势集中在较短前缀')
para('在 30 分钟时，相对仅加差分，加入本批历史使宏 F1 提高 1.30 个百分点。到 120 分钟，增量变为 −2.17 个百分点，区间为 [−2.51, −1.81]。到 240 分钟，差分模型达到 94.89%，联合模型为 92.94%。因此，在所有时长都强制加入历史参照缺乏依据。')
para('一种解释是，短前缀缺少稳定的自身基准，历史均值有助于判断读数偏离的方向。长前缀包含更多自身波动信息，较早的基准可能已经偏离当前水平。训练与测试的注入时刻也不同。现有消融能说明输入选择与时长有关，尚不能分离这些机制。')
note('图 4 为次要比较，区间未做多重检验校正。只测了五个离散时长，无法据此给出精确的切换时刻。')
section('6　哪几类故障最容易被误判？')
fig('06_classes','图 5　同批正常轨迹与故障轨迹的完全相同比例，以及联合模型逐类召回率。',15.7)
note('两图均以百分数显示并取整数。第 0 类为正常工况，左图第 0 行是自身对照。右图各时长独立拟合，因此单个类别的召回率不保证随时长单调上升。')
sub('6.1　故障 18 与故障 15 的困难不同')
para('故障 18 在前 15 分钟有 452/500 条轨迹与同批正常记录完全相同。60 分钟时仍有 325 条相同，召回率为 17.72%。到 240 分钟，只剩 21 条相同，召回率达到 90.96%。时间延长后，模型获得了原先没有的区分依据。')
para('故障 15 在 15 分钟时就没有与正常记录完全相同的轨迹，但在 60 分钟时召回率只有 19.00%。不同的浮点记录可能只存在很小的差别，或者其变化方向与其他类别重叠。完全一致检验只能识别一部分困难样本。')
sub('6.2　不能用准确率代替正常工况识别能力')
para('60 分钟时，1、6、7 和 14 类召回率都超过 99%，正常类却只有 7.80%。正常与部分故障共享输入，任一固定决策都会在这些类别之间分配错误。即使把每一类都等权纳入宏 F1，正常类仍只占二十一分之一。连续生产中若正常工况居多，误报警会成为首要问题。')
section('7　从混淆矩阵检查正常类的去向')
fig('CM_AD','图 6　联合模型在 60 分钟的行归一化混淆矩阵，纵轴为真实类别，横轴为预测类别。',13.3)
note('矩阵对五个随机种子取均值。对角线和占比至少 5% 的非对角元素显示百分数的四舍五入值。颜色保留未取整比例。全部方法的混淆矩阵与逐类报告另附。')
para('第 0 行显示，正常记录有 38.44% 被判为故障 9，12.56% 被判为故障 15，10.24% 被判为故障 3。三项合计 61.24%，高于正常记录被正确识别的比例。60 分钟时这三个故障都不再与同批正常序列逐点相同，说明消除完全相同的输入也未必能消除混淆。')
para('模型选择也会改变错误的分布。K 近邻的正常召回率为 79.00%，但宏 F1 只有 52.37%。随机森林和极端随机树在本次测试中都没有识别出正常类。若目标是减少误报警，应把正常召回率设为约束，再比较其余故障的识别效果。')
sub('对实际使用的约束')
para('每条轨迹在指定时刻只判一次，所以 1 减正常召回率是该时刻的正常样本错分比例。没有连续滑窗、报警去重或事件级评估，无法换算成每小时误报次数。')
section('8　能否把等待时间分配给难例？')
sub('8.1　两个决策时刻与相同等待比例的对照')
para('在固定时长实验后增加一次探索性分析。对每个种子，用 30 分钟联合模型在验证集上的最大类别概率的三分之一分位数作阈值。测试分数低于阈值时，延至 120 分钟交给该时长的联合模型，否则立即输出。测试集不重调阈值。')
para('设实际延后比例为 q，平均观察时间为 30 + 90q 分钟。随机对照按相同的 q 随机选择等待对象。其期望准确率等于两个固定模型准确率按 1−q 和 q 加权之和。这一对照可以区分分配等待时间的收益与单纯多等的收益。')
cap('表 6　不同决策规则的测试表现（五种子均值，时间为分钟，其余为 %）')
tab(['规则','平均时间','延后比例','准确率','宏 F1','正常召回'],[['固定 60 分钟','60.00','—','69.94','70.00','7.80'],['等比例随机等待','57.97','31.08','65.15','—','—']]+[[label,f"{rules.loc[k,'minutes']:.2f}"]+[pct(rules.loc[k,j]) for j in ['chance','acc','f1','normal']] for k,label in [('max','最大概率'),('gap','前两名概率差'),('negentropy','负熵')]],[4.1,2.65,2.65,2.2,2.2,2.6],(3,))
note('随机等待行与最大概率规则逐种子等比例，只计算准确率期望。另两种分数同样按验证集低三分之一延后。各规则的测试用时存在差异，不能按最高分直接认定最优规则。')
fig('05_policy','图 7　每条线对应一个种子。右图在同一批被延后的样本上比较两个时刻。',15.6)
sub('8.2　延后判断带来的收益与代价')
para('最大概率规则下，提前输出的样本准确率为 78.26%。被延后的样本若立即输出，准确率仅为 11.36%，等待后升至 63.44%。与等比例随机等待相比，准确率提高 8.46 个百分点，配对区间为 [7.70, 9.22]。与固定 60 分钟相比，宏 F1 提高 3.93 个百分点，区间为 [3.02, 4.93]。')
para('平均用时低于 60 分钟，仍有 31.08% 的样本需要 120 分钟。若每个样本必须在 60 分钟内输出，该方案不符合时限。平均时长也未计入两次推理的计算开销。')
section('9　结论、局限与复现说明')
sub('9.1　哪些结果可以推广？')
para('在本次 TE 仿真数据上，观测不足与模型区分能力不足可以同时存在。以故障 18 为例，短时输入常与正常记录完全相同。故障 15 则说明，即使记录没有完全重合，分类仍然可能很难。检查同批记录的相等性，有助于在调参前识别这两种情况。')
para('对已知注入边界的 60 分钟分类，联合输入提高了 CNN 的平均宏 F1。把同一输入方案用于更长前缀时，参照带来的增益发生反转。在允许部分样本等待 120 分钟时，置信度可以帮助分配观测时间，但不能解决正常类识别率过低的问题。')
para('补充实验把同一延后规则应用到调参后的逻辑回归。测试延后比例仅 20.63%，平均等待 48.57 分钟。准确率 61.31% 高于等比例随机等待的 57.38%，宏 F1 为 59.12%，低于固定 60 分钟的 61.05%。两种模型在测试集上的实际等待预算不同，不能把 CNN 的改善视为普适规律。')
para('看到逻辑回归的验证与测试偏差后，另试了 15 组幅值与波动特征配置。验证集选出的绝对偏移特征组合在测试集的宏 F1 为 60.51%，仍低于原模型。这项补验及延迟决策共用已分析过的测试集，结果需要新的独立仿真验证。')
sub('9.2　复现范围')
para('实验使用 Python 3.12、scikit-learn 1.9.1、PyTorch 2.11.0 和 NVIDIA GeForce RTX 5070 Laptop GPU。随附训练、验证和测试切片，以及 85 次训练的权重、逐轮记录、分类输出和统计脚本。分组规则和原始文件指纹见数据说明。')
sub('参考文献')
ref('[1] J. J. Downs and E. F. Vogel, “','A plant-wide industrial process control problem','https://doi.org/10.1016/0098-1354(93)80018-I','”, Computers & Chemical Engineering, vol. 17, no. 3, pp. 245–255, 1993.')
ref('[2] X. Gao, F. Yang, and E. Feng, “','A process fault diagnosis method using multi-time scale dynamic feature extraction based on convolutional neural network','https://doi.org/10.1002/cjce.23740','”, Canadian Journal of Chemical Engineering, vol. 98, no. 6, pp. 1280–1292, 2020.')
ref('[3] A. Dachraoui, A. Bondu, and A. Cornuéjols, “','Early classification of time series as a non myopic sequential decision making problem','https://antoinecornuejols.github.io/publications/PUBLIES/ECML-15-early-classification.pdf','”, ECML PKDD, 2015.')
ref('[4] C. A. Rieth, B. D. Amsel, R. Tran, and M. B. Cook, “','Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation','https://doi.org/10.7910/DVN/6C3JR1','”, Harvard Dataverse, V1, 2017.')
ref('[5] edmos07, “','Tennessee Eastman Process Dataset (2017) PARQUET','https://www.kaggle.com/datasets/edmos07/tennesseeeastmanprocessrieth-et-al-2017-parquet','”, Kaggle, version 1. 本实验使用的四表转换版本。')
doc.save('TE_Report.docx')
