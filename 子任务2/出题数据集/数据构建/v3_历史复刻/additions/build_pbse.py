import json,hashlib
from pathlib import Path
P=next(p for p in Path(__file__).resolve().parents if p.name == '子任务2'); O=P/'生成结果/第三版复刻实验'/'additions'
system=json.loads((P/'训练集'/'训练集_v2.json').read_text('utf-8-sig'))[0]['messages'][0]['content']
S=P/'出题数据集/来源证据'/'official_release_9546486f'; commit='9546486f49f704d1df092e3f252f4fcfbce534dd'
files={'camera':['Camera Example/Camera.sysml','Camera Example/PictureTaking.sysml'],'packet':['Packet Example/Packets.sysml','Packet Example/PacketUsage.sysml'],'room':['Room Model/RoomModel.sysml'],'light':['Flashlight Example/Flashlight Example.sysml']}
facts={'camera':'材料中Camera包含focusingSubsystem和imagingSubsystem，分别承担takePicture.focus与takePicture.shoot。Focus输出Exposure，Shoot读取Exposure，两动作之间存在该类型的流。没有给出对焦算法、成像质量或时限。','packet':'材料定义Data Packet的主头包含版本号、标识和数据长度。Thermal Data Packet特化它，次头有时间戳与遥测类型，用户数据有timestamp和temperature。packet1、packet2为Thermal Data Packet；packet3重定义数据域并增加special data。未给出字段编码宽度、温度单位或数据长度计算规则。','room':'材料定义教室入口允许student、teacher、furniture、air，储物间入口允许furniture、air，走廊具有相应共轭端口。roomContext有一间教室、一间储物间和走廊，并分别列明这些对象从走廊到房间的流。没有容量、消防或反向通行规定。','light':'材料中用户通过OnOffCmdPort发送OnOffCmd，手电筒以共轭命令端口接收并产生Light，反射源以共轭LightPort接收。行为由sendOnOffCmd、produceDirectedLight、reflectLight及两段流组成；没有定义电源、亮度、故障或执行时限。'}
# Each tuple is independently authored: title, source family, task context, (work, explicit prior-work inputs, output) list.
specs=[
('拍照角色配置','camera','本题拟建立供多个相机型号使用的可配置参考模型。固定曝光信息从对焦传给拍摄的关系，但允许对焦和成像的实现部件由项目选择。请规划如何从现有例子提炼稳定角色、配置位置及实例检查规则，而不是替换部件名称就宣称已复用。',[
('划分曝光传递及动作职责的不变部分与实现部件选择的变化位置，不把未给出的算法作为既有能力。',[],'拍照模式边界'),('依据模式边界定义角色与可配置部件的映射约束，要求每个实例保留Focus输出到Shoot输入的Exposure关系。',[1],'角色配置规则'),('设计项目填写实现部件选择及来源证据的配置记录，区分尚未确认的实现与可引用的模型关系。',[2],'相机配置记录规范'),('对照模式边界和配置记录规范提出每个实例的曝光流与职责覆盖核对办法，不宣称完成实机验证。',[1,3],'实例符合性核对方案')]),
('模式证据分级','camera','本题拟将相机例子收入组织参考资产。团队不能把有语法示例等同于性能验证；希望以后按项目配置实例时，清楚哪些结论有材料依据、哪些必须项目补证。请规划参考资产的准入与复用证据管理。',[
('把既有动作、部件分配与Exposure流登记为可见模型事实，把质量和时限列为未提供证据。',[],'资产证据边界表'),('按证据边界定义参考资产允许复用的结构与行为规则，并为质量、时限设项目补证槽位。',[1],'证据约束型模式定义'),('规定实例配置如何引用模式版本、继承关系证据和补充性能证据，缺失项不得标记已通过。',[2],'实例证据配置规范'),('结合原证据边界审查准入条件：结构可引用与性能已证实须分开记录，提出未满足时的限制使用方式。',[1,3],'模式准入复用检查单')]),
('遥测扩展点','packet','本题要形成遥测包家族参考资产，项目可能增加不同专用载荷字段。只把材料中的special data作为已有扩展例证，不预设未来字段值。规划稳定包头和载荷变化点、派生实例及兼容检查；不编写编码程序。',[
('区分Data Packet共有主头、Thermal特化字段与packet3局部新增字段，建立继承和实例层次。',[],'包家族层次记录'),('从层次记录提炼主头保持规则和用户数据扩展位置，标记编码宽度及长度公式为未决约束。',[1],'遥测包变化点规则'),('制定专用包配置记录，要求列出新增字段、所属层次和对既有字段的保留情况。',[2],'专用包配置表'),('依据层次与配置表规划字段遮蔽、遗漏和未决长度约束的检查，禁止把结构兼容当作二进制兼容。',[1,3],'派生包兼容核对方案')]),
('时间戳配置语义','packet','本题拟在参考遥测包资产中管理两个时间戳的含义。材料只声明次头packet timestamp和用户数据timestamp，未解释它们分别代表什么。项目需要选择并记录各自事件语义，且不能把选择倒写成原例子的事实。规划这种受约束配置。',[
('定位两个时间戳所属字段层次，分离已声明的DateTime类型与尚未说明的事件含义。',[],'时间字段事实边界'),('定义可由项目填写的时间事件语义与一致性规则槽位，要求不改变既有字段位置和类型。',[1],'时间语义配置约束'),('设计实例配置对两个字段分别绑定事件来源并登记未确认项的步骤，禁止默认二者相同。',[2],'实例事件绑定方案'),('根据事实边界与事件绑定方案安排冲突、缺失定义及来源追踪检查，形成需确认的问题而非虚构时间值。',[1,3],'时间配置审核方案')]),
('包模式版本变更','packet','本题设定某团队要把遥测参考资产的用户数据扩展规则升级，但不改原实例。请规划如何登记模式版本、识别packet1/2/3受影响的配置位置以及保留可回溯的迁移决策。不要求判断任何未知字段的字节兼容性。',[
('登记原共有定义、Thermal特化及packet3重定义之间的引用层次作为迁移基线。',[],'模式配置引用基线'),('界定拟升级规则涉及用户数据扩展而非主头，并建立旧新规则差异的待填写记录。',[1],'扩展规则变更范围'),('按变更范围和引用基线逐项追踪三个实例的继承或局部重定义，列出需重新核对的配置，不擅自改实例。',[1,2],'实例影响分析表'),('规定每项迁移保留旧版本、配置选择及重检结论，未获结论的实例停留旧基线。',[3],'可追溯迁移工作计划')]),
('房间类别配置','room','本题要把例子整理为可配置房间族资产，允许项目选择教室或储物间角色及相应走廊端口。重点不是设计新楼层，而是避免配置储物间时误继承学生和教师流。请规划角色选择规则及实例核查。',[
('分别提取教室与储物间入口允许对象及走廊共轭端口关系，保留二者差异。',[],'房间角色不变量表'),('把房间类别作为配置选择，建立类别到入口类型及允许流集合的关联规则。',[1],'类别联动配置规则'),('设计实例配置记录，把每个所选角色绑定到匹配的走廊端口和允许流，未列人员流不得自动补入储物间。',[2],'房间实例绑定计划'),('用角色不变量表逐项审核实例绑定，规划错误类型、遗漏及额外流的检查，并注明容量和消防不在证据内。',[1,3],'房间配置符合性清单')]),
('房间模式反馈','room','本题设定项目在使用房间参考资产时发现“反向通行”尚无定义，希望将这一缺口反馈给资产维护者，而不是在每个实例中私自补边。规划如何保留已有正向流、收集配置需求并控制公共规则修订。',[
('登记材料已有正向流和缺失的反向通行规则，区分缺失说明与禁止通行。',[],'公共模式缺口记录'),('在缺口记录基础上收集项目需要的方向性变化点及其依据，保持原正向流不变。',[1],'项目变化需求清单'),('提出公共规则修订候选及适用范围，说明哪些旧配置需重审，不能从个别项目直接推广全家族。',[1,2],'受控模式修订提案'),('规划修订评审、版本保留及项目配置回溯，未通过评审的反向规则只列待确认。',[3],'模式反馈治理计划')]),
('照明模式边界','light','本题拟把交互链提炼为多个定向照明产品的参考资产。项目可选择命令发送者与光接收对象，但不允许丢失命令到光输出的关系；供电与调光暂不在资产范围。请规划模式抽取和项目配置，不做产品设计。',[
('识别发送命令、产生光、接收光三个角色和两段流，明确供电与调光无材料支撑。',[],'照明模式范围表'),('定义角色替换的端口方向和类型保持约束，将发送者与接收对象作为受约束变化点。',[1],'照明角色配置规则'),('安排项目将具体对象映射到角色并保留两段流的配置工作，对未给出的新能力单独登记。',[2],'照明实例配置计划'),('结合模式范围核查实例链路闭合、类型和方向，区分配置合规与硬件功能已验证。',[1,3],'照明资产复用核查方案')]),
('拍照配置缺口阻断','camera','本题设定某相机型号配置只提供成像实现，暂未选定对焦实现，但想沿用参考资产发布“完整拍照配置”。请规划配置完整性门禁：允许什么记录继续存在，哪些发布结论必须等待，而不是替项目编造对焦部件。',[
('以材料的双角色及Exposure流建立完整拍照配置所需的绑定清单。',[],'配置必填关系清单'),('将本题实例已有成像绑定与缺失对焦绑定对照清单，识别Exposure源头未落实的影响。',[1],'实例缺口影响表'),('定义暂存配置与可发布配置的判定规则，缺少源角色时不得把流已建立视为确认。',[2],'配置发布门禁'),('制定补齐证据后对角色和流重新核验及记录版本的步骤，保留当前缺口而不替填。',[1,3],'缺口关闭与发布计划')]),
('房间实例越界检查','room','本题设定某配置清单把储物间绑定为EntryWay_to_Storageroom，却又要求走廊向它传递teacher。团队要决定是配置错误还是公共模式新增能力请求，不能把该人员流偷偷加进已有模式。请规划分流处理与追溯。',[
('提取储物间类型只提供furniture和air的既有规则，登记本题teacher请求。',[],'规则请求对照表'),('检查当前储物间实例是否满足公共模式约束，将teacher流列为模式范围外请求而不是已有可用流。',[1],'配置越界判定记录'),('分别规划修正现配置与提交新能力请求两条处理路径，保持旧版本的合法流集合。',[2],'越界处置路径'),('制定能力请求批准前的配置冻结及批准后重审范围，保存选择依据和模式版本。',[1,3],'配置变更追溯方案')]),
('照明模式新能力评审','light','本题设定项目希望在现有照明模式增加亮度选择，但现有OnOffCmd没有给出调光语义。请规划如何把这项需求作为模式扩展处理，避免把既有接口改名当作扩展完成，并保留只开关实例的适用性。',[
('界定既有命令和Light流可确认的范围，单列亮度选择的新增需求与未定义语义。',[],'新旧能力边界'),('提出扩展模式需补充的命令语义、输出约束和配置选择点，全部标为待定义而非现有事实。',[1],'调光扩展定义任务'),('规划只开关与拟调光两种配置的适用规则及兼容检查边界，保留旧实例原义。',[1,2],'配置适用性规则'),('安排扩展评审、实例试配证据与版本管理工作，未确认前不得发布调光能力结论。',[2,3],'模式扩展验收计划')]),
('遥测配置公共规则提升','packet','本题设定两个项目分别对用户数据扩展提出相同名称但不同含义的专用字段，希望将它们收入遥测公共模式。材料中的special data只是一个局部字段例子。规划如何评估是否可提升为公共变化点，并避免把名称相同当作语义相同。',[
('以材料的共有头、Thermal字段和局部special data区分公共定义层与实例扩展层。',[],'资产层次界限'),('要求两项目分别登记专用字段语义、类型和用途的证据，对尚未提供内容保留待收集项。',[1],'跨项目字段证据要求'),('根据证据要求规划公共变化点候选的比较与冲突判定，不按同名自动合并。',[1,2],'变化点提升评估方案'),('提出评估后公共版本变更及实例配置回溯工作；无法统一语义时保留各自局部定义。',[3],'模式提升决策流程')])]
train=[];test=[];review=[]
for n,(title,family,task,workspec) in enumerate(specs,1):
    split='train' if n<=8 else 'test'; id=f'V3ADD-PBSE-{split.upper()}-{n:03d}'
    prompt=facts[family]+'\n'+task+'自主选择适合的主导方法，提出必要工作、读取材料、产出和直接读取依赖；不生成SysML代码，不声称已实施。'
    works=[];deps=[]
    for i,(content,prior,out) in enumerate(workspec,1):
        reads=['题面模型事实与委托要求']+[workspec[k-1][2] for k in prior]
        works.append({'id':f'W{i}','内容':content,'读取':reads,'产出':out})
        deps += [{'from':f'W{k}','to':f'W{i}','产出':workspec[k-1][2]} for k in prior]
    ev=[]
    for rel in files[family]:
        f=S/'sysml/src/examples'/rel
        ev.append({'file':'sysml/src/examples/'+rel,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'lines':len(f.read_text('utf-8').splitlines()),'url':'https://github.com/Systems-Modeling/SysML-v2-Release/blob/'+commit+'/sysml/src/examples/'+rel.replace(' ','%20')})
    source={'url':ev[0]['url'],'commit':commit,'license':'EPL-2.0','facts':facts[family],'evidence':ev,'scenario_origin':'题面中本题设定/拟议委托为作者自创任务，不是仓库现成功能或验证事实','method_source':'https://www.incose.org/group/mbse-patterns-working-group/','method_basis':'管理可配置参考模型的不变关系与变化点，并对项目实例配置、符合性和资产演化进行受控追溯。','source_independent_split':False}
    answer={'方法':'PBSE','工作':works,'依赖':deps}
    if split=='train':train.append({'id':id,'messages':[{'role':'system','content':system},{'role':'user','content':prompt},{'role':'assistant','content':json.dumps(answer,ensure_ascii=False,separators=(',',':'))}],'source':source})
    else:test.append({'id':id,'prompt':prompt,'accept_methods':['PBSE'],'references':{'PBSE':{'reasoning':source['method_basis'],'atomic_works':works,'dependencies':deps,'evidence':source}},'source':source,'same_source_as_training':True})
    review.append({'id':id,'title':title,'split':split,'method':'PBSE','method_fit':source['method_basis'],'facts_verified':True,'scenario_explicitly_authored':True,'no_claim_repo_uses_pbse':True,'direct_edges_derived_from_authored_reads':True,'review_type':'author_review_not_independent_expert','unique_goal':task})
for name,rows in [('pbse_train',train),('pbse_test',test),('pbse_review',review)]: (O/(name+'.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n','utf-8')
print('PBSE',len(train),len(test))
