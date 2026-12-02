import pathlib,json,hashlib
P=pathlib.Path(__file__).resolve().parents[4]
OUT=pathlib.Path(__file__).parent
old=json.loads((P/'生成结果/第三版复刻实验/data/train_v3.json').read_text(encoding='utf-8'))
SYSTEM=old[0]['messages'][0]['content']; source={x['id']:x['source'] for x in old}
rows=[]
def add(method,oid,family,anchors,facts,goal,steps,dev=False):
    n=sum(x['method']==method and x['dev']==dev for x in rows)+1
    rid=f"BAL-{'DEV' if dev else 'TRAIN'}-{method}-{n:03}"
    works=[];edges=[]
    for i,(content,output,parents) in enumerate(steps,1):
        reads=['题面事实与新增任务要求']+[works[k-1]['产出'] for k in parents]
        works.append({'id':f'W{i}','内容':content,'读取':reads,'产出':output})
        edges += [{'from':f'W{k}','to':f'W{i}','产出':works[k-1]['产出']} for k in parents]
    prompt='已核实的模型摘录：'+facts+'\n本题新增任务（不是源码已实现的结论）：'+goal+'\n请选择适合的主导建模方法，规划工作、读取材料、产出和直接依赖。只依据上述事实，不补写未知实现，不生成代码，不声称已验证。'
    files=[]
    for pref in family:
        f=next((P/'出题数据集/案例模型').glob(pref+'_*'))
        t=f.read_text(encoding='utf-8'); matches=[a for a in anchors if a in t]
        files.append({'path':str(f.relative_to(P)),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'verified_anchors':matches,'representation':'冻结源码摘录，可能包含网页转义，不等同原始仓库字节'})
    assert any(f['verified_anchors'] for f in files)
    src=dict(source[oid]);src.update({'original_id':oid,'revision':'explicit_facts_and_method_supervision_v1','evidence_files':files,'task_is_authored':True,'method_basis': 'https://www.omgsysml.org/MBSE_Methodology_Survey_RevB.pdf section 3.2' if method=='OOSEM' else 'MBSE4U SYSMOD official method; local 出题数据集/方法与语义支持/SYSMOD.txt'})
    answer={'方法':method,'工作':works,'依赖':edges}
    rows.append({'id':rid,'method':method,'dev':dev,'prompt':prompt,'answer':answer,'source':src,'goal':goal})

V='Vehicle只有mass属性；Axle有leftMountingPoint/rightMountingPoint，类型AxleMountIF，其transferredTorque为out；Wheel.hub为WheelHubIF，其appliedTorque为in。Mounting把前者流向后者。另有Transmission、AxleAssembly和Lugbolt类型，Lugbolt有tighteningTorque，但摘录没有整车组合实例、螺栓连接或扭矩限值。'
D='Drone逻辑模型中powerManagementModule.checkStatus依次getBatteryStatus、analyseStatus；ctrlPort输出BatteryCapacityKind，droneControlUnit.powerCtrlPort输入batteryStatus，二者连接。battery的BMS向flightControl发送SigBatteryLow。无人机状态有off、standBy、charging、ready、flying；standBy经SigStartCharging到charging，经SigActivate到ready，ready经SigStartFlying到flying。'
T='Moving Ideal Gas Parcel继承Ideal Gas Parcel，Static Pressure重定义Pressure；另有Stagnation Pressure。低压压气机Analysis Context的Inlet Gas将Density、Specific Gas Constant、Static Temperature绑定Ideal Gas Law输入，结果p绑定Static Pressure，约束为Static Pressure == rho*R_bar*T。摘录没有完整发动机出口或推力模型。'
M='MassedThing有mass和totalMass。simpleThing.totalMass=mass；compositeThing含subcomponents[*]，totalMass默认等于mass+sum(subcomponents.totalMass)。filteredMassThing继承组合对象，但仅累加子项totalMass大于minMass者；没有给出具体质量数值。'
add('OOSEM','TR-DISJOINT-001-OOSEM',['OLD1'],['AxleMountIF','WheelHubIF'],V,'拟复用已有车轴和车轮对象，建立“安装接口必须传递扭矩”的需求到对象接口及检查证据的追踪，不能把方向兼容当成已满足性能。',[
('把传递扭矩需求分成方向兼容、连接存在和性能三个判据，性能限值列为待补充','扭矩需求及待决项',[]),('按类型识别车轴、车轮和安装接口对象，区分端口定义与尚未给出的装配实例','对象接口模型边界',[]),('将方向判据分配到AxleMountIF输出、WheelHubIF输入及Mounting流；记录实例连接和性能证据缺口','需求到接口分配表',[1,2]),('规划方向反接、未连接、限值未定义三类检查，并为每项关联对象及需求，不宣称可由类型定义证明整车性能','接口验证追踪方案',[1,2,3])])
add('OOSEM','TR-DISJOINT-013-OOSEM',['OLD1'],['Lugbolt','tighteningTorque'],V,'供应商拟更换WheelHubIF。比较保持原接口与增加适配对象两种方案，给出对象复用边界及回归范围；适配对象只是候选，不是源模型已有部件。',[
('定义变更目标为保留扭矩传递职责，收集新接口方向、量纲和安装条件的缺失信息','接口变更约束',[]),('沿Mounting两端识别受影响类型和引用，明确Transmission等没有连接证据不能自动纳入影响链','对象影响边界',[]),('分别规划直接复用与新增适配对象的职责分配和接口契约，拒绝在新接口未知时判优','两种分配候选',[1,2]),('按新旧契约设计方向、量纲、连接回归和未决条件核查','变更验证集',[1,3]),('形成候选比较及保留对象清单，以验证所需证据而非名称相似决定复用','复用决策待审记录',[2,3,4])])
add('OOSEM','TR-DISJOINT-065-OOSEM',['OLD6'],['checkStatus','notifyBatteryLow'],D,'要求把低电量告警的系统职责分配到可复用对象，并检查现有状态查询与异步告警是否覆盖需求，不能把两条机制误认为同一接口。',[
('将需求拆为电量状态查询与低电量事件通知，保留响应时限未知项','告警职责需求',[]),('识别BMS、flightControl、电源管理与控制单元的对象接口，分别记录消息和端口连接','对象通信事实图',[]),('将状态查询分配给checkStatus及状态端口链，将告警通知分配给BMS到flightControl消息；列出告警后动作未定义','职责分配与缺口',[1,2]),('规划查询值传递、事件接收与缺失动作的验证入口，时限未给不判断实时性达标','告警验证追踪',[1,3])])
add('OOSEM','TR-DISJOINT-071-OOSEM',['OLD6'],['fourEngines','sixEngines'],D+' 机型实例选择sixEngines与六旋翼机体，却选择droneFlightControl4Engines；显式列出engine1至engine4和四条供电连接。','为森林火灾观测机设计六旋翼配置一致性整改，比较退回四旋翼与补全六旋翼两种对象配置，不假定额外两个引擎已连接。',[
('确定机型目标需由需求方确认，定义引擎数量、机体、飞控和供电覆盖的一致性判据','机型配置需求',[]),('区分六旋翼变型选择、四旋翼控制对象及四个显式引擎，记录可见冲突和未展开结构','对象配置差异',[]),('构造四旋翼回退和六旋翼补全两个候选，逐项列出可复用对象及待修改分配','候选对象架构',[1,2]),('规划配置选择一致、引擎实例覆盖和供电端点覆盖的检查；不以选择六旋翼推断安全性','配置验证计划',[1,2,3]),('比较两方案需求符合性与未决实现，保留选择决策待需求确认','方案权衡记录',[1,3,4])])
add('OOSEM','TR-DISJOINT-101-OOSEM',['OLD7'],['Ideal Gas Law','Static Pressure'],T,'把压气机入口状态一致性作为系统设计约束，复用气体对象与计算对象建立需求、属性绑定和验证追踪，不扩成完整发动机仿真。',[
('定义入口状态一致性需求及理想气体假设，声明性能推力不在范围','入口分析需求',[]),('区分气体对象的状态属性与Ideal Gas Law计算参数，标记三输入和压力输出绑定','对象与参数契约',[]),('将一致性需求分配到Inlet Gas约束和计算对象，记录缺失输入值及量纲依据','约束分配表',[1,2]),('规划绑定一致、有效输入和方程残差检查，残差容差需确认，不输出计算结论','入口约束验证方案',[1,2,3])])
add('OOSEM','TR-DISJOINT-107-OOSEM',['OLD7'],['Stagnation Pressure','Moving Ideal Gas Parcel'],T,'团队拟用入口静压结果代表整机性能。请重定分析边界，建立从系统性能需求到未来分析对象的缺口计划，避免把现有气体状态对象当成完整压气机。',[
('分别登记入口状态一致性与整机性能需求，指出后者缺性能指标和运行工况','需求分层边界',[]),('识别现有对象仅覆盖Inlet Gas状态和状态方程，静压与滞止压属性不能混用','现有对象能力',[]),('提出未来压气机出口和性能评估职责作为待设计逻辑对象，区分复用状态对象与新增职责','分析架构缺口',[1,2]),('制定已有入口检查与未来性能验收的分离计划，明确新增对象与参数未落实不得报告整机达标','分层验证交付',[1,3])])
add('OOSEM','TR-DISJOINT-129-OOSEM',['OLD8'],['simpleThing','compositeThing'],M,'为可更换子组件的系统建立质量预算对象架构及需求验证规划，要求局部自重与子对象总质量各计一次。',[
('把质量预算要求分成系统上限待确认、局部自重及子组件计数约束','质量预算需求',[]),('辨识叶对象和组合对象的属性职责，分别把局部自重分配到mass、递归合计分配到totalMass','质量对象分配',[1]),('规划父子拥有关系及输入契约，防止把子总质量预先混入父mass；实例层次待提供','对象组合契约',[2]),('按叶节点、两层组合和替换子件设计核查案例，关联预算和单次计数要求，暂无数值不判达标','预算验证矩阵',[1,2,3])])
add('OOSEM','TR-DISJOINT-153-OOSEM',['OLD8'],['filteredMassThing','minMass'],M,'设计用于真实总重与筛选展示的两个分析视图，避免用过滤掉轻件的结果替代承重预算；应说明对象复用和验证隔离。',[
('区分真实总重需求与按阈值筛选展示需求，承重上限及阈值待确认','两类分析需求',[]),('识别组合总质量与过滤总质量定义差异，指出被过滤子项并未物理消失','现有对象语义',[]),('规划复用共同子对象事实但分离两类结果职责和命名，禁止筛选输出直接充当承重验证输入','分析对象隔离方案',[1,2]),('制定阈值两侧及等阈值案例，检查严格大于筛选和完整总重的独立追踪','双视图检查集',[1,2,3]),('列出预算决策只读取完整总重、展示读取筛选值的交付契约','结果使用约束',[1,3,4])])

S='配送系统黑箱拥有DeliverPackage、ChargeDrone、ReportFleetStatus、HandleEmergencyLanding、MonitorDroneHealth用例；黑箱规定边界，不等同产品内部实现。'
def sy(oid,anchors,facts,goal,steps,family=['OLD2'],dev=False):add('SYSMOD',f'TR-DISJOINT-{oid:03}-SYSMOD',family,anchors,S+facts,goal,steps,dev)
sy(33,['DeliverPackage','homePosition'],'DeliverPackage由运营者发配送订单触发，前提是无人机可用且取送地点已知，结果是包裹到指定降落区并且无人机返回基地；接收订单、包裹和能量。','澄清客户所说“投递完成”的验收边界，防止只检验投递而遗漏返航。',[
('登记收件人及时收货与运营方回收无人机两种利益相关者目标','交付利益相关者目标',[]),('依据黑箱前置、触发、后置条件制定端到端投递场景，分开包裹交付和无人机返航','黑箱交付场景',[1]),('将两个成功条件转写为可追踪系统要求，时限和返航位置容差待确认','交付完成需求',[1,2]),('设计包裹送达但未返航、返航但包裹未送达等非成功案例，规定证据采集而不宣称实现','完成条件验收方案',[2,3])])
sy(35,['DeliveryDroneSystemContext','DeliveryDroneSystemContextImpl'],'功能架构上下文只继承黑箱，产品架构上下文继承白箱ContextImpl；产品有drone、controlStation和droneDocks及无线、充电端口。','编制架构评审规则，禁止在需求用例中直接锁定无线模块实现，同时保留后续到产品方案的追踪。',[
('明确运营者关心命令和状态交换，不预先选择物理通信技术','外部交互需求',[]),('制定黑箱交互用例及外部边界，不把产品内部部件误作黑箱外部参与者','系统上下文与用例',[1]),('把交互责任映射到技术无关功能，再记录产品无线链路为实现候选，不反向把候选升为需求','需求到实现追踪',[1,2]),('制定抽象层一致性审查：需求不锁模块、功能不依赖产品结构、产品实现可追溯外部交互','分层评审清单',[2,3])],['OLD2','OLD3','OLD5'])
sy(39,['ChargeDrone','AirCharging'],'ChargeDrone因剩余电量不足以完成剩余航程而触发；前提有充电机可会合，按分配充电机、空中会合、能量转移、继续航线进行。AirCharging要求可空中补能，标记mandatory且unstable。','将“可空中补能”转为可验收的正常服务场景，不自行设定电量百分比或距离阈值。',[
('登记偏远投递无需地面绕行为利益相关者需求，标出补能功能必须而规格可能变化','补能目标与变动项',[]),('细化低电量且有充电机的正常用例，区分触发、前提和继续航线后置条件','空中补能用例契约',[1]),('从场景导出会合、能量转移、恢复航线的可追踪功能要求；阈值和补能量须待确认','补能系统要求',[2]),('设计用例步骤及结果证据的验收追踪，不把能量转移发生等同足够完成剩余航程','补能验收设计',[1,2,3])])
sy(43,['HandleEmergencyLanding','notifyOutcome'],'HandleEmergencyLanding由飞行中的严重故障触发；顺序是检测故障、选降落点、提醒运营者、应急降落、通知结果。安全优先于完成包裹配送，后置是安全可用位置落地且运营者收到结果。','把应急过程从正常投递成功条件中独立出来，确保中断配送不被误评为安全处置失败。',[
('将人员、机体和包裹保护目标与准时投递目标区分，记录安全优先','利益相关者优先目标',[]),('建立严重故障触发的例外用例，说明投递未完成仍可进入安全处置','应急场景边界',[1]),('从场景提取选址、告警、落地与结果通知要求，不编造着陆算法或成功概率','应急服务要求',[2]),('制定独立安全处置验收和配送业务状态记录，检查落地及通知两后置条件','应急验收与业务区分',[1,2,3])])
sy(45,['pickupPositionPort','deliveryPositionPort'],'功能架构中deliveryManagement.planDelivery产出task.pickupLocation和deliverLocation，分别绑定pickupPositionPort及deliveryPositionPort；两接口连到flightControl.flyToPositionPort，最终流向flyToPosition.pos。','为取件与送件地点互换的风险建立用例到功能接口的追踪和验收，不能仅检查端口类型相同。',[
('澄清配送订单的取件、送件语义需求和顺序约束','位置语义需求',[]),('将正常配送划为飞往取件点和飞往交付点两个场景片段','配送场景片段',[1]),('追踪每片段从订单规划位置到功能端口和飞行目标输入，保留相同类型但不同角色','场景功能接口追踪',[2]),('设计交换位置、缺失位置和正确传递的检查，结果需回到场景目的而非类型相容即通过','位置接口验收',[1,2,3])],['OLD2','OLD3'])
sy(51,['AirCharging','energyManagement'],'AirCharging标记unstable；逻辑架构中flightControl负责航线及空中会合，fleetCoordination分配送及配对充电机，energyManagement监测电池并决定补能时机。','提出空中补能触发规则变化时的需求变更影响规划，避免把所有产品部件一律要求重做。',[
('登记变更仅涉及补能时机，保留原远程可靠投递目标及未变化需求','变更需求边界',[]),('核对低电量用例触发及前提受影响部分，正常配送其余环节不自动改动','受影响用例片段',[1]),('沿用例追踪到能量管理决策、机队配对和飞行会合接口，区分直接变更与需确认接口影响','逻辑影响链',[2]),('规划新触发边界及旧正常航线回归证据，记录未给规则数值不能立即判定','变更验收范围',[1,2,3])],['OLD2','OLD4'])
sy(55,['MonitorDroneHealth','monitoringCycle'],'健康监测在起飞时触发，每周期先报告状态，然后并行检测低电量和故障，汇合后重复，直到无人机不再处于flying。源码未规定监测周期和响应时限。','制定持续服务的黑箱要求与验证范围，不能把一次检测成功当作持续监测满足。',[
('确定持续掌握空中状态与及时风险通知的使用者需求，时限待确认','持续监测需求',[]),('描述起飞进入、周期执行、退出飞行停止的持续用例，区分并行分支和循环','健康监测用例边界',[1]),('导出状态报告、低电量检测、故障检测和停止条件的功能义务，保留时序未决项','监测服务义务',[2]),('设计跨多个周期、单支失败和退出飞行的验证场景，检查覆盖而不编造调度时间','持续服务验收',[1,2,3])])
sy(63,['MaxPayloadMass','MaxPayloadTest'],'MaxPayloadMass要求运输不超过5kg载荷，maxValue=5kg、tolerance=0.1kg，关联低配送成本；产品验证MaxPayloadTest把需求subject绑定testedSystem.drones，准备载荷并以maxReq.result生成裁决。','整理载荷需求到产品验收的证据链，区分需求限值、容差解释和实际测试结果，不能未经确认把上限直接改成5.1kg。',[
('记录低成本动机、5kg限值和0.1kg容差为不同需求字段，列明容差使用规则待确认','载荷需求语义',[]),('建立用例载荷条件与产品被测无人机的追踪，检查需求subject而非只对测试名','需求到被测对象追踪',[1]),('规划准备载荷、测量记录、需求求值和裁决证据，容差规则确认前不选择通过边界','载荷验收程序',[1,2]),('审查正常、临界及超限用例所需证据，强调PassIf表达式不是测试已执行证明','载荷验收审查',[1,3])],['OLD2','OLD5'])

add('OOSEM','TR-DISJOINT-003-OOSEM',['OLD1'],['Transmission','AxleAssembly'],V,'工程方要求先建立可验证的车辆装配逻辑方案。现有内容只有类型，需规划装配对象与拥有关系，且把未确认的数量、连接与候选明确分开。',[
('提取车辆装配必须可追踪部件和外部接口的需求，数量与装配边界待确认','装配逻辑需求',[]),('整理可复用类型及其已知端口，明确类型存在不证明整车拥有实例','类型复用清单',[]),('提出整车、车轴和车轮的实例角色及候选拥有关系，Transmission和AxleAssembly关系保留待决','候选装配对象架构',[1,2]),('规划拥有关系、端口绑定和缺失多重性检查，禁止把假定装配图作为原模型事实','装配架构验证入口',[1,2,3])])
add('OOSEM','TR-DISJOINT-005-OOSEM',['OLD1'],['Lugbolt','tighteningTorque'],V,'新增可维护性目标是车轮更换后能够复核螺栓紧固状态。规划把这一目标落实到对象属性、安装关系和检验记录，不声称已有结构实现。',[
('澄清更换后的紧固可追溯要求，力矩限值、测量方式与责任人待确认','紧固可维护性需求',[]),('识别Lugbolt.tighteningTorque可复用而螺栓安装位置、数量、测量记录缺失','紧固对象缺口',[]),('设计螺栓对象到安装位置和力矩记录的候选分配，区分设计要求值与实测值','紧固对象契约',[1,2]),('制定漏检、错配螺栓及未给限值的核查路径，记录未确认的安装关系','紧固检验追踪方案',[1,3]),('汇总需要补建的关系及可直接复用属性，按需求和检验入口界定交付','可维护性建模边界',[1,2,3,4])])
add('OOSEM','TR-DISJOINT-069-OOSEM',['OLD6'],['protectionCircuit','batteryManagementSystem'],D+' Battery有batteryCells、BMS、protectionCircuit、powerConnector、chargingInterface、batteryIndicator、communicationInterface和firmware。描述分别涉及能量储存、充放电管理、过充过放短路保护、供电、充电、显示、飞控通信和控制软件。','重新分配电池安全保护职责，区分硬件保护、管理软件和状态显示对象，避免把低电量显示等同过放保护已实现。',[
('把安全需求拆为异常电气保护、充放电控制和可见状态三类，保护阈值待确认','电池安全职责需求',[]),('识别电池对象组成及文字职责，记录源码只有描述而无验证证据','电池对象职责证据',[]),('将过充过放短路保护分配到protectionCircuit，管理分配到BMS/firmware，显示分配到indicator；接口实现缺口单列','安全对象分配方案',[1,2]),('分别规划保护触发、管理控制和显示一致性检查，不以显示正确代替保护有效','电池安全验证追踪',[1,3])])
add('OOSEM','TR-DISJOINT-077-OOSEM',['OLD6'],['StandardDroneBattery','LongDistanceDroneBattery'],D+' 标准电池weight=275g、maxCapacity=13680C；长距离电池weight=315g、maxCapacity=18000C，二者继承DroneBattery。','为航程改进提出电池替换对象方案，比较容量收益、质量影响和接口复用；不能据容量比例直接保证航程。',[
('记录航程改善与质量约束需求，所需航程、载荷及功耗模型尚未给出','电池替换需求',[]),('建立两种电池对象的共同接口与不同参数表，保持容量C和质量g量纲','电池对象差异',[]),('比较容量增加4320C和质量增加40g的已知变化，规划对供电管理、安装及预算的影响确认','替换对象权衡',[1,2]),('提出替换方案的接口兼容和质量预算验证，以及需新增功耗工况的航程验证','替换验证边界',[1,2,3]),('形成有条件采用建议，不把参数增益写成已验证的航程结论','电池候选决策记录',[3,4])])
add('OOSEM','TR-DISJOINT-105-OOSEM',['OLD7'],['Solve for Pressure1','Solve for Pressure2'],T+' 同一入口示例还用显式bind、计算用法内部参数绑定、调用表达式及等式constraint展示状态方程关系。','设计入口计算对象的可复用封装，避免把四种表示误当四个独立物理过程，给出接口一致性和替换验证计划。',[
('明确需求为单一入口状态关系可复用且输入输出契约稳定','计算对象复用要求',[]),('逐一登记四种表示与共同Density、R、T、Pressure语义，区分表示差异与物理过程差异','计算表示对照',[]),('设计一个主导计算对象接口及其调用约束，其他表示作为一致性检查而不是串行流程','封装与调用契约',[1,2]),('规划相同输入下的绑定及表达式一致性核查，未提供数值不声称结果相等','封装替换验证方案',[1,2,3])])
add('OOSEM','TR-DISJOINT-117-OOSEM',['OLD7'],['Specific Gas Constant','Density'],T,'入口工质更换使比气体常数变化。规划可复用对象参数变更、关联约束影响和回归，不将密度温度仍固定作为未经确认的物理事实。',[
('登记工质变更需求及哪些状态量保持不变尚待分析确认','工质变更假设',[]),('沿Specific Gas Constant到计算R_bar及Static Pressure约束辨识直接受影响对象属性','参数对象影响链',[]),('制定重新绑定参数与检查状态自洽的方案，区分旧输入复用和需重新获得的输入','工质对象更新契约',[1,2]),('规划旧工质回归与新工质状态关系核查，避免把仅替换常数的计算当实测验证','工质变更验证',[1,2,3])])
add('OOSEM','TR-DISJOINT-145-OOSEM',['OLD8'],['subcomponents','totalMass'],M,'新增系统预算审查要求是每个物理子件必须落在预算对象树中，现有公式正确并不证明清单完整。规划对象分解与遗漏验证。',[
('定义预算覆盖所有物理子件的需求，物料清单和对象实例清单目前都待提供','完整性需求与输入缺口',[]),('规划以拥有关系建立预算对象分解，区分叶对象与组合对象属性','预算对象分解规则',[1]),('制定物料到对象的逐项分配追踪，未匹配项单独登记，禁止靠总质量接近推断无漏项','清单到对象分配',[1,2]),('设计缺件、未分配件及多分配件的核查，并分别报告公式一致性和覆盖完整性','预算完整性验证',[1,2,3])])
add('OOSEM','TR-DISJOINT-151-OOSEM',['OLD8'],['default','filteredMassThing'],M,'希望把组合质量对象作为可复用基类，但派生对象可覆盖默认totalMass。规划基类契约与替换边界，防止任意派生对象被无条件用于真实质量预算。',[
('定义用于真实预算的对象必须包含本体与全部子件质量，筛选展示可另有契约','预算对象可替换需求',[]),('分析compositeThing默认表达式与filteredMassThing覆盖行为，辨识继承并不保证语义等价','继承对象契约差异',[]),('提出预算可用对象的契约约束和筛选对象的独立角色，调用者按契约而非基类名称选择','对象角色与复用边界',[1,2]),('规划默认实现、覆盖实现和调用者混用的检查，不通过继承关系自动判定预算有效','对象替换验证',[1,2,3])])

sy(37,['DeliverPackage','MaxPayloadMass'],'配送动机包括收件人希望尽快收到、物流公司降低远程投递成本；MaxPayloadMass为mandatory/stable，AirCharging为mandatory/unstable。','形成早期需求评审的优先级和不确定性清单，不把需求稳定性当成重要度，也不直接指定产品结构。',[
('分别记录及时收货、低成本、可达偏远目的地的利益相关者目标及潜在冲突','利益相关者目标关系',[]),('将载荷与补能要求关联上述目标，分开mandatory与稳定性两个维度','需求属性追踪',[1]),('针对不稳定补能要求规划需澄清的场景和影响范围，稳定载荷仍需验收依据','需求澄清计划',[2]),('建立评审和验收准备清单，由目标价值、风险与缺证据决定下一步，不按unstable直接降级','需求评审决策依据',[1,2,3])])
sy(49,['DeliverPackage','flyToHome'],'配送行为中planDelivery产生pickupLocation和deliverLocation；flyToPickup、flyToDelivery分别使用两位置，flyToHome.pos=homePosition。用例后置为完成投递并返航。','运营者担心将送货地点用作返航目标。请把返航业务要求追到三个航段的场景输入并规划检验，不臆造状态机。',[
('确定返基地与前两航段位置正确是业务需求，基地变更策略未知','返航服务需求',[]),('描述取件、投递、返航三个场景片段及各自起止目的','三航段用例描述',[1]),('把取件和投递位置来自任务、返航位置来自homePosition逐项追踪，不把时间顺序作为数据来源','场景输入责任表',[2]),('设计目标串用与正确返航的验证案例，基地更新未定义应列待决而非猜测','返航场景验收',[1,2,3])])
sy(53,['ChargeDrone','chargerAssign'],'分配充电机产生chargerAssign，明确flow到rendezvousInFlight.chargerAssign。正常补能顺序随后转能量、继续航线；不是每一顺序边都有显式数据流。','把空中会合服务的调用契约细化到分配结果，要求场景追踪区分控制顺序和业务信息传递。',[
('确定所需服务是被分配的充电机参与会合，而不是任意充电机','会合服务需求',[]),('展开分配后会合的用例片段，登记已有chargerAssign信息流和后续时序','会合场景事实',[1]),('定义分配结果生产与消费责任，其他步骤所需接口若未给出只列待补充','会合信息契约',[2]),('制定未分配、分配结果不一致和正确会合的场景核查，未显式数据边不能强补','会合契约验收',[1,2,3])])
sy(57,['packageManagement','payloadInPort'],'功能架构把系统payloadPort.pkgIn绑定packageManagement.payloadInPort.payload，把pkgOut绑定payloadOutPort.payload；该功能块执行pickUpPackage和dropOffPackage。','为包裹收取与交付的业务边界制定验收，防止只看到输入输出类型Parcel相同就认定交付的是原包裹；身份追踪为本题新需求。',[
('明确用户要求同一订单的包裹从收取到交付保持身份，原模型类型不足证明身份','包裹身份业务需求',[]),('建立收取与投递场景的输入输出边界，关联订单和包裹的身份信息需求','包裹业务用例',[1]),('沿外部payloadPort到packageManagement功能责任追踪，提出身份标识契约为待补建项','包裹功能接口要求',[2]),('设计错包、漏交和正确交付场景的验收证据，区分类型检查与身份验收','包裹身份验收',[1,2,3])],['OLD2','OLD3'])
sy(59,['radioPort','chargingPort'],'产品模型无线端口连接drones与controlStation；物理chargingPort连接drones与droneDocks。AirCharging要求在飞行中补能，但这里的物理充电口描述为docked时使用。','准备需求实现性审查，判断能否用现有地面充电连接宣称空中补能需求已实现，指出尚需的场景和架构证据。',[
('明确空中补能需求的使用环境和无需返回地面补能的利益目标','空中服务需求边界',[]),('比较飞行补能场景与对接地面站场景，识别环境及参与资源不同','补能场景差异',[1]),('追踪产品充电接口仅证明停靠接触路径，空中会合到能量转移的实现证据缺失','需求实现证据缺口',[2]),('制定两类场景分别验证的计划，保留空中实现未证实结论而不否定全部产品模型','补能实现性审查',[1,2,3])],['OLD2','OLD5'])
sy(61,['pollDrones','fleetManagement'],'功能模型droneManagement执行reportDroneStatus与pollDrones；fleetManagement也执行pollDrones，并执行aggregateFleetStatus和deliverFleetStatus。文本没有说明两处pollDrones的职责边界。','为重复出现的轮询行为准备需求到职责澄清，不直接判定重复执行是错误，也不让同一外部请求被两个责任人互相遗漏。',[
('界定运营者一次机队请求应得到可归责响应的服务需求，轮询次数不预设','机队响应职责需求',[]),('把请求、单机状态收集、聚合、交付分成用例责任片段','机队请求场景',[1]),('登记两个功能块均含pollDrones的现状，提出是共享定义、协调调用还是重复职责的澄清问题','轮询责任待决表',[2]),('制定澄清后需检查单机覆盖、唯一交付责任与错误处理的验收，不以同名自动定错','职责澄清与验收入口',[1,2,3])],['OLD2','OLD3'])
sy(34,['energyPort','batteryManagement'],'系统energyPort.energy绑定batteryManagement.energyPort.energy，后者绑定chargeInFlight.energy。ChargeDrone输入Energy，后置要求补足继续航线所需能量。','为外部能量输入到补能功能建立服务契约，区分收到能量信息、发生能量传递与获得足够续航能力三种证据层次。',[
('澄清用户目标是恢复剩余配送能力，不只是接口存在Energy输入','补能结果业务需求',[]),('展开能量输入、转移及恢复航线的正常场景，区分接口和可观察结果','能量服务场景',[1]),('沿energyPort到batteryManagement及chargeInFlight追踪功能责任，补能量和剩余航程关系列待定义','能量功能契约',[2]),('规划输入连通、能量转移及恢复能力的不同验收证据，不把绑定声明当运行结果','分层补能验收',[1,2,3])],['OLD2','OLD3'])
sy(44,['alertOperator','notifyOutcome'],'应急场景先alertOperator后performEmergencyLanding再notifyOutcome；告警输入faultSignal并输出notice，后置包括运营者已知晓结果。','新增服务评审关注：起始告警和最终处置结果是否应合并为一条通知。请从运营者信息需求判断，保留通信故障时的未决交付机制。',[
('登记运营者需要及时知晓风险和最终处置状态两种不同信息需求','应急信息需求',[]),('描述故障发生告警与落地结果通知两个场景观察点，不把起始告警当落地成功','应急通知场景',[1]),('将两类信息分别追踪到alertOperator和notifyOutcome责任，通信故障重试机制尚无定义','应急信息功能要求',[2]),('设计仅收到告警、仅收到结果及通信不可用情况的验收入口，交付机制待定时不能宣称要求已满足','双通知验收方案',[1,2,3])])

# Development-only objectives: held apart from training. Same-source exploratory split, not source-independent generalization.
add('OOSEM','TR-DISJOINT-109-OOSEM',['OLD7'],['Total Temperature','DimensionOneValue'],"Total Temperature计算定义T_static:TemperatureValue、Cp:DimensionOneValue、V:VolumeValue，返回TemperatureValue，表达式为T_static+V^2/(2*Cp)。摘录注释称显式参数类型示例，未给校准或验算结果。",'设计热力学分析对象的量纲契约整改，比较沿用演示类型与按温升物理语义重设参数类型，必须把源文件声明与正确物理约束分开。',[
('明确总温计算的温度输出和速度动能温升需求，列出比热物理含义需要领域确认','温升分析需求',[]),('记录现有Cp无量纲、V体积类型与温升表达式的量纲疑点，不因源码存在即视作正确','参数对象契约缺口',[]),('规划保留演示接口或整改物理类型的两种对象契约，说明后者需修订绑定并向调用者传播','分析对象整改候选',[1,2]),('设计量纲一致性及零速度温升等检查，计算精度和具体数值测试待输入齐备','整改验证计划',[1,2,3])],True)
add('OOSEM','TR-DISJOINT-137-OOSEM',['OLD8'],['MassedThing','subcomponents'],M,'新增维护要求：同一个可更换组件升级后，要把变更传播到所有受影响的上级预算，但禁止因跨装配引用而把一个物理件算两次；规划对象标识和变更验证，不实际修改模型。',[
('定义可更换件身份保持与上级预算更新两项维护要求，明确物理拥有与引用必须区分','质量变更需求',[]),('规划对象身份、拥有关系和引用记录，原源码未给实例身份机制，列为补建内容','对象身份与组合契约',[1]),('将局部mass变更沿真实拥有关系映射到父totalMass，引用只作追踪不参与重复累加','质量变更传播方案',[2]),('设计替换件、共享引用、未受影响分支三类回归，验证更新范围及单次计数','对象变更验证集',[1,2,3])],True)
sy(47,['ReportFleetStatus','aggregateFleetStatus'],'机队状态用例由运营者请求触发，预期获得每架活跃无人机的位置、电量和任务状态。聚合动作接收droneStatus并产出fleetStatus，源码没有时间戳、新鲜度或缺报处置规则。','新增要求是禁止把过期或缺报的单机状态默认为当前全体机队状态。规划这一需求如何进入用例、接口和验收，不把时间戳字段说成源文件已有。',[
('明确运营者需要当前全体状态，列出过期与缺报风险，新鲜度界限待定','信息质量需求',[]),('为状态请求增加缺报、过期两类例外用例，区分完整结果与不完整结果','状态报告例外场景',[1]),('提出时间标识、活跃机名单与缺报标志的接口扩展需求，并追踪聚合和交付责任','状态质量功能契约',[2]),('设计单机缺报、数据过期和全部及时场景的验收，确认未知不被误报为正常','机队信息质量验收',[1,2,3])],dev=True)
sy(41,['ChargeDrone','precondition'],'ChargeDrone要求剩余电量不足且有充电机可会合；正常结果是补足能量并恢复航线，源文件没有“充电机不可用”分支。','为充电资源不可用时新增对外服务承诺边界，先澄清运营者决策和可验证结果，不直接假定自动返航或强行会合。',[
('识别运营者在资源不足时需要获知服务不可完成并作决策，区分补能保证和可用性前提','资源不足服务需求',[]),('建立缺少可用充电机的例外用例，正常ChargeDrone前提不满足，处理策略待利益相关者决定','补能资源例外场景',[1]),('列出资源可用性报告、决策通知和后续行为授权要求，明确返航或降落尚非既定实现','例外功能需求',[2]),('规划无资源、资源恢复及决策未定时的验收证据，不能以正常用例不存在该分支认定成功','资源例外验收',[1,2,3])],dev=True)

train=[];dev=[]
for r in rows:
    if not r['dev']:
        train.append({'id':r['id'],'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':r['prompt']},{'role':'assistant','content':json.dumps(r['answer'],ensure_ascii=False,separators=(',',':'))}],'source':r['source']})
    else:
        dev.append({'id':r['id'],'prompt':r['prompt'],'source':r['source'],'accept_methods':[r['method']],'references':{r['method']:{'reasoning':r['goal'],'atomic_works':r['answer']['工作'],'dependencies':r['answer']['依赖'],'evidence':r['source']}}})
def save(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
save('oosem_sysmod_train_candidate.json',train);save('oosem_sysmod_dev_candidate.json',dev)
save('oosem_sysmod_review.json',{'status':'candidate_requires_independent_review','scope':'32 rewritten training + 4 separate development; original96 unchanged','data':[{'id':r['id'],'method':r['method'],'dev':r['dev'],'original_id':r['source']['original_id'],'goal':r['goal'],'source':r['source'],'review':'source declarations distinguished from authored goals; complete explicit read edges generated; domain judgments awaiting independent review'} for r in rows]})
print('wrote',len(train),len(dev))
