import json, hashlib, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
OUT=Path(__file__).parent
SOURCE=ROOT/'出题数据集/来源证据/airbus_apollo11_0e8a7d6790cf'
COMMIT='0e8a7d6790cfa7e15b991eb745e9a38f9bed0474'
F='Function/FunctionsPackage.sysml'; L='Logical/LogicalComponentsPackage.sysml'
SYSTEM=json.loads((ROOT/'生成结果/第三版复刻实验/frozen_v2/训练集_v2.json').read_text(encoding='utf-8-sig'))[0]['messages'][0]['content']
items=[]
def add(method,split,title,facts,goal,symbols,reason,works):
    items.append(dict(method=method,split=split,title=title,facts=facts,goal=goal,symbols=symbols,reason=reason,works=works))

add('Arcadia','train','发射准备的地面服务分配',
'模型中GroundSupportSystem承担加注PerformPropellantLoading、乘员登舱PerformCrewIngress和倒计时ExecuteTerminalCountdown。加注接收currentStatus并输出loadedStatus；登舱输出isCrewAboard；倒计时输出goForLaunch。LaunchSystem承担后续推力功能。材料没有定义三项准备结果如何汇入放行判断。',
'为地面准备与发射系统之间建立服务边界和功能交接方案，特别标明放行所需但尚未定义的交换，不能把布尔输出直接当成已实现的安全联锁。',
['GroundSupportSystem','LaunchSystem','PerformPropellantLoading','PerformCrewIngress','ExecuteTerminalCountdown'],
'任务要求从准备服务需求进入功能分配、跨组件交换及架构确认，Arcadia的需求与方案分层适合此问题。',[
('区分加注完成、乘员就位和发射放行三项服务，明确地面准备与后续推力启动的边界。','准备服务边界',[]),
('将加注、登舱、倒计时映射至GroundSupportSystem，将推力启动保持在LaunchSystem，标明既有分配与待确认的接收职责。','准备功能分配表',[1]),
('依据分配表整理loadedStatus、isCrewAboard、goForLaunch的提供者和潜在接收者，把放行汇合规则及状态交换列为待定义接口，不补造连接。','准备交接接口候选',[2]),
('用三项准备服务逐一检查交接方案能否支持放行，形成组件接口确认问题和禁止无依据联锁推断的审查条件。','准备架构确认清单',[1,2,3])])
add('Arcadia','train','上升阶段三方监测职责',
'LaunchSystem执行GuideAscentTrajectory，输入ascentStatus并输出guidedStatus；Crew执行ObserveAscentDataFromCockpit；GroundSupportSystem执行AnalyzeLaunchTelemetryFromGround，后二者均读取ascentStatus。说明文字分别涉及自主制导、舱内观察和地面遥测判断，但没有数据路由及决策权限协议。',
'围绕上升监测服务厘清自动制导、乘员观察和地面判断的逻辑架构，规划跨边界信息交换与责任冲突核查，不将三个动作按名单顺序串行。',
['GuideAscentTrajectory','ObserveAscentDataFromCockpit','AnalyzeLaunchTelemetryFromGround','LaunchSystem','Crew','GroundSupportSystem'],
'核心在多参与者功能职责与信息交换架构，不是只列监测步骤。',[
('界定上升制导、乘员态势观察、地面放行判断的不同服务目标及共同状态信息需求。','上升服务需求分解',[]),
('按模型把制导、舱内观察、地面分析分配到LaunchSystem、Crew和GroundSupportSystem，区分自主控制与监督责任。','上升逻辑职责表',[1]),
('以共同ascentStatus输入规划各职责的必要状态交换，记录路由、时效及权限协议缺口，避免把观察当成制导的强制前序。','上升交换与缺口表',[2]),
('针对自动制导和人工干预并存的场景检查职责及交换是否闭合，提出权限协调与接口审查项而不宣称已验证。','上升架构审查场景',[1,2,3])])
add('Arcadia','train','通信服务与地面网络边界',
'Spacecraft执行TransmitAndReceiveSpacecraftSignals以管理星上天线和无线电，读取currentStatus；DataTransmissionNetwork执行TrackAndRelayGroundSignals以维持地面站链路，两功能都细化CommunicateWithMissionControl。模型没有通信报文端口、编码或时延数值。',
'把共同通信任务分解为星上和网络两侧的逻辑责任，并提出接口契约的待确认内容，不能凭共同细化关系声称存在已建好的物理链路。',
['Spacecraft','DataTransmissionNetwork','TransmitAndReceiveSpacecraftSignals','TrackAndRelayGroundSignals'],
'共同运营目标下的功能分解、组件分配与接口契约是架构分析问题。',[
('界定双向通信服务的系统边界，区分星上收发职责和地面网络连续链路职责。','通信服务边界',[]),
('将两项细化功能分别对应Spacecraft和DataTransmissionNetwork，核对共同运营任务在两侧职责中的覆盖。','通信逻辑分配',[1]),
('根据逻辑分配列出两侧必须协商的数据方向、消息类别、可用性及故障通知，全部标为接口需求而不是已有端口事实。','通信接口契约草案',[2]),
('对照服务边界检查正常交换与链路中断时责任归属，形成架构缺口及后续接口确认计划，不估算未给定的时延。','通信架构检查记录',[1,2,3])])
add('Arcadia','train','月面探索的人装协同',
'EVASystem承担ProvideIndividualLifesupport；Crew承担ConductSurfaceExploration、GatherLunarSamples和DeploySurfaceExperiments，后两者分别输出LunarSamples和ScientificData。模型只说明生命支持保障舱外乘员，没有装备容量、接口连接或活动时长。',
'围绕月面探索能力，建立人员执行功能与装备保障功能的逻辑分配及需求追踪，不把生命支持装备误当成采样执行者。',
['EVASystem','Crew','ProvideIndividualLifesupport','ConductSurfaceExploration','GatherLunarSamples','DeploySurfaceExperiments'],
'能力到功能再到人员/装备分配，并检查跨组件保障接口，适合Arcadia。',[
('把探索能力分解为现场活动、样品收集、实验部署和舱外保障，区分任务成果与保障服务。','月面能力功能关系',[]),
('将现场活动和成果生产保留给Crew，将个人生命支持分配给EVASystem，列出人员与装备协同边界。','人装逻辑分配',[1]),
('依据职责边界提出保障状态与活动约束的接口需求，记录容量、连接和可支持时长均待确认。','舱外保障接口需求',[2]),
('沿能力功能关系检查分配和接口是否覆盖探索目标，分别形成成果验收及保障条件确认项，不声称已有容量满足性。','月面架构确认计划',[1,2,3])])
add('Arcadia','train','再入准备到减速的职责连贯性',
'Crew承担PrepareVehicleForReentry；Spacecraft承担SeparateReturnCapsule、GuideAtmosphericEntry和DeployDecelerators。准备、再入引导与减速各有VehicleStatus输入输出，分离输出capsule。材料没有给出这些功能之间的显式绑定或状态交接协议。',
'规划从人员准备服务到航天器自动返回功能的跨责任交接，保持功能层与尚未确定的技术实现分开。',
['Crew','Spacecraft','PrepareVehicleForReentry','SeparateReturnCapsule','GuideAtmosphericEntry','DeployDecelerators'],
'目标是功能链与逻辑责任交接、接口缺口和场景验证，不能只按同一类型推断接线。',[
('界定再入准备完成、返回舱分离、轨迹管理和减速的服务目的，不把VehicleStatus类型相同等同已连接。','返回功能边界',[]),
('建立Crew准备职责和Spacecraft返回职责的分配关系，识别跨组件的准备完成交接。','返回职责分配',[1]),
('沿候选返回功能链提出所需状态交换及分离后对象身份确认，明确既有端口与待补绑定的区别。','返回交接需求',[2]),
('结合功能目标和职责分配拟定接口一致性、准备交接及状态可用性的确认场景，保留技术实现未知项。','返回架构确认场景',[1,2,3])])
add('Arcadia','train','轨道系统检查与分离准备的人机分工',
'Crew承担PerformOrbitalSystemCheckouts和PrepareLanderForSeparation，分别输出checkedVehicle和preppedVehicle；Spacecraft承担SeparateLanderFromOrbiter，输出lander与orbiter。模型说明前者检查系统健康、后者配置独立飞行，但未给分离放行准则。',
'从安全独立飞行需要出发，规划检查、配置与机械分离的职责和接口审查，不把checkedVehicle这个名字当成完整合格证明。',
['PerformOrbitalSystemCheckouts','PrepareLanderForSeparation','SeparateLanderFromOrbiter','Crew','Spacecraft'],
'功能需求与人机逻辑分工、放行接口的追踪适合Arcadia。',[
('界定轨道健康检查、独立飞行准备和分离服务的目标，列出未提供的分离准则。','独立飞行需求边界',[]),
('依据模型确定Crew负责检查与准备、Spacecraft负责分离，将人为判断与机构执行责任分开。','分离职责分配',[1]),
('定义checkedVehicle和preppedVehicle在跨责任交接中需确认的信息以及分离结果两对象的接收职责，不补写放行规则。','分离接口确认项',[2]),
('用独立飞行目标审查职责分配和接口需求是否覆盖检查、配置与分离结果，形成待确认而非已合格的评审材料。','分离架构评审包',[1,2,3])])
add('Arcadia','train','地面回收服务范围',
'GroundSupportSystem承担RetrieveVehicleAndCrew、ExecuteQuarantine及SecureReturnedSamples。回收功能输出CrewStatus和VehicleStatus；隔离功能读取CrewStatus；样品保全读取并输出LunarSamples。模型未显示样品从返回舱转交到保全部门的接口。',
'建立地面回收能力的功能边界和子服务协作方案，特别识别人员、舱体、样品三类对象不同的接收责任。',
['GroundSupportSystem','RetrieveVehicleAndCrew','ExecuteQuarantine','SecureReturnedSamples'],
'多类交付物的服务分解及逻辑接收接口而非对象状态机是本题重点。',[
('划分人员回收、舱体回收、人员隔离和样品保全服务，明确三类对象不能互相替代。','回收能力分解',[]),
('在GroundSupportSystem边界内分别建立上述功能责任，核对既有功能覆盖及样品转交责任空白。','地面回收职责表',[1]),
('规划人员交隔离、舱体后续接收及样品交保全的接口契约待确认项，标明只有人员状态的输入输出可从当前模型直接对照。','回收服务接口清单',[2]),
('以三类对象的交付目标检查接口和职责是否闭合，给出样品转交缺口的追踪与确认方案。','回收架构确认清单',[1,2,3])])
add('Arcadia','train','任务报告的架构覆盖',
'顶层PerformLunarMission接收MissionPlan、VehicleStatus和CrewStatus，输出MissionReport，并包含ExecuteOutboundJourney、ConductLunarOperations、ExecuteReturnJourney。月面阶段输出samples和science；返回阶段输出recoveredCrew和recoveredSamples。顶层没有声明报告汇总功能。',
'围绕任务成果报告需求，规划三阶段服务结果与报告责任的逻辑架构缺口分析，不虚构已存在的汇总组件。',
['PerformLunarMission','ExecuteOutboundJourney','ConductLunarOperations','ExecuteReturnJourney'],
'由顶层需求追踪阶段功能贡献、识别未分配责任，属于Arcadia架构验证思路。',[
('区分顶层MissionReport交付和月面、返回阶段的具体输出，界定阶段成果与汇总报告不是同一对象。','任务成果需求表',[]),
('将各阶段现有输出对应到顶层成果需求，标明报告汇总职责在材料中尚未分配。','阶段成果功能追踪',[1]),
('针对未分配的汇总职责提出候选逻辑服务及其所需阶段输入，所有新增服务和交换均标为设计建议。','报告服务架构候选',[2]),
('依据成果需求与既有追踪审查候选服务是否遗漏科学数据或回收状态，形成架构确认问题，保留无实际执行证据的边界。','报告架构缺口确认',[1,2,3])])

add('Arcadia','test','降落三方责任审查',
'Spacecraft承担ExecuteDescentBurn，GroundSupportSystem承担MonitorDescent，Crew承担ManuallyPilotLander。三项功能都读取VehicleStatus，分别输出descentStatus、monitoredStatus和pilotedStatus；监测说明涉及高度速度，人工驾驶说明涉及避障。材料没有指挥权转移和遥测交换绑定。',
'为降落期间自动推力、地面监测与人工避障建立逻辑协同方案并定位接口与权限缺口，不仅按时间排序。',
['ExecuteDescentBurn','MonitorDescent','ManuallyPilotLander','Spacecraft','GroundSupportSystem','Crew'],
'从降落需要形成三方功能分配和交换、权限确认的架构方案。',[
('界定受控下降、地面态势监视和末段避障三种功能需要，区分决策与执行。','降落功能需求',[]),
('按模型将三类功能对应Spacecraft、GroundSupportSystem和Crew，记录可能共享的状态信息和责任边界。','降落逻辑分配',[1]),
('提出监测信息、人工指令和执行反馈需要协商的交换及指挥权转移问题，不把同类型输入当成已有连线。','降落协同接口问题',[2]),
('对照降落需求拟定正常下降与人工避障场景的架构确认工作，检查功能分配和接口遗漏，不预设权限已解决。','降落架构确认计划',[1,2,3])])
add('Arcadia','test','对接后的转移与抛弃职责',
'Crew执行ConnectSpacecraft和TransferCrewAndMaterials，后者读取currentStatus及samples并输出postTransferVehicle；Spacecraft执行DiscardAscentStage，输入currentStatus输出finalVehicle。材料没有转移完成到抛弃许可的绑定。',
'检查对接、人员物料转移和抛弃上升级的逻辑责任交接，提出避免提前抛弃所需确认的接口需求，不能补写已有联锁。',
['ConnectSpacecraft','TransferCrewAndMaterials','DiscardAscentStage','Crew','Spacecraft'],
'重点为功能分配、人机职责交接和架构接口确认。',[
('界定连接、转移与抛弃的各自目标，把人员物料保留要求作为交接需确认的需求。','对接后交接需求',[]),
('建立Crew对接转移职责和Spacecraft抛弃职责的逻辑分配，区分已声明功能与未声明许可交换。','对接后职责分配',[1]),
('结合postTransferVehicle等端口提出抛弃前应确认的交接信息和接收责任，不凭端口名称认定安全联锁存在。','转移抛弃接口需求',[2]),
('按交接需求审查职责与接口是否支持人员物料已转移的确认，列出缺证时不能放行的评审问题而不宣称程序已实施。','对接后架构审查',[1,2,3])])
add('Arcadia','test','地月转移与返地推力责任变化',
'ProvideTranslunarInjectionThrust及ControlTranslunarInjectionBurn分配给LaunchSystem；ExecuteTransearthBurn分配给Spacecraft。前两项细化ExecuteTLIBurn，后者细化ExecuteTEIBurn。材料没有给出两阶段硬件组件或燃料容量。',
'为两段转移服务建立需求到功能再到逻辑组件的责任追踪，说明为什么相似推力词语不能合并成一个未经论证的共同执行者。',
['ProvideTranslunarInjectionThrust','ControlTranslunarInjectionBurn','ExecuteTransearthBurn','LaunchSystem','Spacecraft'],
'功能相似但阶段需要及逻辑分配不同，适合需求/架构分层与追踪。',[
('分别界定地球轨道离开与月球轨道离开的服务目标，保留任务阶段差异。','转移服务需求对照',[]),
('把地月注入推力和控制分配到LaunchSystem，把返地推力分配到Spacecraft，建立功能与运营目标追踪。','转移逻辑责任追踪',[1]),
('对照两阶段职责标记不能从功能名称推出的共用硬件、容量与状态接口问题，不把不同组件强行合并。','转移架构假设边界',[2]),
('结合服务目标和责任追踪制定各阶段输入状态、输出状态及接口确认计划，区分逻辑分配已知与实现选择未知。','转移架构确认项',[1,2,3])])
add('Arcadia','test','任务计划到人员作息的服务缺口',
'PerformLunarMission输入MissionPlan及CrewStatus；Crew执行ManageCrewSchedules，其输入currentStatus和输出restedStatus均为CrewStatus，说明涉及工作、睡眠与用餐。材料没有MissionPlan如何影响作息安排的端口或约束。',
'围绕任务执行与人员可持续工作的需求，规划作息服务的逻辑责任及任务计划接口缺口，不自行设定工时或睡眠标准。',
['PerformLunarMission','ManageCrewSchedules','Crew'],
'任务需求向支撑服务的功能分配和接口追踪符合Arcadia，不只是生理状态建模。',[
('明确任务计划与工作睡眠用餐安排需要协同，但材料未给具体作息标准。','作息支撑服务需求',[]),
('将作息功能映射到Crew，核对顶层任务输入与作息功能现有CrewStatus输入之间的追踪断点。','作息职责与追踪断点',[1]),
('针对断点提出任务计划信息进入作息安排的候选接口及负责协商者，保持新增接口为待定设计。','任务作息接口候选',[2]),
('用服务需求审查候选接口能否支持计划变化和人员状态变化的协调，列出需确认标准而不捏造阈值。','作息架构确认场景',[1,2,3])])

add('OPM','train','加注的对象变化与资源边界',
'PerformPropellantLoading读取currentStatus:VehicleStatus，输出loadedStatus:VehicleStatus，文字说明加注并处理推进剂及消耗品。材料没有推进剂对象端口、具体库存或消耗数量。',
'规划加注过程的对象、状态变化和可能消耗对象的表达，区分有证据的车辆状态变化与尚未显式建模的资源消耗，不做加注控制器设计。',
['PerformPropellantLoading'],
'围绕过程改变对象状态并区分消耗、结果与状态影响，OPM有直接适用性。',[
('识别车辆状态为已声明输入输出对象，推进剂和消耗品仅在描述中出现，不补充库存实体值。','加注对象证据表',[]),
('将加注前后VehicleStatus建为同类对象的状态变化候选，说明端口类型相同不证明具体状态属性已定义。','加注对象变化描述',[1]),
('区分加注对车辆的状态影响和可能对推进剂的消耗关系，把缺少对象端口及数量的部分列为待建模项。','加注过程关系草案',[1,2]),
('以对象证据表核查过程关系中的每个结果或消耗声明，保留未知资源边界并形成后续确认清单。','加注语义核查清单',[1,3])])
add('OPM','train','作息安排不是新乘员生成',
'ManageCrewSchedules接收currentStatus: CrewStatus并输出restedStatus: CrewStatus，说明为管理工作、睡眠和用餐安排。材料没有乘员增加、删除或生理指标阈值。',
'形成对象—过程概念方案，表达安排过程对同一乘员状态的影响，不把restedStatus当成创建了一批新乘员。',
['ManageCrewSchedules'],
'任务聚焦对象持续身份及过程导致的状态改变，OPM比泛化活动清单更直接。',[
('确定CrewStatus在当前材料中表示乘员状态而不是乘员数量，标记身份关联尚无显式编号。','乘员状态对象边界',[]),
('把作息管理视为影响乘员状态的过程，分别界定currentStatus和restedStatus的前后状态角色。','作息过程状态关系',[1]),
('列出解释状态变化需补充的身份对应、活动安排与状态判定信息，不假定新乘员生成或给出健康阈值。','作息状态语义待确认项',[2]),
('检查概念方案是否把同类型输出误作新对象或把状态名当成健康验证，形成保留身份和未知边界的建模准则。','作息概念核查记录',[1,2,3])])
add('OPM','train','修正计划与车辆状态的类型复用',
'CalculateCourseCorrection输入currentStatus并输出burnPlan，两者都用VehicleStatus类型；源码注释明确burnPlan是借VehicleStatus表达计划。ExecuteCourseCorrectionBurn读取burnPlan并输出correctedStatus。',
'规划对象和过程关系，使修正计划这一信息对象不与被修正的车辆状态混淆；只讨论概念建模，不执行轨道计算。',
['CalculateCourseCorrection','ExecuteCourseCorrectionBurn'],
'对象语义、过程结果和后续过程使能关系是OPM核心；不能仅由类型同名断定同一对象。',[
('依据注释区分当前车辆状态、修正计划信息和修正后车辆状态，记录复用类型不等于对象语义相同。','修正对象语义表',[]),
('表达计算过程利用当前状态产生计划信息，保留原始状态作为信息输入而非被计算过程消耗的实体。','计划生成过程关系',[1]),
('表达执行过程利用计划影响车辆状态，区分计划的指导作用和推进执行造成的状态改变，不声称计划被物理消耗。','执行修正过程关系',[1,2]),
('核对两个过程间共享计划对象与车辆状态身份是否一致，形成需澄清类型和状态标识的概念模型检查项。','修正概念一致性检查',[1,2,3])])
add('OPM','train','样品采集输出的概念含义',
'GatherLunarSamples声明输出samples:LunarSamples，说明是收集并存放地质样品，没有输入样品端口。LunarSamples类型表示从月球收集的地质材料。',
'规划采集过程和样品对象的语义表达，区分模型中的输出对象形成与现实物质被凭空创造；不补造样品数量和成分。',
['GatherLunarSamples','LunarSamples'],
'过程结果对象与现实物质身份边界的区分适合OPM。',[
('界定LunarSamples是收集后的任务样品表示，记录原地物质及容器未在此功能端口声明。','样品对象建模边界',[]),
('将采集过程与samples结果对象关联，说明结果是可交付样品集合的建模形成，不推断物质由过程创造。','采集结果关系',[1]),
('梳理收集和存放可能涉及的对象状态或组成信息，把采样前来源和容器细节保留为待补充而非现有事实。','采集细化需求',[1,2]),
('依据对象边界核查结果关系和细化需求是否越界，形成不混淆建模对象生成与物理生成的检查记录。','采集概念核查',[1,2,3])])
add('OPM','train','分离过程的两对象输出',
'SeparateLanderFromOrbiter输入currentStatus:VehicleStatus，输出lander与orbiter，两者也都是VehicleStatus。说明为物理分离两艘飞行器，材料未定义分离前组合对象的部件关系。',
'规划分离前后的对象身份、整体—部分和过程影响关系，不将两个输出解释为复制出两艘全新的飞行器。',
['SeparateLanderFromOrbiter'],
'整体/部分对象关系与过程前后身份变化结合，适合OPM。',[
('识别分离前组合状态与分离后lander、orbiter的不同角色，记录缺失的组合部件关系。','分离对象角色表',[]),
('提出组合对象与两飞行器部分的概念关系候选，明确这是待确认的身份关联而非源码已给定的结构。','组合部分关系候选',[1]),
('将分离过程描述为连接状态或组合关系改变，关联两个输出与原部分身份，避免对象复制解释。','分离过程影响模型',[1,2]),
('核查两输出的身份保留、组合状态边界与过程作用是否一致，列出尚需确认的关系及状态定义。','分离概念一致性项',[1,2,3])])
add('OPM','train','实验部署与科学数据的抽象边界',
'DeploySurfaceExperiments只有scienceData:ScientificData输出，说明为在月面布设科学仪器；ScientificData表示仪器获取的数据。功能没有观测时间、仪器输入或测量过程声明。',
'规划该功能的对象过程抽象，说明为何布设描述和数据结果之间需要补充语义，不把“部署”自动当成已经取得观测结果。',
['DeploySurfaceExperiments','ScientificData'],
'对象结果与过程变换范围的分析、必要细化适合OPM。',[
('区分仪器这一描述性对象与显式ScientificData输出，列出材料没有声明的输入和测量过程。','实验对象与证据界限',[]),
('比较布设动作的语义和数据产出的语义，定位当前高层过程隐藏了采集或测量环节的可能抽象缺口。','实验过程抽象缺口',[1]),
('提出将布设、具备观测条件及数据形成分开表达的细化候选，保持这些环节为待确认设计，不宣称已发生观测。','实验对象过程细化草案',[1,2]),
('用原始证据界限检查细化草案，保证没有杜撰仪器参数、时刻和科学结果，列出需要来源确认的关系。','实验细化语义核查',[1,2,3])])
add('OPM','train','机械锁定对组合状态的影响',
'MechanicallyLatchModules输入currentStatus并输出dockedStatus，类型均VehicleStatus，说明接合对接探针和锁扣以形成两模块刚性连接。模型未声明连接强度或对接成功判据。',
'形成模块对象、连接状态和锁定过程的概念方案，明确已对接是建模状态角色而非经过强度验证的结果。',
['MechanicallyLatchModules'],
'过程对对象连接状态的影响及结构关联适合OPM。',[
('识别两模块及其连接关系是语义对象，区分源码状态端口与未声明的具体结构属性。','锁定对象关系边界',[]),
('表达锁定过程将未明确的当前连接状态影响为dockedStatus所表示的对接状态，保留前态和成功条件的未知性。','锁定状态变化草案',[1]),
('分别标记探针锁扣的使能作用和模块连接状态的受影响作用，禁止将模块视为被锁定过程消耗。','锁定对象过程角色',[1,2]),
('核查状态变化与对象角色的一致性，列出对接判据和强度证据缺口，不把状态名称当作验证证明。','锁定概念审查',[1,2,3])])
add('OPM','train','返航顶层结果与报告对象',
'ExecuteReturnJourney输入returnReadyVehicle和samples，输出recoveredCrew与recoveredSamples；PerformLunarMission顶层输出MissionReport。当前片段没有将回收样品对象转换为报告的过程声明。',
'规划物理回收对象与信息报告对象的区分，避免把样品本身当成被报告编写消耗的输入材料，不涉及组件分配。',
['ExecuteReturnJourney','PerformLunarMission','MissionReport'],
'物理对象、信息对象及过程消费/使能角色区分适合OPM。',[
('区分回收乘员、回收样品和任务报告的对象语义，保留物理实体与信息表示的差别。','返航对象分类',[]),
('表达返航过程对乘员和样品的回收状态影响，标出输入输出的身份对应需确认，避免推断样品被新造。','回收状态影响描述',[1]),
('将报告形成看作待明确的信息处理过程，提出其所需回收记录而非样品实体消耗关系，不声称当前模型已有该过程。','报告信息过程候选',[1,2]),
('检查回收状态和报告结果的概念关系，列出记录来源与报告输入缺口，确保未把物理样品等同数据记录。','返航报告概念核查',[1,2,3])])

add('OPM','test','地面回收后的隔离和保全',
'RetrieveVehicleAndCrew输出recoveredCrew:CrewStatus及recoveredVehicle:VehicleStatus；ExecuteQuarantine读取crew:CrewStatus且没有输出端口；SecureReturnedSamples读取samples并输出finalSamples，类型均LunarSamples。材料没有隔离完成状态或样品检测结果。',
'规划三个过程作用于哪些对象及其身份和状态边界，特别避免把隔离无输出解释成乘员被消耗，或把finalSamples当成已检测合格。',
['RetrieveVehicleAndCrew','ExecuteQuarantine','SecureReturnedSamples'],
'对象角色、身份持续及过程影响的辨析适合OPM。',[
('区分乘员状态、飞行器状态和月球样品对象，列出现有输入输出及隔离功能无输出的事实。','回收后对象角色',[]),
('表达回收过程产生可交付的回收状态表示，关联原对象身份而不推断人员或舱体被新造。','回收对象状态关系',[1]),
('分别表达隔离对乘员和保全对样品的过程影响，把隔离后态和样品合格判据列未知，不从无输出推出消耗。','隔离保全过程关系',[1,2]),
('核查各过程对象角色与命名前后态是否越过证据边界，形成身份及状态确认清单。','回收后语义检查',[1,2,3])])
add('OPM','test','交会计划对象不等于接近状态',
'CalculateRendezvousManeuvers读取currentStatus并输出rendezvousPlan；ExecuteRendezvousBurns读取rendezvousPlan并输出proximalVehicle。所有端口类型是VehicleStatus，说明前者根据跟踪数据计算所需点火，后者用RCS执行计划并接近目标。',
'规划两过程之间计划信息对象与航天器状态对象的语义区分，防止因类型相同而把计划生成等同已完成交会。',
['CalculateRendezvousManeuvers','ExecuteRendezvousBurns'],
'过程生成信息对象与影响实体状态的区分适合OPM。',[
('按端口名称及说明区分当前状态、交会计划信息和接近状态，记录类型复用的语义风险。','交会对象语义区分',[]),
('表达计算过程利用跟踪相关状态生成计划，不把计划对象视为真实航天器位置变化。','交会计划结果关系',[1]),
('表达执行点火过程以计划为指导改变航天器状态，保留执行成功和接近程度未给的边界。','交会执行影响关系',[1,2]),
('核查两过程的共享计划对象与前后航天器身份，列出对象类型细化和完成状态定义需求。','交会概念核查',[1,2,3])])
add('OPM','test','下降推力与监测的不同变换性质',
'ExecuteDescentBurn输入currentStatus输出descentStatus，说明管理下降发动机点火；MonitorDescent输入currentStatus输出monitoredStatus，说明跟踪降落高度和速度遥测。类型都为VehicleStatus，但没有说明监测会改变飞行轨迹。',
'区分推力作用改变物理飞行状态和监测形成状态信息的概念语义，不设计闭环控制或分配组件。',
['ExecuteDescentBurn','MonitorDescent'],
'两个过程对物理对象与信息对象的不同影响是OPM关系辨析问题。',[
('区分飞行器物理状态与对它的遥测信息表示，记录VehicleStatus类型本身没有作此区分。','下降对象层次界定',[]),
('将推力过程描述为对飞行器状态的影响，将监测过程描述为观察或信息结果形成候选，不让监测承担无证据的动力作用。','下降两过程角色',[1]),
('为descentStatus和monitoredStatus建立不同的前后语义及身份关联，保留遥测精度与物理状态变化幅度未知。','下降输出语义表',[1,2]),
('检查两个过程角色与输出解释是否混淆观察和改变，形成概念模型修订问题，不引入未给的控制目标。','下降语义一致性检查',[1,2,3])])
add('OPM','test','转移样品与抛弃上升级的对象存续',
'TransferCrewAndMaterials读取currentStatus与samples，输出postTransferVehicle，说明把乘员和已收集样品从上升级移到主飞行器；DiscardAscentStage读取currentStatus输出finalVehicle，说明抛弃上升级。材料没有样品转移后的独立输出端口或身份标识。',
'规划转移与抛弃过程中样品、飞行器及组合关系的对象存续，防止将样品无独立输出误解为在转移中消耗，不讨论逻辑组件职责。',
['TransferCrewAndMaterials','DiscardAscentStage'],
'对象存续、位置/包含关系变化及过程影响而非职责分配是OPM适用依据。',[
('识别样品、乘员、上升级和主飞行器的角色，区分显式端口与文字描述的对象关系。','转移对象角色表',[]),
('表达转移过程改变样品和乘员的所属或位置关系，样品没有独立输出不足以说明其被消耗。','转移关系变化草案',[1]),
('表达抛弃过程改变飞行器组合关系，标记需确认转移后样品身份和位置才能区分保留物与抛弃部分。','抛弃对象边界草案',[1,2]),
('联合核查两过程的对象存续与包含关系，列出缺失身份及状态证据，不声称转移或抛弃已经成功。','转移抛弃概念核查',[1,2,3])])

method_sources={'Arcadia':{'url':'https://mbse-capella.org/arcadia','local':'出题数据集/方法与语义支持/ARCADIA_web.json','basis':'需求分析、功能分解、逻辑分配、架构交换与确认；本题限于适用层次，不强制所有阶段。'},'OPM':{'url':'https://www.omgsysml.org/MBSE_Methodology_Survey_RevB.pdf','local':'出题数据集/方法与语义支持/O1_web.json','basis':'第3.6节和附录：对象、过程、状态及使能/变换关系；不是看到状态一词就选OPM。'}}
train=[];test=[];reviews=[]
for method in ['Arcadia','OPM']:
 for split in ['train','test']:
  subset=[r for r in items if r['method']==method and r['split']==split]
  for n,r in enumerate(subset,1):
   rid=f"V3-ADD-{method.upper()}-{split.upper()}-{n:03}"
   works=[];edges=[]
   for i,(content,output,deps) in enumerate(r['works'],1):
    reads=['题面给定模型事实与任务要求']+[r['works'][d-1][1] for d in deps]
    works.append({'id':f'W{i}','内容':content,'读取':reads,'产出':output})
    edges += [{'from':f'W{d}','to':f'W{i}','产出':r['works'][d-1][1]} for d in deps]
   evidence=[]
   for sym in r['symbols']:
    matches=[]
    for file in [F,L]:
     txt=(SOURCE/file).read_text(encoding='utf-8-sig')
     pattern=r'\b(?:action|part|item)\s+def\s+'+re.escape(sym)+r'\b'
     for i,line in enumerate(txt.splitlines(),1):
      if re.search(pattern,line): matches.append({'file':file,'line':i,'symbol':sym,'sha256':hashlib.sha256((SOURCE/file).read_bytes()).hexdigest()})
    assert matches,(rid,sym)
    evidence+=matches
   source={'url':f'https://github.com/airbus/apollo-11-sysml-v2/tree/{COMMIT}','commit':COMMIT,'license':'MPL-2.0; AIRBUS 2026 source attribution retained','family_id':'AIRBUS_APOLLO11','facts':r['facts'],'evidence':evidence,'method_basis':method_sources[method],'authored_task':True,'same_source_allowed_for_feasibility':True}
   prompt='以下是给定的模型材料事实：'+r['facts']+'\n本次任务：'+r['goal']+'请自主选择适合的主导方法，规划必要工作、读取材料、产出和直接读取依赖；只使用题面给定事实，不生成SysML代码，不声称已经实施或验证。'
   answer={'方法':method,'工作':works,'依赖':edges}
   if split=='train': train.append({'id':rid,'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':prompt},{'role':'assistant','content':json.dumps(answer,ensure_ascii=False,separators=(',',':'))}],'source':source})
   else: test.append({'id':rid,'profile':'new-authored-v3','case_family':'AIRBUS_APOLLO11','split_group':rid,'prompt':prompt,'source':source,'accept_methods':[method],'references':{method:{'reasoning':r['reason'],'atomic_works':works,'dependencies':edges,'evidence':{'source_url':source['url'],'commit':COMMIT,'symbols':r['symbols']}}},'notes':'参考方法为有依据的示例而非专家证明的唯一方法；历史V2标签命中口径与独立适用性指标须分开。'})
   reviews.append({'id':rid,'title':r['title'],'method':method,'split':split,'source_verified':True,'source_symbols':r['symbols'],'method_rationale':r['reason'],'method_is_unique_gold':False,'fact_boundary':'模型类型、端口和分配是事实；待确认的接口、身份关系和细化方案均明确为规划，不宣称已实现。','dependency_review':'每一前项产出的显式读取均有带相同产出名的直接边；共享前项输入边保留，不按传递路径删除。','author_review':'逐题人工智能作者审查，不等于独立或专家验收。'})
assert len(train)==16 and len(test)==8
prompts=[r['messages'][1]['content'] for r in train]+[r['prompt'] for r in test]
assert len(set(prompts))==24
for name,obj in [('arcadia_opm_train.json',train),('arcadia_opm_test.json',test),('arcadia_opm_review.json',reviews)]:
 (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'train':len(train),'test':len(test),'source_symbols_verified':True,'directory':str(OUT)},ensure_ascii=False))
