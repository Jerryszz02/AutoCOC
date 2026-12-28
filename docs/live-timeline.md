# 固定计划的实机验收入口

只用于当前已核验的 MuMu 实例、账号和游戏 19.32.21。保留原日常入口及现有预算。运行前按项目规则持续持有临时系统和显示器唤醒请求，检查返回值，结束时释放。不要从多个终端同时控制同一实例。

## 一次只推进一个步骤

在项目虚拟环境中设置 PYTHONPATH 指向本工作树的 src。下列命令中的配置、证据目录使用本机绝对路径。原始截图、账号校验依据、临时目录、密钥与付款账本均不得提交。

```powershell
python scripts/live_timeline.py short-1 --config $config --output $output
python scripts/live_timeline.py menu --config $config --output $output --live
python scripts/live_timeline.py games --config $config --output $output --live
python scripts/live_timeline.py daily --config $config --output $output --live
```

- 首行做本地预检。menu 从主村进入普通战斗配兵页，双读后退出，不触发搜敌。games 只检查活动列表，未找到时不推断是否开放。
- daily 首次只做收集并落盘。再次启动核对原报告和事件散列，检查 700 万金币的停止条件。已达标时不运行后置任务，未达标时禁止本次免费队列发起付费搜索。中途只有 started 没有 done 的步骤须先查看原始证据，不能重做。
- 在已经获得实机和模型授权的本轮验收中，short-1 至 short-4、new-01 至 new-10 的真实运行需要同时给出 `--live --allow-diagram`。旧单边 old-01 至 old-10 只给出 `--live`。四次短测通过后按同序号先旧后新。未通过时保留该次完整记录，不能跳过阶段。出现 STOP 文件时终止后续输入。
- 单次最多两次搜索，每次 1,800 金币。新版每次运行先预留两份模型请求费用，未使用的预留不自动归还。单次响应的估算费用来自实际输入及输出 token 数。以用户目录下 .autococ/timeline-1 的不可覆盖凭据为准，历史批次单独核验。
- 本地执行器同时核对进程、显示映射、前台、版本、主村身份、未决、配兵和手牌。先缩放至最小且阵图稳定。只向既定服务提供经过脱敏的低分辨率色块示意图、重绘的三项可掠夺量和计划选择项。接收的网格编号由本地协议编译为不可变的时间表。开战后禁止再次请求计划或追补已过期的动作。

## 失败与核账

查看输出目录的 NNN-summary.json、相应的 run-*.json 和运行目录下的 events.jsonl。搜索预占、已确认输入和最终扣款分别记录。投放计数以独立的部署前后证据为准。遇到无回执、材料缺失、前台或身份变化时保留未决，不能用新的搜索抵消。

```powershell
python scripts/live_timeline.py short-1 --config $config --output $output --reconcile 012
```

该命令只核对已保存的证据。失败返回必须有对应阶段的原始报告、匹配的付款和输入回执、可解释的库存变化与两帧独立主村核验。核清后保留原失败，添加独立的 reconciled.json。若仍停在战斗、奖励或登录页，离线核账不能完成。先核实未决归属与界面，不可手动删除未决标记、重复领取或再次搜敌。
