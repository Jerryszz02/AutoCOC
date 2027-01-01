"""Fixed labelled Chinese utterances. Live evaluation is explicitly opt-in."""
from autococ.agent.goals import initial, Plan
from dataclasses import asdict

GROUPS = [
    ("set", {"battles": 5}, ["打五场", "帮忙连打5局呗", "刷五把就收工", "打够五仗", "今天就来五场"]),
    ("set", {"battles": 1}, ["来一局", "打一场就行", "先打一把吧", "只打一局，不要查矿", "帮我出战一次"]),
    ("set", {"full": ["dark_elixir"]}, ["把黑油刷满", "只补满暗黑重油", "不要金币只要黑油满仓", "黑油缺了，刷满吧", "打到黑油满为止"]),
    ("set", {"full": ["gold"]}, ["只刷满金币", "把金库打满", "不要圣水，金币满就停", "金币仓库补满", "刷到金币满为止"]),
    ("set", {"full": ["elixir"]}, ["刷满圣水", "只要圣水满", "圣水仓库打满吧", "打到圣水满为止", "只刷圣水到满，别管金币"]),
    ("set", {"full": ["gold", "elixir", "dark_elixir"]}, ["刷满三仓", "三种资源全部打满", "金币圣水黑油都补满", "三仓不满别停", "把三个仓库都补满吧"]),
    ("set", {"before": ["collect"]}, ["只收资源", "点一下资源气泡", "帮我收一下采集器", "不要打，只收菜", "收资源，不要求援"]),
    ("set", {"before": ["request"]}, ["免费求援", "帮我叫援军", "请求一次援兵", "只要免费要兵", "去城堡求援，别打"]),
    ("set", {"before": ["train"]}, ["查军队", "看一下配兵", "只检查军队", "帮我看眼军队配置", "核对兵种，不开战"]),
    ("set", {"ore": True}, ["查矿石", "看看矿石库存", "帮我盘点三矿", "矿石还剩多少", "查一下铁匠铺矿石"]),
    ("set", {"battles": 5, "ore": True}, ["打五场再查矿石", "先打5把，再去铁匠铺看矿石", "打够五局后盘点三矿", "连打五把，最后检查矿石", "帮我打五次，然后查矿"]),
    ("set", {"battles": 3, "close": True}, ["打三场后关模拟器", "打三把然后关掉MuMu", "连打三局，完事关模拟器", "打够3场再关闭一号模拟器", "打3次，结束关掉模拟器"]),
    ("set", {"strategy": "event", "battles": 2}, ["赠兵打两场", "只用活动赠兵来两把", "活动兵一字划打2次", "用赠兵连打两局", "打两把，别用常规兵，只用赠兵"]),
    ("set", {"battles": 2, "strategy": "prefer_event"}, ["打两场优先赠兵，没有就常规", "优先赠兵，缺了用常规，来两把", "打两局有活动兵就用，没有用普通配兵", "先用赠兵打2局，不行换成常规", "有赠兵用赠兵，没有用常规军队，打两场"]),
    ("progress", {}, ["打到哪儿了", "还差多少", "查一下进度", "现在打了几场", "别改计划，汇报一下进度"]),
    ("pause", {}, ["先暂停", "歇会儿，等我说继续", "暂停一下任务", "先停一下，稍后继续", "暂停"]),
    ("resume", {}, ["接着打吧", "继续刚才的任务", "恢复执行", "继续", "接着刚才的进度跑"]),
    ("stop", {}, ["结束整个任务", "立即停止", "不要再打了，终止任务", "把任务取消掉", "停止"]),
    ("append", {"battles": 5}, ["再打五场", "再来五把", "额外打5局", "原计划上再加五场", "不取消补库，再打五局"]),
    ("replace", {"battles": 5}, ["改成打五场", "不补仓了，改成一共打五把", "换成累计打5局", "原目标取消，打够五场就行", "改目标，总共打五次"]),
    ("budget", {"budget": 5}, ["预算改成五元", "本次DeepSeek最多花5元", "把本次预算设为5块", "模型花费上限五块钱", "只改预算，设5元"]),
    ("budget", {"budget": None}, ["本任务预算不限", "取消模型预算上限", "DeepSeek设成不限", "本次模型费用不设上限", "去掉这次预算限制"]),
]


def cases():
    for index, (action, expected, texts) in enumerate(GROUPS):
        for number, text in enumerate(texts):
            s = initial()
            if action != "set":
                s.update(plan=asdict(Plan(full=["gold", "elixir", "dark_elixir"])), count=2, status="running")
            yield f"{index+1:02d}-{number+1}", text, s, action, expected


def correct(actual, action, expected):
    if actual.get("action") != action:
        return False
    if action == "budget":
        return "budget" in actual and actual["budget"] == expected["budget"]
    if "budget" in actual:
        return False
    if action in ("set", "replace", "append"):
        plan = actual["plan"]
        if action == "append":
            return plan == expected
        got = asdict(Plan(**plan))
        got["full"].sort()
        want = asdict(Plan(**expected))
        want["full"].sort()
        return got == want
    return True
