---
title: AI Agent 架构概述：从一次问答到自主闭环
published: 2026-12-13
description: 拆解 AI Agent 的通用架构——规划、记忆、工具与 Agent Loop，并对比单 Agent 与 Multi-Agent 的工程取舍。
tags: [AI Agent, LLM, LangGraph, 系统架构]
category: AI 工程
image: ./images/agent-cover.jpg
---
## 1. 先回答一个问题：Agent 和普通 Chatbot 差在哪

普通的 LLM 调用是**一次性的输入输出**：用户提问，模型基于当前上下文生成一段文本，调用结束，状态全部丢弃。它本质上是一个"会说话的函数"。

Agent（智能体）在 LLM 之外补上了三件事：

1. **自主规划**：把一个模糊目标拆成可执行的步骤，并根据中间结果动态调整；
2. **行动能力**：通过工具调用（搜索、代码执行、数据库、HTTP API）真正改变外部世界，而不只是输出文字；
3. **状态与记忆**：在多步执行之间保存过程状态，跨会话沉淀长期记忆。

一句话概括：**Agent = LLM + 规划 + 工具 + 记忆 + 一个不断运行直到目标完成的反馈循环**。LLM 是大脑，但大脑本身不构成一个能干活的系统。

## 2. Agent 的通用架构

无论上层框架怎么封装，一个能运行的 Agent 都可以拆成四个模块加一个循环。

```mermaid
flowchart LR
    User([用户目标]) --> Brain
    subgraph Agent
        Brain["LLM<br/>推理/决策大脑"]
        Planner["Planning<br/>任务分解与反思"]
        Memory[("Memory<br/>短期 + 长期记忆")]
        Tools["Tools<br/>函数 / API / MCP"]
        Brain --> Planner
        Planner -->|选择动作| Tools
        Tools -->|观察结果 Observation| Brain
        Brain <--> Memory
    end
    Tools --> External["外部系统<br/>搜索/DB/代码沙箱"]
    Brain -->|最终答案| User
```

### 2.1 LLM：推理引擎

LLM 负责理解目标、做决策、生成工具调用参数和最终回答。架构设计上有两个常见选择：

- **单模型**：所有步骤用同一个模型，简单、成本可控；
- **模型分级**：规划与关键决策用强模型，简单分类、摘要、格式化用小模型，工程上称为 model cascading，是控制 token 成本最直接的手段。

### 2.2 Planning：让模型"会拆事"

模型本身并不天然具备可靠的长程规划能力，工程上通过不同的推理范式来约束它：

| 范式 | 思路 | 适用场景 |
|---|---|---|
| **ReAct** | Reasoning + Acting 交替：Thought → Action → Observation，逐步推理逐步调工具 | 通用场景，事实查询、调试 |
| **Plan-and-Execute** | 先用规划器一次性生成完整步骤列表，再由执行器逐步执行，失败后重规划 | 步骤多、流程相对固定的任务，省 token、漂移少 |
| **Reflection / Self-Critique** | 执行后由"批判者"角色检查产出，给出修改意见，再迭代修订 | 代码生成、文案、长文写作等质量敏感任务 |
| **Tree/Graph 搜索** | 同时展开多条候选路径（ToT、GoT），用评分函数剪枝 | 推理空间大、需要回溯的难题，成本高 |

ReAct 是事实标准，但它有个典型毛病：**每一步都重新基于上下文决策，容易跑偏、容易丢目标**。任务一长，Plan-and-Execute 的结构往往更稳。

### 2.3 Memory：记忆的三层划分

| 层级 | 载体 | 生命周期 | 工程实现 |
|---|---|---|---|
| 工作记忆 | 当前上下文窗口 | 单次运行 | scratchpad、消息列表、状态对象 |
| 短期记忆 | 会话存储 | 单次会话 | Redis / KV，存对话与中间产物 |
| 长期记忆 | 外部知识库 | 跨会话持久 | 向量数据库、文档库、结构化经验表 |

长期记忆要解决的不只是"存"，更是**写什么、什么时候写、怎么检索**：

- 写入：任务结束后抽取事实、偏好、经验摘要，而不是无脑全量入库；
- 检索：向量相似度召回 + 元数据过滤 + rerank，对应 RAG 的标准链路；
- 更新：同一事实变化后要能覆盖，避免记忆自相矛盾。

### 2.4 Tools：行动能力与权限边界

工具调用的技术基础是 **Function Calling**：模型输出结构化的工具名和 JSON 参数，运行时负责真正执行并把结果喂回模型。**MCP（Model Context Protocol）** 则把工具、资源、提示词的接入标准化了，相当于给 Agent 生态提供了一个"USB-C 接口"，新工具实现一次 Server 就能被不同客户端复用。

工具设计的几个原则：

1. **单一职责、命名自解释**：模型是按工具描述做选择的，description 写不清楚等于没有；
2. **最小权限**：只读工具和写入/删除类工具分级，高危操作（删数据、发消息、付款）必须走人工确认；
3. **结构化错误返回**：工具报错要返回模型能读懂的错误信息和修正建议，而不是抛堆栈；
4. **幂等与超时**：Agent 可能重试同一个调用，写操作尽量设计成幂等的。

### 2.5 Agent Loop：系统的主循环

把模块串起来的是一个经典的控制循环，剥掉所有框架后，它的本质只有几十行：

```python
from dataclasses import dataclass, field

MAX_STEPS = 10

@dataclass
class State:
    goal: str
    messages: list = field(default_factory=list)
    steps: int = 0

def run_agent(goal: str, llm, tools, memory) -> str:
    state = State(goal=goal)
    state.messages.append({"role": "user", "content": goal})

    while state.steps < MAX_STEPS:          # 硬护栏：防止无限循环
        state.steps += 1
        resp = llm.chat(state.messages, tools=tools)

        if resp.is_final:                   # 模型认为目标完成
            return resp.content

        if resp.requires_human_approval:    # 高危动作，人在回路
            if not human_confirm(resp.tool_call):
                state.messages.append(tool_rejected("用户拒绝了该操作"))
                continue

        try:
            observation = tools.execute(resp.tool_call)
        except TimeoutError:
            observation = "工具执行超时，请换一种方式或缩小范围"

        state.messages.append(observation)  # 观察结果回灌，进入下一轮
        memory.checkpoint(state)            # 持久化中间状态

    return "达到最大步数，任务未完成，请人工介入"
```

真实系统会在这个骨架上加超时、预算（token/cost 上限）、重试策略和兜底话术，但核心就是 **推理 → 行动 → 观察 → 再推理** 的闭环，以及一组保证它不会失控的护栏。

## 3. 单 Agent 与 Multi-Agent

### 3.1 什么时候一个 Agent 就够了

绝大多数业务场景，**单 Agent + 一组设计良好的工具 + 共享状态**就足够。多一个 Agent 就多一次 LLM 调用、多一层通信不确定性和调试成本。判断要不要拆分，看的不是"听起来高级"，而是：

- 任务是否存在**清晰的角色边界**（如规划者、编码者、测试者、审查者）；
- 上下文是否已经**互相污染**——一个上下文塞了太多工具和领域知识，模型选择准确率下降；
- 是否需要**独立的上下文窗口与权限域**（例如一个 Agent 只能读生产库，另一个只能发消息）。

### 3.2 多 Agent 的三种拓扑

```mermaid
flowchart TB
    User([任务]) --> Supervisor
    subgraph 中心化监督者模式
        Supervisor["Supervisor Agent<br/>路由/调度/汇总"]
        Supervisor --> A["Research Agent"]
        Supervisor --> B["Coder Agent"]
        Supervisor --> C["Reviewer Agent"]
        A --> Supervisor
        B --> Supervisor
        C --> Supervisor
    end
```

1. **监督者模式（Supervisor / Orchestrator-Worker）**：一个中心 Agent 负责拆任务、路由给专职 Worker、汇总结果。最常用、最可控，本质是把"路由决策"也交给 LLM。
2. **层级模式（Hierarchical）**：监督者之下还有中层管理者，每个管理者带一组 Worker，适合大型任务树，但层数越深信息损耗越大。
3. **对等网络模式（Peer / Swarm / Group Chat）**：Agent 之间平等对话、自行协商下一个发言者。灵活但**最难调试、最容易出现互相客套和无限开会**，生产环境慎用。

### 3.3 Multi-Agent 的真实代价

- **成本与延迟**：N 个 Agent 的对话不是线性增长，互相转发上下文可能让 token 消耗呈平方级上升；
- **可观测性**：一次失败到底是路由错了、某个 Agent 工具错了、还是信息在转发中失真，需要全链路 trace 才能定位；
- **确定性下降**：节点越多，LLM 决策点越多，同一输入的输出方差越大，评测难度指数级上升。

经验法则：**先用单 Agent 做到瓶颈，再把职责最清晰、上下文最独立的那一块拆出去**，而不是一上来就组一个"Agent 天团"。

## 4. 编排框架怎么选

框架解决的核心问题是**怎么显式地表达状态流转**，而不是让一切藏在 prompt 里。

| 框架 | 核心抽象 | 定位 |
|---|---|---|
| **LangGraph** | 图：State（带 reducer 的共享状态）+ Node（计算节点）+ Edge（含条件边）+ Checkpointer | 强调可控性的通用编排底座，支持断点续跑、时间旅行、人在回路，适合生产级流程 |
| **AutoGen** | 可对话的 Agent 角色，Agent 之间互发消息 | 强在多 Agent 对话式协作与研究实验 |
| **CrewAI** | Crew（团队）+ Role（角色）+ Task（任务），声明式分工 | 上手快，适合标准化流水线，但深度定制空间相对小 |

LangGraph 值得单独理解的两个设计：

- **State 是唯一事实来源**：节点不直接互相传参，全部读写共享状态，冲突字段通过 reducer 决定合并策略（覆盖、累加、去重），这让多步执行天然可回放；
- **Checkpointer 把循环变成可持久化的工作流**：每一步落盘，进程挂了可以从最后一个检查点恢复，审批场景可以在某个节点暂停、等人点完再继续——这就是 HITL（Human-in-the-Loop）的实现基础。

## 5. 生产落地的工程清单

一个 Demo Agent 和一个能上线的 Agent，差距主要在框架之外：

1. **可观测性**：每次 LLM 调用的输入输出、工具参数、耗时、token 成本全部 trace（OpenTelemetry GenAI 语义约定或同类方案），没有 trace 的多步系统不可维护；
2. **失败处理**：工具超时/限流的重试与退避、模型 JSON 解析失败的修复重试、整体兜底返回，所有外部调用都要假设会失败；
3. **预算护栏**：最大步数、总 token 上限、单次任务超时、工具调用白名单，四者缺一不可；
4. **状态持久化与幂等**：检查点落库，写操作带幂等键，保证重试不产生副作用；
5. **评测体系**：Agent 输出不稳定，必须建任务级评测集（成功率、平均步数、平均成本、人工满意度），每次改 prompt 或换模型都跑回归；
6. **安全**：prompt injection 防护（工具返回的内容是不可信数据，不是指令）、敏感信息脱敏、工具权限分级与审批流；
7. **上下文管理**：长任务要会压缩历史、按需检索而不是全量塞窗口，context engineering 已经取代 prompt engineering 成为 Agent 工程的核心手艺。

## 6. 常见误区

- **为了多 Agent 而多 Agent**：多数需求单 Agent 就能解决，多 Agent 是手段不是架构目标；
- **把框架当架构**：LangGraph 这类工具只负责编排，记忆策略、工具幂等、评测体系一个都不会替你解决；
- **假设模型会乖乖停手**：没有步数/预算护栏的循环迟早烧钱或死循环；
- **忽视工具描述的质量**：模型选工具的准确率高度依赖 description 和参数 schema，这部分投入回报率远高于换更大的模型；
- **记忆等于向量库**：向量召回只是长期记忆的读取方式之一，写什么、如何遗忘和纠错才是难点。

## 7. 总结

Agent 并不神秘，它的骨架是稳定的：**LLM 负责决策，Planning 负责拆解决策，Tools 负责执行，Memory 负责跨步骤和跨会话的状态，Agent Loop 把它们闭合成一个会自我修正的运行时**。架构选型的主线也很清晰——先用最小的单 Agent 闭环验证业务价值，再沿着"状态可控、权限可控、成本可控、失败可控"四个方向逐步工程化，而 Multi-Agent 只在角色边界和上下文域真正独立时才引入。

理解了这套骨架，再去看任何框架的新概念，本质上都只是在这四个模块和一个循环上做不同的封装。


