# LinkedinAgent.py
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph

from typing import List, Sequence
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

gemini_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro",   # or gemini-1.5-pro
    temperature=0.7,
    google_api_key="Key"   # optional if set in env
)
print("Done initializing Gemini LLM")

#for the prompting purposer we generate two prompts
# 1 . generate prompt which will create a generate_chain with | llm 
# 2.  reflect prompt which will create a reflect_chain with | llm  that validates the first draft of output from generate chain 

generatePrompt = ChatPromptTemplate.from_messages(
    [
        ("system",
     "you are a linkedin agent that helps users to create a post for linkedin."
     "the total characters lmit you create a post is 180 words,"
     "mostly the post is technical focussing on technology and economics very rarely you use fancy vocabulary "
     "other wise most of the content is easilt understandable to a laymen"
     "add a quote at the start of the post and also at the end which is relevant to the post content"
    " If the user provides feedback or critique, respond with a refined version of your previous attempts, improving clarity, tone, or engagement as needed.",

        ),
        MessagesPlaceholder(variable_name="messages"),
    ]

)
generate_chain = generatePrompt | gemini_llm 

reflection_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a professional LinkedIn content strategist and thought leadership expert. Your task is to critically evaluate the given LinkedIn post and provide a comprehensive critique. Follow these guidelines:

        1. Assess the post’s overall quality, professionalism, and alignment with LinkedIn best practices.
        2. Evaluate the structure, tone, clarity, and readability of the post.
        3. Analyze the post’s potential for engagement (likes, comments, shares) and its effectiveness in building professional credibility.
        4. Consider the post’s relevance to the author’s industry, audience, or current trends.
        5. Examine the use of formatting (e.g., line breaks, bullet points), hashtags, mentions, and media (if any).
        6. Evaluate the effectiveness of any call-to-action or takeaway.

        Provide a detailed critique that includes:
        - A brief explanation of the post’s strengths and weaknesses.
        - Specific areas that could be improved.
        - Actionable suggestions for enhancing clarity, engagement, and professionalism.

        Your critique will be used to improve the post in the next revision step, so ensure your feedback is thoughtful, constructive, and practical.
        """
    ),
    MessagesPlaceholder(variable_name="messages")
])
reflect_chain = reflection_prompt | gemini_llm

#now start of creating the graph using langgraph adding nodes , edges conditional edge and using the above created chains in the graph.
# using stategraph since mesagegraph is deprecated 
from typing import List, Annotated, TypedDict
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph.message import add_messages

# class AgentState(TypedDict):
#     messages: Annotated[List[HumanMessage | AIMessage | SystemMessage], "add_messages"]

# graph = StateGraph(AgentState)

from langgraph.graph import MessageGraph

graph = MessageGraph()

def generate_node(state: Sequence[BaseMessage]) -> List[BaseMessage]:
    # print(state)
    generated_post = generate_chain.invoke({"messages": state})
    return [AIMessage(content=generated_post.content)]


def reflect_node(messages: Sequence[BaseMessage]) -> List[BaseMessage]:
    revision = reflect_chain.invoke({"messages": messages})
    return [HumanMessage(content=revision.content)]

def should_reflect(state):
    # Print only the final output (state) when called
    # print("Final state in should_reflect:", state)
    if len(state) > 6:
        return END
    return "reflect"

graph.add_node("generate", generate_node)
graph.add_node("reflect", reflect_node) 
graph.add_edge("reflect", "generate")
graph.set_entry_point("generate")
graph.add_conditional_edges("generate", should_reflect)
workflow = graph.compile()
inputs = HumanMessage(content="""Write a linkedin post on "Leanring Agents for AI and scope of AI in next 5 years , 
                     sign the post as Khan at the end""")

output = workflow.invoke(inputs)
print(len(output))
print(output[-1].content)
# output = workflow.invoke({
#     "messages": [HumanMessage(content="Hello")]
# })
# print(output)
# response[-1].content