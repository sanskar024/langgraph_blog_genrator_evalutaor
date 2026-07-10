import json
from dotenv import load_dotenv
import requests
from langsmith import wrappers
from langchain_community.tools import DuckDuckGoSearchRun # type: ignore
from langchain_core.tools import tool
from langchain.agents import create_agent
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START,END
from typing import TypedDict
load_dotenv()
API_KEY = os.getenv("API_KEY")

#declare state graph
class blog_state(TypedDict):
    
    blog_title: str
    blog_outline: str
    blog_content: str
    feedback: str
    
graph=StateGraph(blog_state)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=API_KEY,
    temperature=0.2,
)
def blog_title(state: blog_state)->blog_state:
    state["blog_title"]= input("Enter the blog title: ")
    return state

def blog_outline(state: blog_state)->blog_state:
    title = state["blog_title"]
    prompt=f'Generate a detailed outline for a blog post with the title: "{title}".'
    response=llm.invoke(prompt)
    return {**state, "blog_outline": response.content}
 
def blog_content(state: blog_state)->blog_state:
    title=state["blog_title"]
    outline=state["blog_outline"]
    prompt=f'Generate a detailed blog post on the topic "{title}" based on the following outline: "{outline}".'
    response=llm.invoke(prompt)
    return {**state, "blog_content": response.content}
def evaluate_blog(state: blog_state)->blog_state:
    prompt=f'Evaluate the bolg with tittle "{state["blog_title"]}" and outline "{state["blog_outline"]}" and content "{state["blog_content"]}". Provide feedback on the quality, clarity, and coherence of the blog post.'
    response=llm.invoke(prompt)
    return {**state, "feedback": response.content}


#add nodes to the graph
graph.add_node("blog_title",blog_title)
graph.add_node("blog_outline",blog_outline)
graph.add_node("blog_content", blog_content)
graph.add_node("evaluate_blog", evaluate_blog)
#add edges to the graph
graph.add_edge(START, "blog_title")
graph.add_edge("blog_title", "blog_outline")
graph.add_edge("blog_outline", "blog_content")
graph.add_edge("blog_content", "evaluate_blog")
graph.add_edge("evaluate_blog", END)

workflow=graph.compile()

result=workflow.invoke({})
print("Blog Title:", result["blog_title"])
print("Blog Outline:", result["blog_outline"])
print("Blog Content:", result["blog_content"])
print("Feedback:", result["feedback"])