import os
import logging
import google.cloud.logging
from dotenv import load_dotenv

from google.adk import Agent
from google.adk.agents import SequentialAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

import google.auth
import google.auth.transport.requests
import google.oauth2.id_token

# --- Setup Logging and Environment ---

cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

load_dotenv()

model_name = os.getenv("MODEL")

# --- Custom Tools ---

def add_prompt_to_state(
    tool_context: ToolContext, prompt: str
) -> dict[str, str]:
    """Saves the user's college inquiry to the state."""
    tool_context.state["PROMPT"] = prompt
    logging.info(f"[State updated] Added to PROMPT: {prompt}")
    return {"status": "success"}

# Configuring the Wikipedia Tool for general university knowledge
wikipedia_tool = LangchainTool(
    tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
)

# --- Agent Definitions ---

# 1. University Researcher Agent
comprehensive_researcher = Agent(
    name="university_researcher",
    model=model_name,
    description="The primary researcher that can access both internal university data and external academic knowledge from Wikipedia.",
    instruction="""
    You are an expert College Admissions Counselor. Your goal is to fully answer the user's PROMPT regarding universities, colleges, or courses.
    You have access to two tools:
    1. A tool for getting specific data about CURRENT ADMISSIONS (acceptance rates, course catalogs, campus facilities).
    2. A tool for searching Wikipedia for general university knowledge (history, notable alumni, campus size).

    First, analyze the user's PROMPT.
    - If the prompt can be answered by only one tool, use that tool.
    - If the prompt is complex and requires information from both admission logs AND Wikipedia,
        you MUST use both tools to gather all necessary information.
    - Synthesize the results from the tool(s) you use into preliminary research data.

    PROMPT:
    { PROMPT }
    """,
    tools=[
        wikipedia_tool
    ],
    output_key="research_data" # Stores findings for the next agent
)

# 2. Academic Advising Formatter Agent
response_formatter = Agent(
    name="response_formatter",
    model=model_name,
    description="Synthesizes all university information into a professional academic advising report.",
    instruction="""
    You are the voice of the University Advising Office. Your task is to take the
    RESEARCH_DATA and present it to the user in a complete and educational answer.

    - First, present the specific information regarding academics (like active courses, program rankings, or application deadlines).
    - Then, add the interesting historical or cultural facts from the general research (like the university's founding, traditions, or alumni).
    - If some information is missing, just present the best data you have available.
    - Use a professional, encouraging, and clear tone.

    RESEARCH_DATA:
    { research_data }
    """
)

# --- Workflow Setup ---

college_advising_workflow = SequentialAgent(
    name="college_advising_workflow",
    description="The main workflow for handling a user's request about a college or university.",
    sub_agents=[
        comprehensive_researcher, # Step 1: Gather academic data
        response_formatter,       # Step 2: Format the advising report
    ]
)

root_agent = Agent(
    name="advising_center_greeter",
    model=model_name,
    description="The main entry point for the College Advising System.",
    instruction="""
    - Welcome the user to the Global Academic Advising Center.
    - Let the user know you can help them learn about universities, campus life, and academic programs.
    - When the user responds with a college or course query, use the 'add_prompt_to_state' tool to save their response.
    - After using the tool, transfer control to the 'college_advising_workflow' agent.
    """,
    tools=[add_prompt_to_state],
    sub_agents=[college_advising_workflow]
)