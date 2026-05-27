import os
import requests
import streamlit as st

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

from langchain.agents import AgentExecutor, create_react_agent
from langchain import hub

# =========================
# LOAD ENV VARIABLES
# =========================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Weather AI Agent",
    page_icon="🌦️",
    layout="centered"
)

st.title("🌦️ Weather AI Agent")
st.markdown("Ask anything about weather using AI")

# =========================
# CREATE LLM
# =========================

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile",
    temperature=0
)

# =========================
# SEARCH TOOL
# =========================

search_tool = DuckDuckGoSearchRun()

# =========================
# WEATHER TOOL
# =========================

@tool
def get_weather_data(city: str) -> str:
    """
    Fetch current weather data for a city
    """

    url = f"https://api.weatherstack.com/current?access_key={WEATHERSTACK_API_KEY}&query={city}"

    response = requests.get(url)

    data = response.json()

    if "current" in data:

        temperature = data["current"]["temperature"]
        description = data["current"]["weather_descriptions"][0]
        humidity = data["current"]["humidity"]
        wind_speed = data["current"]["wind_speed"]

        return f"""
Weather in {city}

Description: {description}
Temperature: {temperature}°C
Humidity: {humidity}%
Wind Speed: {wind_speed} km/h
"""

    else:
        return "Weather data not found"

# =========================
# LOAD PROMPT
# =========================

prompt = hub.pull("hwchase17/react")

# =========================
# CREATE AGENT
# =========================

agent = create_react_agent(
    llm=llm,
    tools=[search_tool, get_weather_data],
    prompt=prompt
)

# =========================
# AGENT EXECUTOR
# =========================

agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_tool, get_weather_data],
    verbose=False,
    handle_parsing_errors=True
)

# =========================
# USER INPUT
# =========================

user_question = st.text_input(
    "Enter your question:",
    placeholder="What is the weather in Bangalore?"
)

# =========================
# BUTTON
# =========================

if st.button("Get Weather"):

    if user_question:

        with st.spinner("Thinking..."):

            try:

                response = agent_executor.invoke({
                    "input": user_question
                })

                st.success("Response Generated")

                st.markdown("### AI Response")
                st.write(response["output"])

            except Exception as e:
                st.error(f"Error: {str(e)}")

    else:
        st.warning("Please enter a question")