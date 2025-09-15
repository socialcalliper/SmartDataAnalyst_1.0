import streamlit as st
import pandas as pd
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_openai import ChatOpenAI

# --- PAGE SETUP ---
st.set_page_config(page_title="LLM Data Analyst 🤖", layout="centered")
st.title("🤖 Smart Data Analyst (Level 1)")
st.markdown("Upload your CSV and ask questions in plain English!")

# --- CORE LOGIC ---
def get_answer(df, query):
    """Generates an answer to a query using the pandas dataframe agent."""
    try:
        # Initialize the LLM. We are using gpt-3.5-turbo for cost-effectiveness.
        llm = ChatOpenAI(model_name='gpt-3.5-turbo', temperature=0)

        # Create the pandas dataframe agent.
        # `allow_dangerous_code=True` is required for the agent to execute code.
        agent = create_pandas_dataframe_agent(llm, df, verbose=True, allow_dangerous_code=True)

        # Run the agent with the query.
        answer = agent.invoke(query)
        
        # The agent returns a dictionary, the answer is in the 'output' key.
        return answer['output']

    except Exception as e:
        return f"An error occurred: {e}"

# --- STREAMLIT UI ---

# 1. API Key Input
api_key = st.text_input("Enter your OpenAI API Key:", type="password", help="Get your key from https://platform.openai.com/")

# Only proceed if the API key is provided
if api_key:
    # 2. File Uploader
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            # Load the uploaded file into a pandas DataFrame
            df = pd.read_csv(uploaded_file)
            st.success("CSV file loaded successfully! Here's a preview:")
            st.dataframe(df.head())

            # 3. Query Input
            query = st.text_area("Ask a question about your data:", placeholder="e.g., How many rows are there?")

            if st.button("Get Answer"):
                if query:
                    with st.spinner("Analyzing your data and generating an answer..."):
                        answer = get_answer(df, query)
                        st.write("### Answer")
                        st.markdown(answer)
                else:
                    st.warning("Please enter a question.")
        
        except Exception as e:
            st.error(f"Failed to process the CSV file. Please make sure it's a valid CSV. Error: {e}")
else:
    st.warning("Please enter your OpenAI API Key to begin.")