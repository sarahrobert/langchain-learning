from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()

llm = ChatAnthropic(model="claude-opus-4-5")
parser = StrOutputParser()

# The prompt has 3 parts:
# 1. system  — Claude's instructions
# 2. history — gap where past messages go
# 3. human   — your new question
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful friendly assistant. Remember everything the user tells you."),
    MessagesPlaceholder(variable_name="history"),  # past messages inserted here
    ("human", "{question}")                        # your new question goes here
])

# Basic chain — same as always
chain = prompt | llm | parser

# The notepad — starts empty, grows with every turn
store = ChatMessageHistory()

# The assistant that manages everything automatically:
# - reads notepad before each call
# - inserts history into the gap
# - saves new messages to notepad after each call
chain_with_memory = RunnableWithMessageHistory(
    chain,                          # the chain to wrap
    lambda session_id: store,       # which notepad to use
    input_messages_key="question",  # your question goes here
    history_messages_key="history"  # history goes in the gap
)

# Think of session_id like a conversation ID
# "session1" = this conversation
config = {"configurable": {"session_id": "session1"}}

print("=== Chatbot with Memory ===")
print("Type 'quit' to exit.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "quit":
        print("Goodbye!")
        break

    # invoke with config so it knows which session to use
    response = chain_with_memory.invoke(
        {"question": user_input},
        config=config
    )

    print(f"Claude: {response}\n")
