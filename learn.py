from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatAnthropic(model="claude-opus-4-5")
parser = StrOutputParser()

# 👇 Step 1: Extract the concept from whatever the user types
extract_prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract only the concept or topic the user wants to learn. Return just the concept, nothing else. Examples: 'i want to learn algebra' → 'algebra', 'teach me about black holes' → 'black holes'"),
    ("human", "{user_input}")
])

# 👇 Step 2: Explain that concept
explain_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful teacher. Be concise."),
    ("human", "Explain {concept} in simple terms.")
])

# Two separate chains
extract_chain = extract_prompt | llm | parser
explain_chain = explain_prompt | llm | parser

print("Welcome to the LangChain Learning Assistant!")
print("Type 'quit' to exit.\n")

while True:
    user_input = input("What do you want to learn? ")

    if user_input.lower() == "quit":
        print("Goodbye!")
        break

    # Step 1: extract the concept
    concept = extract_chain.invoke({"user_input": user_input})
    print(f"Topic detected: {concept}")

    # Step 2: explain it
    result = explain_chain.invoke({"concept": concept})
    print("\n" + result + "\n")