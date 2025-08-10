from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from transformers import AutoModelForSeq2SeqLM, pipeline, AutoTokenizer

# ✅ Load your data
loader = TextLoader("E:/my_Ai/myproject/myapp/about_me.txt")
docs = loader.load()

# ✅ Split documents into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,  # Smaller chunks
    chunk_overlap=50,
    length_function=len,
)
split_docs = text_splitter.split_documents(docs)

# ✅ Create embeddings
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = FAISS.from_documents(split_docs, embedding_model)

# ✅ Setup local LLM
model_id = "google/flan-t5-large"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

pipe = pipeline(
    "text2text-generation", 
    model=model, 
    tokenizer=tokenizer,
    max_length=512,  # Set max output length
    truncation=True  # Enable truncation
)
llm = HuggingFacePipeline(pipeline=pipe)

# ✅ Create custom retrieval chain with token management
def create_prompt_with_context(question, context_docs, max_tokens=400):
    """Create a properly sized prompt with context"""
    
    # Reserve tokens for question and formatting
    question_tokens = len(tokenizer.tokenize(question))
    prompt_overhead = 50  # For "Context:", "Question:", etc.
    
    available_tokens = max_tokens - question_tokens - prompt_overhead
    
    # Combine and trim context
    context_text = ""
    for doc in context_docs:
        doc_text = doc.page_content
        doc_tokens = tokenizer.tokenize(doc_text)
        
        if len(tokenizer.tokenize(context_text)) + len(doc_tokens) <= available_tokens:
            context_text += doc_text + "\n"
        else:
            # Add partial document if space allows
            remaining_tokens = available_tokens - len(tokenizer.tokenize(context_text))
            if remaining_tokens > 0:
                partial_text = tokenizer.convert_tokens_to_string(doc_tokens[:remaining_tokens])
                context_text += partial_text
            break
    
    # Create the final prompt
    prompt = f"Context: {context_text.strip()}\n\nQuestion: {question}\n\nAnswer:"
    return prompt

def ask_bot(question, k=3):
    """Ask the bot with proper token management"""
    
    # Retrieve relevant documents
    retriever = db.as_retriever(search_kwargs={"k": k})
    context_docs = retriever.get_relevant_documents(question)
    
    # Create properly sized prompt
    prompt = create_prompt_with_context(question, context_docs)
    
    # Verify token count
    prompt_tokens = tokenizer.tokenize(prompt)
    if len(prompt_tokens) > 512:
        print(f"Warning: Prompt still too long ({len(prompt_tokens)} tokens), truncating...")
        prompt = tokenizer.convert_tokens_to_string(prompt_tokens[:500]) + "Answer:"
    
    # Generate response
    response = llm.invoke(prompt)
    return response

# ✅ Alternative: Use the RetrievalQA with custom prompt template
from langchain.prompts import PromptTemplate

# Custom prompt template that's more concise
custom_prompt = PromptTemplate(
    template="Context: {context}\nQ: {question}\nA:",
    input_variables=["context", "question"]
)

# Create QA chain with custom prompt and limited retrieval
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={"k": 2}),  # Limit to 2 documents
    chain_type_kwargs={"prompt": custom_prompt}
)

def ask_bot_alternative(question):
    """Alternative method using RetrievalQA with limited context"""
    return qa_chain.invoke({"query": question})

# ✅ Example usage
if __name__ == "__main__":
    # Test the bot
    question = "Tell me about yourself"
    
    # Method 1: Custom implementation
    print("Method 1 (Custom):")
    answer1 = ask_bot(question)
    print(answer1)
    
    print("\n" + "="*50 + "\n")
    
    # Method 2: Modified RetrievalQA
    print("Method 2 (RetrievalQA):")
    answer2 = ask_bot_alternative(question)
    print(answer2)