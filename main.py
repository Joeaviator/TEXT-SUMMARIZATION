from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
#Load the Summarization model
model_name="facebook/bart-large-cnn"
tokenizer=AutoTokenizer.from_pretrained(model_name)
model=AutoModelForSeq2SeqLM.from_pretrained(model_name)
#Welcome Message
print("✍️Welcome to the Text Summarizer✍️")
print("Type 'exit' to quit")
while True:
    choice = input("Summarize (1) Text or (2) File?>")
    if choice.lower()== "exit":
        print("Bye :)")
        break
    if choice == "1":
        text=input("\n📝 Enter Text to Summarize:\n>")    
        if text.lower()=="exit":
            break
    elif choice=="2":
        file_path=input("\n📂Enter the File Path:")
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                text=file.read()
        except FileNotFoundError:
            print("😮File Not Found😮")
            continue
    if not text.strip():
        print("⚠️Caution: No Text Found⚠️\n")
    #Summarize the text
    inputs=tokenizer(text, return_tensors="pt", max_length=1024, truncation = True)
    summary_ids=model.generate(
        inputs["input_ids"],
        max_length=150,
        min_length=40,
        num_beams=4,
        early_stopping=True
    )
    summary=tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    #Display the Summary
    print("\n 📄Summary \n", summary, "\n")


   

