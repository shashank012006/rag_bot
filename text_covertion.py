import PyPDF2

def textCon(pdf_path):
    with open(pdf_path,"rb") as file:
        render = PyPDF2.PdfReader(file)
        txt = ""
        for page in render.pages:
            txt += page.extract_text()
        return txt
    
text = textCon("/Users/shashankv/Downloads/rag_bot/ML-II Module 5 Notes.pdf")
print(text)