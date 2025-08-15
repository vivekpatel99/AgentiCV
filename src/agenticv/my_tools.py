
"""https://python.langchain.com/docs/how_to/document_loader_pdf/
 """
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.tools import tool


@tool
async def pdf_reader(path: str) -> str:
    """Read pdf file and return text."""
    loader = PyPDFLoader(path)
    contents = [page.page_content async for page in loader.alazy_load()]
    return "\n".join(contents)


# await pdf_reader.ainvoke(str(cv_path))
